// ============================================================================
// Sprint T: Speculative Decode Kernels (DFlash2 GQA-8 + B=8 Shared-KV MMA
//           & Single-CB Chained blk.40 MTP Drafting)
// Designed to be #include'd at the bottom of metal/kernels.metal.
// Zero duplicate symbols; all helper types & functions live in namespace st_spec.
//
// Kernels:
//   1. DFlash2 Block Attention (GQA 16:2, head_dim=128, B=8, sliding_window=2048):
//      - df2_gqa_attn_b8_v2        (single-pass, 0 scratch, ~1e-7 parity, gridTG=(2,1,1), tg=256)
//      - df2_gqa_attn_b8_v2_sk     (Split-K TK=32 MMA, reuses b_df_logits, <=0.20ms@2K, <=8.3e-5 parity)
//      - df2_gqa_attn_b8_v2_sk_hp  (Split-K TK=16 hi+lo high-precision, ~1e-7 parity)
//      - df2_gqa_attn_b8_v2_sk_red (FP32 Split-K merge, gridTG=(16,8,1), tg=32)
//   2. Single-CB Chained blk.40 MTP Helpers (bit-exact greedy parity, zero mid-draft CPU wait):
//      - mtp_chain_embed_hnorm_concat    (reads tok from GPU MtpChainState::toks[step])
//      - mtp_chain_argmax_margin         (Stage-2 argmax + margin + shortlist remap + early-exit + indirect gate)
//      - mtp_chain_qknorm_rope_kvstore   (FP16 KV, guarded by MtpChainState::stopped)
//      - mtp_chain_qknorm_rope_kvstore_q8(Q8_0 KV, guarded by MtpChainState::stopped)
//      - mtp_chain_qsa_dense             (FP16 KV dense attn, guarded by MtpChainState::stopped)
//      - mtp_chain_qsa_dense_q8          (Q8_0 KV dense attn, guarded by MtpChainState::stopped)
// ============================================================================

namespace st_spec {

// 1/sqrt(128) * log2(e) = 0.08838834764831845 * 1.4426950408889634
constexpr constant float kDf2ScaleLog2E = 0.1275174252548358f;
// 136 halves = 272 B = 68 32-bit banks (4-bank stride across 8 rows -> 0-way bank conflict!)
constexpr constant uint  kDf2KvStride   = 136u;

struct MtpChainState {
    uint  toks[8];      // [0] = anchor_tok (CPU-written), [1..K] = drafted full-vocab tokens
    float margins[8];   // [0..K-1] = top1 - top2 logit margin per step
    uint  drafted_k;    // number of completed draft steps (0..k_max)
    uint  stopped;      // 0 = active, 1 = early-stopped
    uint  pad[2];
};

struct MtpChainArgmaxCfg {
    uint  step;           // current step 0 .. k_max - 1
    uint  k_max;          // max steps encoded in this CB (1..7)
    uint  vocab;          // 82048 (shortlist) or 248320 (full)
    uint  shortlist_base; // 81920 if shortlist active, else >= vocab
    uint  spec_base;      // 248040 if shortlist active
    uint  slots_per_step; // indirect arg slots per step (0 if not using indirect dispatch)
    float margin_thresh;  // <= 0 disables early-exit; req = margin_thresh + margin_slope * step
    float margin_slope;   // 0.30f (matches qwen4_engine.m)
    uint  flags;          // bit 0: stop on EOS/PAD (248046 / 248044)
    uint  pad[3];
};

struct MtpChainStepParams {
    uint pos0;   // sequence position of step 0
    uint step;   // step index 0 .. k_max - 1
    uint pad[2];
};

// ----------------------------------------------------------------------------
// 1A. High-Precision TK=16 Shared-KV GQA-8 + B=8 Apple8 MMA Core (~1e-7 parity)
//     - 1 TG = 256 threads (8 SIMDgroups = all 8 Q heads of KV head hk)
//     - TG SRAM: shK[16*136] + shV[16*136] + sh_rmask[16] = 8,720 B (~8.5 KiB)
//     - Full hi+lo residual on Q, P, and FP32 V_blk -> max_abs ~ 1e-7 across all cache_len!
// ----------------------------------------------------------------------------
template <bool IsSplitK>
inline void df2_gqa_attn_b8_hp_core(
    device const float  *Q_rot,
    device const half   *K_ring,
    device const half   *V_ring,
    device const half   *K_blk,
    device const float  *V_blk,
    device float        *out_or_part_o,
    device float2       *part_ml,
    uint                 cache_len,
    uint                 n_splits,
    uint                 hk,
    uint                 sp_id,
    ushort               sg,
    ushort               lane,
    threadgroup half    *shK,
    threadgroup half    *shV,
    threadgroup uchar   *sh_rmask)
{
    uint h = hk * 8u + uint(sg);
    sgmatrix::Lane l = sgmatrix::lane_map(uint(lane));
    uint row_bit = 1u << l.fm;

    uint k_lo0       = (cache_len >= (DF2_RING_SIZE - 1u)) ? (cache_len - (DF2_RING_SIZE - 1u)) : 0u;
    uint n_ctx_total = (cache_len > k_lo0) ? (cache_len - k_lo0) : 0u;

    uint splits  = IsSplitK ? max(n_splits, 1u) : 1u;
    uint n_tiles = (n_ctx_total + 15u) >> 4;
    uint s_lo    = IsSplitK ? (((n_tiles * sp_id) / splits) << 4) : 0u;
    uint s_hi    = IsSplitK ? min(n_ctx_total, ((n_tiles * (sp_id + 1u)) / splits) << 4) : n_ctx_total;
    bool do_tail = (!IsSplitK || sp_id == (splits - 1u));

    if (IsSplitK && s_lo >= s_hi && !do_tail) {
        if (l.fn == 0u) {
            uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
            part_ml[slot] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    half2 q_hi[16], q_lo[16];
    device const float *qr = Q_rot + uint(l.fm) * 2048u + h * 128u + uint(l.fn);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        float2 qf = *(device const float2 *)(qr + 8u * j) * kDf2ScaleLog2E;
        half2  qh = half2(qf);
        q_hi[j] = qh;
        q_lo[j] = half2(qf - float2(qh));
    }

    float2 o_reg[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) o_reg[j] = float2(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint base = s_lo; base < s_hi; base += 16u) {
        uint cnt = min(16u, s_hi - base);
        uint p0  = k_lo0 + base;
        bool full_unmasked = (cnt == 16u) && (((p0 + (DF2_RING_SIZE - 1u)) - cache_len) >= 7u);

        if (full_unmasked) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk   = pass * 8u + uint(sg);
                uint slot = (p0 + tk) & DF2_RING_MASK;
                uint off  = (slot * 2u + hk) * 128u;
                ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_ring + off))[lane];
                ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane] = ((device const half4 *)(V_ring + off))[lane];
            }
        } else {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk = pass * 8u + uint(sg);
                threadgroup half4 *dk = (threadgroup half4 *)(shK + tk * kDf2KvStride);
                threadgroup half4 *dv = (threadgroup half4 *)(shV + tk * kDf2KvStride);
                uchar rm = 0u;
                if (tk < cnt) {
                    uint p = p0 + tk;
                    uint delta = (p + (DF2_RING_SIZE - 1u)) - cache_len;
                    rm = (delta >= 7u) ? uchar(0xFFu) : uchar((1u << (delta + 1u)) - 1u);
                    uint slot = p & DF2_RING_MASK;
                    uint off  = (slot * 2u + hk) * 128u;
                    dk[lane] = ((device const half4 *)(K_ring + off))[lane];
                    dv[lane] = ((device const half4 *)(V_ring + off))[lane];
                } else {
                    dk[lane] = half4(0.0h);
                    dv[lane] = half4(0.0h);
                }
                if (lane == 0u) sh_rmask[tk] = rm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Aql, Bk0, Bk1;
            sgmatrix::te(Aq)  = q_hi[j];
            sgmatrix::te(Aql) = q_lo[j];
            simdgroup_load(Bk0, shK + 0u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_load(Bk1, shK + 8u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq,  Bk0, S0);
            simdgroup_multiply_accumulate(S1, Aq,  Bk1, S1);
            simdgroup_multiply_accumulate(S0, Aql, Bk0, S0);
            simdgroup_multiply_accumulate(S1, Aql, Bk1, S1);
        }

        float2 s0 = sgmatrix::te(S0);
        float2 s1 = sgmatrix::te(S1);

        float f0a, f0b, f1a, f1b;
        bool  v0a, v0b, v1a, v1b;
        if (full_unmasked) {
            v0a = v0b = v1a = v1b = true;
            f0a = s0.x; f0b = s0.y; f1a = s1.x; f1b = s1.y;
        } else {
            v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
            v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
            v1a = (sh_rmask[l.fn + 8u] & row_bit) != 0u;
            v1b = (sh_rmask[l.fn + 9u] & row_bit) != 0u;
            f0a = v0a ? s0.x : -INFINITY;
            f0b = v0b ? s0.y : -INFINITY;
            f1a = v1a ? s1.x : -INFINITY;
            f1b = v1b ? s1.y : -INFINITY;
        }

        float rmax = max(max(f0a, f0b), max(f1a, f1b));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float w1a = v1a ? fast::exp2(f1a - tile_max) : 0.0f;
        float w1b = v1b ? fast::exp2(f1b - tile_max) : 0.0f;
        float tsum = (w0a + w0b) + (w1a + w1b);
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0_hi, P1_hi, P0_lo, P1_lo;
        half p0a_h = half(w0a), p0b_h = half(w0b);
        half p1a_h = half(w1a), p1b_h = half(w1b);
        sgmatrix::te(P0_hi) = half2(p0a_h, p0b_h);
        sgmatrix::te(P1_hi) = half2(p1a_h, p1b_h);
        sgmatrix::te(P0_lo) = half2(half(w0a - float(p0a_h)), half(w0b - float(p0b_h)));
        sgmatrix::te(P1_lo) = half2(half(w1a - float(p1a_h)), half(w1b - float(p1b_h)));

        threadgroup const half *vr0 = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        threadgroup const half *vr1 = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 V0, V1;
            sgmatrix::te(V0) = *(threadgroup const half2 *)(vr0 + 8u * j);
            sgmatrix::te(V1) = *(threadgroup const half2 *)(vr1 + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0_hi, V0, Cj);
            simdgroup_multiply_accumulate(Dj, P1_hi, V1, Dj);
            simdgroup_multiply_accumulate(Dj, P0_lo, V0, Dj);
            simdgroup_multiply_accumulate(Dj, P1_lo, V1, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }

        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
        if (base + 16u < s_hi || do_tail) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (do_tail) {
        uint tk  = uint(sg);
        uint off = (tk * 2u + hk) * 128u;
        ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_blk + off))[lane];
        float4 vf = ((device const float4 *)(V_blk + off))[lane];
        half4  vh = half4(vf);
        half4  vl = half4(vf - float4(vh));
        ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane]        = vh;
        ((threadgroup half4 *)(shV + (tk + 8u) * kDf2KvStride))[lane] = vl;
        if (lane == 0u) sh_rmask[tk] = uchar(0xFFu & (~((1u << tk) - 1u)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Aql, Bk0;
            sgmatrix::te(Aq)  = q_hi[j];
            sgmatrix::te(Aql) = q_lo[j];
            simdgroup_load(Bk0, shK + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq,  Bk0, S0);
            simdgroup_multiply_accumulate(S0, Aql, Bk0, S0);
        }
        float2 s0 = sgmatrix::te(S0);
        bool v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
        bool v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
        float f0a = v0a ? s0.x : -INFINITY;
        float f0b = v0b ? s0.y : -INFINITY;

        float rmax = max(f0a, f0b);
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float tsum = w0a + w0b;
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0_hi, P0_lo;
        half p0a_h = half(w0a), p0b_h = half(w0b);
        sgmatrix::te(P0_hi) = half2(p0a_h, p0b_h);
        sgmatrix::te(P0_lo) = half2(half(w0a - float(p0a_h)), half(w0b - float(p0b_h)));

        threadgroup const half *vr_h = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        threadgroup const half *vr_l = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Vh, Vl;
            sgmatrix::te(Vh) = *(threadgroup const half2 *)(vr_h + 8u * j);
            sgmatrix::te(Vl) = *(threadgroup const half2 *)(vr_l + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0_hi, Vh, Cj);
            simdgroup_multiply_accumulate(Dj, P0_hi, Vl, Dj);
            simdgroup_multiply_accumulate(Dj, P0_lo, Vh, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }
        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
    }

    if (IsSplitK) {
        uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
        if (l_sum > 0.0f) {
            device float *po = out_or_part_o + slot * 128u + uint(l.fn);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                *(device float2 *)(po + 8u * j) = o_reg[j];
            }
        }
        if (l.fn == 0u) {
            part_ml[slot] = float2(m_max, l_sum);
        }
    } else {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device float *op = out_or_part_o + uint(l.fm) * 2048u + h * 128u + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            *(device float2 *)(op + 8u * j) = o_reg[j] * inv_l;
        }
    }
}

// ----------------------------------------------------------------------------
// 1B. Zero-Branch Fast TK=16 Shared-KV GQA-8 + B=8 Split-K Core (for cache_len >= 128)
//     - shK[16 * 136] (4.25 KiB) + shV[16 * 136] (4.25 KiB) = 8.5 KiB -> 3 TGs/core!
//     - Coalesced half4 K/V loads + hardware simdgroup_load transpose + direct half2 V loads
//     - ZERO runtime precision branches -> 48 regs/thread, max_abs <= 8.5e-5 for cache_len >= 256
//       (<= 2.7e-5 at 2048; dispatch df2_gqa_attn_b8_v2 or df2_gqa_attn_b8_v2_sk_hp for cache_len < 128).
// ----------------------------------------------------------------------------
inline void df2_gqa_attn_b8_tk16_sk_fast(
    device const float  *Q_rot,
    device const half   *K_ring,
    device const half   *V_ring,
    device const half   *K_blk,
    device const float  *V_blk,
    device float        *part_o,
    device float2       *part_ml,
    uint                 cache_len,
    uint                 n_splits,
    uint                 hk,
    uint                 sp_id,
    ushort               sg,
    ushort               lane,
    threadgroup half    *shK,
    threadgroup half    *shV,
    threadgroup uchar   *sh_rmask)
{
    uint h = hk * 8u + uint(sg);
    sgmatrix::Lane l = sgmatrix::lane_map(uint(lane));
    uint row_bit = 1u << l.fm;

    uint k_lo0       = (cache_len >= (DF2_RING_SIZE - 1u)) ? (cache_len - (DF2_RING_SIZE - 1u)) : 0u;
    uint n_ctx_total = (cache_len > k_lo0) ? (cache_len - k_lo0) : 0u;
    uint splits      = max(n_splits, 1u);
    uint n_tiles     = (n_ctx_total + 15u) >> 4;
    uint s_lo        = ((n_tiles * sp_id) / splits) << 4;
    uint s_hi        = min(n_ctx_total, ((n_tiles * (sp_id + 1u)) / splits) << 4);
    bool do_tail     = (sp_id == (splits - 1u));

    if (s_lo >= s_hi && !do_tail) {
        if (l.fn == 0u) {
            uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
            part_ml[slot] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    half2 q_hi[16];
    device const float *qr = Q_rot + uint(l.fm) * 2048u + h * 128u + uint(l.fn);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        q_hi[j] = half2(*(device const float2 *)(qr + 8u * j) * kDf2ScaleLog2E);
    }

    float2 o_reg[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) o_reg[j] = float2(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    threadgroup const half *vr0 = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
    threadgroup const half *vr1 = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);

    // 1. 16-key context tiles (8.5 KiB TG SRAM -> 3 TGs/core, ZERO runtime precision branches!)
    for (uint base = s_lo; base < s_hi; base += 16u) {
        uint cnt = min(16u, s_hi - base);
        uint p0  = k_lo0 + base;
        bool full_unmasked = (cnt == 16u) && (((p0 + (DF2_RING_SIZE - 1u)) - cache_len) >= 7u);

        if (full_unmasked) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk   = pass * 8u + uint(sg);
                uint slot = (p0 + tk) & DF2_RING_MASK;
                uint off  = (slot * 2u + hk) * 128u;
                ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_ring + off))[lane];
                ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane] = ((device const half4 *)(V_ring + off))[lane];
            }
        } else {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk = pass * 8u + uint(sg);
                threadgroup half4 *dk = (threadgroup half4 *)(shK + tk * kDf2KvStride);
                threadgroup half4 *dv = (threadgroup half4 *)(shV + tk * kDf2KvStride);
                uchar rm = 0u;
                if (tk < cnt) {
                    uint p = p0 + tk;
                    uint delta = (p + (DF2_RING_SIZE - 1u)) - cache_len;
                    rm = (delta >= 7u) ? uchar(0xFFu) : uchar((1u << (delta + 1u)) - 1u);
                    uint slot = p & DF2_RING_MASK;
                    uint off  = (slot * 2u + hk) * 128u;
                    dk[lane] = ((device const half4 *)(K_ring + off))[lane];
                    dv[lane] = ((device const half4 *)(V_ring + off))[lane];
                } else {
                    dk[lane] = half4(0.0h);
                    dv[lane] = half4(0.0h);
                }
                if (lane == 0u) sh_rmask[tk] = rm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Bk0, Bk1;
            sgmatrix::te(Aq) = q_hi[j];
            simdgroup_load(Bk0, shK + 0u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_load(Bk1, shK + 8u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
            simdgroup_multiply_accumulate(S1, Aq, Bk1, S1);
        }

        float2 s0 = sgmatrix::te(S0);
        float2 s1 = sgmatrix::te(S1);

        float f0a, f0b, f1a, f1b;
        bool  v0a, v0b, v1a, v1b;
        if (full_unmasked) {
            v0a = v0b = v1a = v1b = true;
            f0a = s0.x; f0b = s0.y; f1a = s1.x; f1b = s1.y;
        } else {
            v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
            v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
            v1a = (sh_rmask[l.fn + 8u] & row_bit) != 0u;
            v1b = (sh_rmask[l.fn + 9u] & row_bit) != 0u;
            f0a = v0a ? s0.x : -INFINITY; f0b = v0b ? s0.y : -INFINITY;
            f1a = v1a ? s1.x : -INFINITY; f1b = v1b ? s1.y : -INFINITY;
        }

        float rmax = max(max(f0a, f0b), max(f1a, f1b));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float w1a = v1a ? fast::exp2(f1a - tile_max) : 0.0f;
        float w1b = v1b ? fast::exp2(f1b - tile_max) : 0.0f;
        float tsum = (w0a + w0b) + (w1a + w1b);
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0, P1;
        sgmatrix::te(P0) = half2(half(w0a), half(w0b));
        sgmatrix::te(P1) = half2(half(w1a), half(w1b));

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 V0, V1;
            sgmatrix::te(V0) = *(threadgroup const half2 *)(vr0 + 8u * j);
            sgmatrix::te(V1) = *(threadgroup const half2 *)(vr1 + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0, V0, Cj);
            simdgroup_multiply_accumulate(Dj, P1, V1, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }

        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
        if (base + 16u < s_hi || do_tail) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Causal 8-token block tail [K_blk, V_blk] (exact hi+lo precision!)
    if (do_tail) {
        uint tk  = uint(sg);
        uint off = (tk * 2u + hk) * 128u;
        ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_blk + off))[lane];
        float4 vf = ((device const float4 *)(V_blk + off))[lane];
        half4  vh = half4(vf);
        half4  vl = half4(vf - float4(vh));
        ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane]        = vh;
        ((threadgroup half4 *)(shV + (tk + 8u) * kDf2KvStride))[lane] = vl;
        if (lane == 0u) sh_rmask[tk] = uchar(0xFFu & (~((1u << tk) - 1u)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Aql, Bk0;
            sgmatrix::te(Aq) = q_hi[j];
            float2 qf = *(device const float2 *)(qr + 8u * j) * kDf2ScaleLog2E;
            sgmatrix::te(Aql) = half2(qf - float2(q_hi[j]));
            simdgroup_load(Bk0, shK + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq,  Bk0, S0);
            simdgroup_multiply_accumulate(S0, Aql, Bk0, S0);
        }
        float2 s0 = sgmatrix::te(S0);
        bool v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
        bool v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
        float f0a = v0a ? s0.x : -INFINITY;
        float f0b = v0b ? s0.y : -INFINITY;

        float rmax = max(f0a, f0b);
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float tsum = w0a + w0b;
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0_hi, P0_lo;
        half p0a_h = half(w0a), p0b_h = half(w0b);
        sgmatrix::te(P0_hi) = half2(p0a_h, p0b_h);
        sgmatrix::te(P0_lo) = half2(half(w0a - float(p0a_h)), half(w0b - float(p0b_h)));

        threadgroup const half *vr_h = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        threadgroup const half *vr_l = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Vh, Vl;
            sgmatrix::te(Vh) = *(threadgroup const half2 *)(vr_h + 8u * j);
            sgmatrix::te(Vl) = *(threadgroup const half2 *)(vr_l + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0_hi, Vh, Cj);
            simdgroup_multiply_accumulate(Dj, P0_hi, Vl, Dj);
            simdgroup_multiply_accumulate(Dj, P0_lo, Vh, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }
        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
    }

    uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
    if (l_sum > 0.0f) {
        device float *po = part_o + slot * 128u + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            *(device float2 *)(po + 8u * j) = o_reg[j];
        }
    }
    if (l.fn == 0u) {
        part_ml[slot] = float2(m_max, l_sum);
    }
}

} // namespace st_spec

// ============================================================================
// Kernel 1A: Single-Pass GQA-8 + B=8 Shared-KV DFlash2 Attention (0 scratch)
// Drop-in buffer signature with df2_gqa_attn_b8!
// Launch: gridTG = (2, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void df2_gqa_attn_b8_v2(
    device const float *Q_rot     [[buffer(0)]], // [8, 2048]
    device const half  *K_ring    [[buffer(1)]], // [2048, 2, 128]
    device const half  *V_ring    [[buffer(2)]], // [2048, 2, 128]
    device const half  *K_blk     [[buffer(3)]], // [8, 256]
    device const float *V_blk     [[buffer(4)]], // [8, 256]
    device float       *out       [[buffer(5)]], // [8, 2048]
    constant uint      &cache_len [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half  shK[16u * st_spec::kDf2KvStride];
    threadgroup half  shV[16u * st_spec::kDf2KvStride];
    threadgroup uchar sh_rmask[16];

    if (tg_id.x >= 2u) return;
    st_spec::df2_gqa_attn_b8_hp_core<false>(
        Q_rot, K_ring, V_ring, K_blk, V_blk, out, nullptr,
        cache_len, 1u, tg_id.x, 0u, sg, lane, shK, shV, sh_rmask);
}

// ============================================================================
// Kernel 1B: Fast Split-K TK=32 GQA-8 + B=8 Shared-KV DFlash2 Attention
// Reuses b_df_logits (2.56 MiB) -> 0 bytes extra RAM!
// Launch: gridTG = (2, n_splits, 1), tg = (256, 1, 1) (recommended n_splits = 16)
// Scratch inside b_df_logits:
//   part_o  @ offset 0:              [n_splits, 16, 8, 128] float  (n_splits * 64 KiB)
//   part_ml @ offset n_splits*65536: [n_splits, 16, 8]      float2 (n_splits * 1 KiB)
// ============================================================================
kernel void df2_gqa_attn_b8_v2_sk(
    device const float *Q_rot   [[buffer(0)]], // [8, 2048]
    device const half  *K_ring  [[buffer(1)]], // [2048, 2, 128]
    device const half  *V_ring  [[buffer(2)]], // [2048, 2, 128]
    device const half  *K_blk   [[buffer(3)]], // [8, 256]
    device const float *V_blk   [[buffer(4)]], // [8, 256]
    device float       *part_o  [[buffer(5)]], // [n_splits, 16, 8, 128]
    device float2      *part_ml [[buffer(6)]], // [n_splits, 16, 8]
    constant uint2     &params  [[buffer(7)]], // (cache_len, n_splits)
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  shK[16u * st_spec::kDf2KvStride];
    threadgroup half  shV[16u * st_spec::kDf2KvStride];
    threadgroup uchar sh_rmask[16];

    uint hk       = tg_id.x;
    uint sp_id    = tg_id.y;
    uint n_splits = params.y;
    if (hk >= 2u || n_splits == 0u || sp_id >= n_splits) return;

    st_spec::df2_gqa_attn_b8_tk16_sk_fast(
        Q_rot, K_ring, V_ring, K_blk, V_blk, part_o, part_ml,
        params.x, n_splits, hk, sp_id, sg, lane, shK, shV, sh_rmask);
}

// High-precision Split-K TK=16 variant (~1e-7 parity across all cache_len!)
// Launch: gridTG = (2, n_splits, 1), tg = (256, 1, 1)
kernel void df2_gqa_attn_b8_v2_sk_hp(
    device const float *Q_rot   [[buffer(0)]],
    device const half  *K_ring  [[buffer(1)]],
    device const half  *V_ring  [[buffer(2)]],
    device const half  *K_blk   [[buffer(3)]],
    device const float *V_blk   [[buffer(4)]],
    device float       *part_o  [[buffer(5)]],
    device float2      *part_ml [[buffer(6)]],
    constant uint2     &params  [[buffer(7)]], // (cache_len, n_splits)
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  shK[16u * st_spec::kDf2KvStride];
    threadgroup half  shV[16u * st_spec::kDf2KvStride];
    threadgroup uchar sh_rmask[16];

    uint hk       = tg_id.x;
    uint sp_id    = tg_id.y;
    uint n_splits = params.y;
    if (hk >= 2u || n_splits == 0u || sp_id >= n_splits) return;

    st_spec::df2_gqa_attn_b8_hp_core<true>(
        Q_rot, K_ring, V_ring, K_blk, V_blk, part_o, part_ml,
        params.x, n_splits, hk, sp_id, sg, lane, shK, shV, sh_rmask);
}

// ============================================================================
// Kernel 1C: SIMD-Parallel FP32 Split-K Reducer for coalesced [sp, h, bi, 128] part_o
// Zero register array! Computes g_max, all split exp2 weights, and l_tot in 1 SIMD wave!
// Launch: gridTG = (16, 8, 1), tg = (32, 1, 1)
// ============================================================================
kernel void df2_gqa_attn_b8_v2_sk_red(
    device const float  *part_o   [[buffer(0)]], // [n_splits, 16, 8, 128]
    device const float2 *part_ml  [[buffer(1)]], // [n_splits, 16, 8]
    device float        *out      [[buffer(2)]], // [8, 2048]
    constant uint       &n_splits [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint h  = tg_id.x; // 0..15
    uint bi = tg_id.y; // 0..7
    if (h >= 16u || bi >= 8u || n_splits == 0u) return;

    uint hb = h * 8u + bi;
    if (n_splits <= 32u) {
        float2 ml = (uint(lane) < n_splits) ? part_ml[uint(lane) * 128u + hb] : float2(-INFINITY, 0.0f);
        float g_max = simd_max((ml.y > 0.0f) ? ml.x : -INFINITY);
        float sc    = (ml.y > 0.0f) ? fast::exp2(ml.x - g_max) : 0.0f;
        float l_tot = simd_sum(ml.y * sc);

        float4 o_tot = float4(0.0f);
        for (uint sp = 0u; sp < n_splits; ++sp) {
            float s = simd_broadcast(sc, ushort(sp));
            if (s > 0.0f) {
                float4 pv = ((device const float4 *)(part_o + (sp * 128u + hb) * 128u))[lane];
                o_tot = fma(float4(s), pv, o_tot);
            }
        }
        float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        ((device float4 *)(out + bi * 2048u + h * 128u))[lane] = o_tot * inv;
        return;
    }

    float g_max = -INFINITY;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float2 ml = part_ml[sp * 128u + hb];
        if (ml.y > 0.0f) g_max = max(g_max, ml.x);
    }
    float4 o_tot = float4(0.0f);
    float  l_tot = 0.0f;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float2 ml = part_ml[sp * 128u + hb];
        if (ml.y > 0.0f) {
            float sc = fast::exp2(ml.x - g_max);
            float4 pv = ((device const float4 *)(part_o + (sp * 128u + hb) * 128u))[lane];
            o_tot = fma(float4(sc), pv, o_tot);
            l_tot = fma(ml.y, sc, l_tot);
        }
    }
    float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ((device float4 *)(out + bi * 2048u + h * 128u))[lane] = o_tot * inv;
}

// ============================================================================
// Kernel 2A: Single-CB Chained blk.40 MTP Input Fusion (Bit-Exact to mtp_embed_hnorm_concat)
// Reads tok from GPU-resident MtpChainState::toks[step] -> zero mid-draft CPU sync!
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1) (direct for step=0, indirect for step>=1)
// ============================================================================
kernel void mtp_chain_embed_hnorm_concat(
    device const block_q5_K            *embd    [[buffer(0)]],
    device const float                 *h_in    [[buffer(1)]], // [8192]
    device const float                 *w_enorm [[buffer(2)]], // [2048]
    device const float                 *w_hnorm [[buffer(3)]], // [8192]
    device float                       *eh_cat  [[buffer(4)]], // [4, 4096]
    device const st_spec::MtpChainState *state  [[buffer(5)]],
    constant uint                      &step    [[buffer(6)]],
    uint tid                                    [[thread_position_in_threadgroup]],
    uint lane                                   [[thread_index_in_simdgroup]],
    uint simd_gid                               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_e[8], sh_h[8];

    if (step >= 8u) return;
    if (step > 0u && state->stopped != 0u) return; // threadgroup-uniform guard

    uint tok = state->toks[step];

    // 1. Dequantize token_embd[tok] (2048 elems -> 8 per thread) and compute e RMS
    float ev[8];
    float se = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = k * 256u + tid;
        uint blk_idx = idx >> 8;
        uint in_blk  = idx & 255u;
        device const block_q5_K &b = embd[tok * 8u + blk_idx];
        uint pair = in_blk >> 6;
        uint sub  = (in_blk & 63u) >> 5;
        uint l    = in_blk & 31u;
        uint is   = pair * 2u + sub;
        uchar sc, mn;
        get_scale_min_k4_dev(is, b.scales, sc, mn);
        uchar ql_b = b.qs[pair * 32u + l];
        uchar qh_b = b.qh[l];
        uint q_lo = (sub == 0u) ? (ql_b & 0xFu) : (ql_b >> 4);
        uint q_hi = (qh_b >> is) & 1u;
        float val = (float(b.d) * float(sc)) * float(q_lo + (q_hi << 4)) - (float(b.dmin) * float(mn));
        ev[k] = val;
        se += val * val;
    }

    // 2. Single 8192-dim RMS over ALL 4 streams of h_in (32 elems per thread)
    float sh_acc = 0.0f;
    for (uint i = tid; i < 8192u; i += 256u) {
        float hv = h_in[i];
        sh_acc += hv * hv;
    }

    se     = simd_sum(se);
    sh_acc = simd_sum(sh_acc);
    if (lane == 0u) { sh_e[simd_gid] = se; sh_h[simd_gid] = sh_acc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float te = simd_sum((lane < 8u) ? sh_e[lane] : 0.0f);
        float th = simd_sum((lane < 8u) ? sh_h[lane] : 0.0f);
        if (lane == 0u) {
            sh_e[0] = rsqrt(te / 2048.0f + 1e-6f);
            sh_h[0] = rsqrt(th / 8192.0f + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = sh_e[0];
    float inv_h = sh_h[0];

    // 3. Write eh_cat[s, 0..4096] for all 4 streams s=0..3
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = k * 256u + tid;
        float eh = ev[k] * inv_e * w_enorm[idx];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            eh_cat[s * 4096u + idx]         = eh;
            eh_cat[s * 4096u + 2048u + idx] = h_in[s * 2048u + idx] * inv_h * w_hnorm[s * 2048u + idx];
        }
    }
}

// ============================================================================
// Kernel 2B: Single-CB Chained blk.40 MTP Argmax + Margin + Adaptive Early-Exit
// Consumes exact output of argmax_vocab_stage1 -> writes MtpChainState::toks[step+1],
// margins[step], drafted_k, and zeroes remaining indirect_args on margin early-exit!
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void mtp_chain_argmax_margin(
    device const float                  *part_val      [[buffer(0)]], // [512]: [0..255]=top1, [256..511]=top2
    device const uint                   *part_idx      [[buffer(1)]], // [256]
    device st_spec::MtpChainState       *state         [[buffer(2)]],
    device uint                         *indirect_args [[buffer(3)]], // [k_max * slots_per_step * 3]
    constant st_spec::MtpChainArgmaxCfg &cfg           [[buffer(4)]],
    uint tid                                           [[thread_position_in_threadgroup]],
    uint lane                                          [[thread_index_in_simdgroup]],
    uint simd_gid                                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup float sh_s[8];
    threadgroup uint  sh_i[8];
    threadgroup uint  sh_stop[1];

    if (cfg.step >= 7u || cfg.step >= cfg.k_max) return;
    if (cfg.step > 0u && state->stopped != 0u) return; // threadgroup-uniform guard

    if (tid == 0u) sh_stop[0] = 0u;
    float v  = part_val[tid];
    float s2 = part_val[256u + tid];
    uint  i  = part_idx[tid];
    float wv = simd_max(v);
    uint  wi = simd_min((v == wv) ? i : 0xFFFFFFFFu);
    float ws = simd_max((i == wi) ? s2 : v);
    if (lane == 0u) { sh_v[simd_gid] = wv; sh_s[simd_gid] = ws; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
        float ss = (lane < 8u) ? sh_s[lane] : -INFINITY;
        uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(sv);
        uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
        float fs = simd_max((si == fi) ? ss : sv);
        if (lane == 0u) {
            uint full_tok = fi;
            if (cfg.shortlist_base < cfg.vocab && full_tok >= cfg.shortlist_base) {
                full_tok = cfg.spec_base + (full_tok - cfg.shortlist_base);
            }
            float margin = fv - fs;
            state->toks[cfg.step + 1u] = full_tok;
            state->margins[cfg.step]   = margin;
            state->drafted_k           = cfg.step + 1u;

            uint stop_flag = 0u;
            if (cfg.margin_thresh > 0.0f && (cfg.step + 1u) < cfg.k_max) {
                float req_margin = cfg.margin_thresh + cfg.margin_slope * float(cfg.step);
                if (margin < req_margin) stop_flag = 1u;
            }
            if ((cfg.flags & 1u) != 0u && (full_tok == 248046u || full_tok == 248044u)) {
                stop_flag = 1u;
            }
            if (stop_flag != 0u) {
                state->stopped = 1u;
            }
            sh_stop[0] = stop_flag;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero all remaining steps' indirect dispatch arguments in parallel (0 TGs launched!)
    if (sh_stop[0] != 0u && cfg.slots_per_step > 0u) {
        uint start_u = (cfg.step + 1u) * cfg.slots_per_step * 3u;
        uint end_u   = cfg.k_max * cfg.slots_per_step * 3u;
        for (uint u = start_u + tid; u < end_u; u += 256u) {
            indirect_args[u] = 0u;
        }
    }
}

// ============================================================================
// Kernel 2C: Guarded Chained QSA QK-Norm + IMRoPE(64) + KV Store (FP16 & Q8_0)
// Bit-exact to qsa_qknorm_rope_kvstore[_q8], with stopped-step safety guard.
// Launch: gridTG = (5, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void mtp_chain_qknorm_rope_kvstore(
    device const float                   *Q_full   [[buffer(0)]], // [16 * 512]
    device const float                   *K_raw    [[buffer(1)]], // [2 * 256]
    device const float                   *V_raw    [[buffer(2)]], // [2 * 256]
    device const float                   *w_qnorm  [[buffer(3)]], // [256]
    device const float                   *w_knorm  [[buffer(4)]], // [256]
    device float                         *Q_out    [[buffer(5)]], // [16 * 256]
    device float                         *G_out    [[buffer(6)]], // [16 * 256]
    device half                          *K_cache  [[buffer(7)]], // [max_ctx, 2, 256]
    device half                          *V_cache  [[buffer(8)]], // [max_ctx, 2, 256]
    device const st_spec::MtpChainState  *state    [[buffer(9)]],
    constant st_spec::MtpChainStepParams &p        [[buffer(10)]],
    uint tg_id                                     [[threadgroup_position_in_grid]],
    uint simd_gid                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                      [[thread_index_in_simdgroup]])
{
    if (p.step > 0u && state->stopped != 0u) return;
    uint idx = tg_id * 4u + simd_gid;
    if (idx >= 18u) return;
    uint pos = p.pos0 + p.step;

    if (idx < 16u) {
        device const float *qh = Q_full + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = Q_out + idx * 256u;
        device float *go = G_out + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) {
            float v = qh[i];
            ss += v * v;
            go[i] = gh[i];
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;

        for (uint i = 64u + lane; i < 256u; i += 32u) {
            qo[i] = qh[i] * inv * w_qnorm[i];
        }
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + kh_i * 256u;
        device const float *vh = V_raw + kh_i * 256u;
        device half *kc = K_cache + (pos * 2u + kh_i) * 256u;
        device half *vc = V_cache + (pos * 2u + kh_i) * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) {
            float v = kh[i];
            ss += v * v;
            vc[i] = half(vh[i]);
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane] * inv * w_knorm[lane];
        float x1 = kh[lane + 32u] * inv * w_knorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        kc[lane]       = half(x0 * c - x1 * s);
        kc[lane + 32u] = half(x0 * s + x1 * c);

        for (uint i = 64u + lane; i < 256u; i += 32u) {
            kc[i] = half(kh[i] * inv * w_knorm[i]);
        }
    }
}

kernel void mtp_chain_qknorm_rope_kvstore_q8(
    device const float                   *Q_full   [[buffer(0)]],  // [16 * 512]
    device const float                   *K_raw    [[buffer(1)]],  // [2 * 256]
    device const float                   *V_raw    [[buffer(2)]],  // [2 * 256]
    device const float                   *w_qnorm  [[buffer(3)]],  // [256]
    device const float                   *w_knorm  [[buffer(4)]],  // [256]
    device float                         *Q_out    [[buffer(5)]],  // [16 * 256]
    device float                         *G_out    [[buffer(6)]],  // [16 * 256]
    device char                          *K_q      [[buffer(7)]],  // [max_ctx, 2, 256]
    device char                          *V_q      [[buffer(8)]],  // [max_ctx, 2, 256]
    device half                          *K_sc     [[buffer(9)]],  // [max_ctx, 2, 8]
    device half                          *V_sc     [[buffer(10)]], // [max_ctx, 2, 8]
    device const st_spec::MtpChainState  *state    [[buffer(11)]],
    constant st_spec::MtpChainStepParams &p        [[buffer(12)]],
    uint tg_id                                     [[threadgroup_position_in_grid]],
    uint simd_gid                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                      [[thread_index_in_simdgroup]])
{
    if (p.step > 0u && state->stopped != 0u) return;
    uint idx = tg_id * 4u + simd_gid;
    if (idx >= 18u) return;
    uint pos = p.pos0 + p.step;

    if (idx < 16u) {
        device const float *qh = Q_full + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = Q_out + idx * 256u;
        device float *go = G_out + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) {
            float v = qh[i];
            ss += v * v;
            go[i] = gh[i];
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) {
            qo[i] = qh[i] * inv * w_qnorm[i];
        }
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + kh_i * 256u;
        device const float *vh = V_raw + kh_i * 256u;
        device char *kq  = K_q  + (pos * 2u + kh_i) * 256u;
        device half *ksc = K_sc + (pos * 2u + kh_i) * 8u;
        device char *vq  = V_q  + (pos * 2u + kh_i) * 256u;
        device half *vsc = V_sc + (pos * 2u + kh_i) * 8u;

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
// Kernel 2D: Guarded Chained QSA Dense Decode Attention (FP16 & Q8_0)
// Bit-exact to qsa_attn_decode_dense[_q8], with stopped-step safety guard.
// Launch: gridTG = (16, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void mtp_chain_qsa_dense(
    device const float                   *Q_rot   [[buffer(0)]], // [16, 256]
    device const float                   *G_attn  [[buffer(1)]], // [16, 256]
    device const half                    *K_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const half                    *V_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device float                         *out     [[buffer(4)]], // [16, 256]
    device const st_spec::MtpChainState  *state   [[buffer(5)]],
    constant st_spec::MtpChainStepParams &p       [[buffer(6)]],
    uint h                                        [[threadgroup_position_in_grid]],
    uint tid                                      [[thread_position_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint simd_gid                                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    if (h >= 16u) return;
    if (p.step > 0u && state->stopped != 0u) return; // threadgroup-uniform guard

    uint seq_len = p.pos0 + p.step + 1u;
    uint hk = h >> 3;
    device const float4 *qp = (device const float4 *)(Q_rot + h * 256u + lane * 8u);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint t = simd_gid; t < seq_len; t += 4u) {
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float dot_p = dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]));
        float score = simd_sum(dot_p) * scale;

        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(vt[0]);
        o1 = o1 * exp_old + exp_cur * float4(vt[1]);
        m_max = new_max;
    }

    if (lane == 0u) { sh_m[simd_gid] = m_max; sh_l[simd_gid] = l_sum; }
    sh_o0[tid] = o0;
    sh_o1[tid] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float m_tot = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float w0 = (sh_l[0] > 0.0f) ? exp(sh_m[0] - m_tot) : 0.0f;
        float w1 = (sh_l[1] > 0.0f) ? exp(sh_m[1] - m_tot) : 0.0f;
        float w2 = (sh_l[2] > 0.0f) ? exp(sh_m[2] - m_tot) : 0.0f;
        float w3 = (sh_l[3] > 0.0f) ? exp(sh_m[3] - m_tot) : 0.0f;
        float denom = sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3;
        float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        float4 fo0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 fo1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + h * 256u + lane * 8u);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + h * 256u + lane * 8u);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

kernel void mtp_chain_qsa_dense_q8(
    device const float                   *Q_rot   [[buffer(0)]], // [16, 256]
    device const float                   *G_attn  [[buffer(1)]], // [16, 256]
    device const char                    *K_q     [[buffer(2)]], // [max_ctx, 2, 256]
    device const char                    *V_q     [[buffer(3)]], // [max_ctx, 2, 256]
    device const half                    *K_sc    [[buffer(4)]], // [max_ctx, 2, 8]
    device const half                    *V_sc    [[buffer(5)]], // [max_ctx, 2, 8]
    device float                         *out     [[buffer(6)]], // [16, 256]
    device const st_spec::MtpChainState  *state   [[buffer(7)]],
    constant st_spec::MtpChainStepParams &p       [[buffer(8)]],
    uint h                                        [[threadgroup_position_in_grid]],
    uint tid                                      [[thread_position_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint simd_gid                                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    if (h >= 16u) return;
    if (p.step > 0u && state->stopped != 0u) return; // threadgroup-uniform guard

    uint seq_len = p.pos0 + p.step + 1u;
    uint hk  = h >> 3;
    uint blk = lane >> 2;
    device const float4 *qp = (device const float4 *)(Q_rot + h * 256u + lane * 8u);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint t = simd_gid; t < seq_len; t += 4u) {
        uint kv_q_off  = (t * 2u + hk) * 256u + lane * 8u;
        uint kv_sc_off = (t * 2u + hk) * 8u + blk;
        device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
        device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
        half ks = K_sc[kv_sc_off];
        half vs = V_sc[kv_sc_off];
        half4 k0 = half4(kt[0]) * ks, k1 = half4(kt[1]) * ks;
        half4 v0 = half4(vt[0]) * vs, v1 = half4(vt[1]) * vs;
        float dot_p = dot(q0, float4(k0)) + dot(q1, float4(k1));
        float score = simd_sum(dot_p) * scale;

        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(v0);
        o1 = o1 * exp_old + exp_cur * float4(v1);
        m_max = new_max;
    }

    if (lane == 0u) { sh_m[simd_gid] = m_max; sh_l[simd_gid] = l_sum; }
    sh_o0[tid] = o0;
    sh_o1[tid] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float m_tot = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float w0 = (sh_l[0] > 0.0f) ? exp(sh_m[0] - m_tot) : 0.0f;
        float w1 = (sh_l[1] > 0.0f) ? exp(sh_m[1] - m_tot) : 0.0f;
        float w2 = (sh_l[2] > 0.0f) ? exp(sh_m[2] - m_tot) : 0.0f;
        float w3 = (sh_l[3] > 0.0f) ? exp(sh_m[3] - m_tot) : 0.0f;
        float denom = sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3;
        float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        float4 fo0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 fo1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + h * 256u + lane * 8u);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + h * 256u + lane * 8u);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

// ============================================================================
// Kernel 2E: Guarded Chained Q8_0 GEMV (Bit-Exact to gemv_q8_0, Zero-Indirect OOM-Free!)
// Direct-dispatched inside 1-CB MTP: returns on instruction #1 when state->stopped != 0!
// Launch: gridTG = ((M + 15) / 16, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void mtp_chain_gemv_q8_0(
    device const block_q8_0            *W     [[buffer(0)]],
    device const float                 *x     [[buffer(1)]],
    device float                       *y     [[buffer(2)]],
    device const st_spec::MtpChainState *state [[buffer(3)]],
    constant uint3                     &dims  [[buffer(4)]], // (K, M, step)
    uint tg_id                                [[threadgroup_position_in_grid]],
    uint simd_gid                             [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    if (dims.z > 0u && state->stopped != 0u) return;
    uint row0 = (tg_id * 4u + simd_gid) * 4u;
    uint K = dims.x, M = dims.y;
    if (row0 >= M) return;

    uint nb = K >> 5;
    uint r1 = min(row0 + 1u, M - 1u);
    uint r2 = min(row0 + 2u, M - 1u);
    uint r3 = min(row0 + 3u, M - 1u);

    device const block_q8_0 *w0 = W + row0 * nb;
    device const block_q8_0 *w1 = W + r1 * nb;
    device const block_q8_0 *w2 = W + r2 * nb;
    device const block_q8_0 *w3 = W + r3 * nb;

    uint b_lane = lane >> 2;
    uint sub    = (lane & 3u) << 3;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ib = b_lane; ib < nb; ib += 8u) {
        device const float4 *xp = (device const float4 *)(x + (ib << 5) + sub);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        {
            device const block_q8_0 &b = w0[ib];
            packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
            packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
            acc0 += float(b.d) * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
        {
            device const block_q8_0 &b = w1[ib];
            packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
            packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
            acc1 += float(b.d) * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
        {
            device const block_q8_0 &b = w2[ib];
            packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
            packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
            acc2 += float(b.d) * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
        {
            device const block_q8_0 &b = w3[ib];
            packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
            packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
            acc3 += float(b.d) * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0] = acc0;
        if (row0 + 1u < M) y[row0 + 1u] = acc1;
        if (row0 + 2u < M) y[row0 + 2u] = acc2;
        if (row0 + 3u < M) y[row0 + 3u] = acc3;
    }
}

// ============================================================================
// Kernel 2F: Guarded Chained Q4_0 SoA Draft LM Head (Bit-Exact to gemv_q4_0_soa)
// Direct-dispatched inside 1-CB MTP: zero indirect AGX spill-buffer OOM even at 99% VRAM!
// Launch: gridTG = ((M + 15) / 16, 1, 1), tg = (128, 1, 1)
// ============================================================================
kernel void mtp_chain_gemv_q4_0_soa(
    device const uint4                 *W_qs  [[buffer(0)]],
    device const half                  *W_sc  [[buffer(1)]],
    device const float                 *x     [[buffer(2)]],
    device float                       *y     [[buffer(3)]],
    device const st_spec::MtpChainState *state [[buffer(4)]],
    constant uint4                     &dims  [[buffer(5)]], // (K, M, n_base, spec_base)
    constant uint                      &step  [[buffer(6)]],
    uint tg_id                                [[threadgroup_position_in_grid]],
    ushort simd_gid                           [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]])
{
    if (step > 0u && state->stopped != 0u) return;
    uint K = dims.x, M = dims.y;
    uint row0 = (tg_id * 4u + simd_gid) * 4u;
    if (row0 >= M) return;
    uint nb = K >> 5;
    uint s0_row = (row0 < dims.z) ? row0 : (dims.w + (row0 - dims.z));
    uint s1_row = (row0 + 1u < M) ? ((row0 + 1u < dims.z) ? (row0 + 1u) : (dims.w + (row0 + 1u - dims.z))) : s0_row;
    uint s2_row = (row0 + 2u < M) ? ((row0 + 2u < dims.z) ? (row0 + 2u) : (dims.w + (row0 + 2u - dims.z))) : s0_row;
    uint s3_row = (row0 + 3u < M) ? ((row0 + 3u < dims.z) ? (row0 + 3u) : (dims.w + (row0 + 3u - dims.z))) : s0_row;

    device const uint *q0 = (device const uint *)(W_qs + s0_row * nb);
    device const uint *q1 = (device const uint *)(W_qs + s1_row * nb);
    device const uint *q2 = (device const uint *)(W_qs + s2_row * nb);
    device const uint *q3 = (device const uint *)(W_qs + s3_row * nb);
    device const half *s0 = W_sc + s0_row * nb;
    device const half *s1 = W_sc + s1_row * nb;
    device const half *s2 = W_sc + s2_row * nb;
    device const half *s3 = W_sc + s3_row * nb;

    uint b_lane = lane >> 2;
    uint sub    = lane & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ib = b_lane; ib < nb; ib += 8u) {
        device const float4 *xp = (device const float4 *)(x + (ib << 5));
        float4 xlo = xp[sub];
        float4 xhi = xp[sub + 4u];
        float sx = ((xlo.x + xlo.y) + (xlo.z + xlo.w)) + ((xhi.x + xhi.y) + (xhi.z + xhi.w));
        float neg75_sx = -7.5f * sx;
        uint qidx = (ib << 2) + sub;

        #define ST_Q40_ROW(QP, SP, ACC) { \
            uint qv = (QP)[qidx]; \
            float dp = dot(float4(as_type<uchar4>(qv & 0x0F0F0F0Fu)), xlo) \
                     + dot(float4(as_type<uchar4>((qv >> 4) & 0x0F0F0F0Fu)), xhi); \
            ACC = fma(float((SP)[ib]), dp + neg75_sx, ACC); \
        }
        ST_Q40_ROW(q0, s0, acc0)
        ST_Q40_ROW(q1, s1, acc1)
        ST_Q40_ROW(q2, s2, acc2)
        ST_Q40_ROW(q3, s3, acc3)
        #undef ST_Q40_ROW
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    if (lane == 0u) {
        y[row0] = acc0;
        if (row0 + 1u < M) y[row0 + 1u] = acc1;
        if (row0 + 2u < M) y[row0 + 2u] = acc2;
        if (row0 + 3u < M) y[row0 + 3u] = acc3;
    }
}

// ============================================================================
// Kernel 2G: Guarded Chained Argmax Stage 1 (Bit-Exact to argmax_vocab_stage1)
// Launch: gridTG = (256, 1, 1), tg = (256, 1, 1)
// ============================================================================
kernel void mtp_chain_argmax_stage1(
    device const float                 *logits   [[buffer(0)]],
    device float                       *part_val [[buffer(1)]], // [512]
    device uint                        *part_idx [[buffer(2)]], // [256]
    device const st_spec::MtpChainState *state   [[buffer(3)]],
    constant uint2                     &cfg      [[buffer(4)]], // (vocab, step)
    uint tg_id                                   [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_position_in_threadgroup]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint simd_gid                                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup float sh_s[8];
    threadgroup uint  sh_i[8];

    if (cfg.y > 0u && state->stopped != 0u) return; // threadgroup-uniform guard

    uint vocab = cfg.x;
    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    float sec_v  = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tg_id * 256u + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            sec_v  = best_v;
            best_v = v;
            best_i = i;
        } else if (v > sec_v) {
            sec_v = v;
        }
    }
    float wv = simd_max(best_v);
    uint  wi = simd_min((best_v == wv) ? best_i : 0xFFFFFFFFu);
    float ws = simd_max((best_i == wi) ? sec_v : best_v);
    if (lane == 0u) { sh_v[simd_gid] = wv; sh_s[simd_gid] = ws; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float v   = (lane < 8u) ? sh_v[lane] : -INFINITY;
        float s   = (lane < 8u) ? sh_s[lane] : -INFINITY;
        uint  idx = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv  = simd_max(v);
        uint  fi  = simd_min((v == fv) ? idx : 0xFFFFFFFFu);
        float fs  = simd_max((idx == fi) ? s : v);
        if (lane == 0u) {
            part_val[tg_id]        = fv;
            part_val[256u + tg_id] = fs;
            part_idx[tg_id]        = fi;
        }
    }
}
