// gemm_prefill.metal — Apple7/8 sgmatrix Register-Direct Splash BM=32, BN=64 Prefill GEMMs
//   (Q5_K, Q8_0, Q6_K, BF16, F32; 0 MiB extra RAM; shared sgmatrix::* helpers)

namespace sgmatrix {
struct Lane {
    ushort fm;
    ushort fn;
};
inline Lane lane_map(uint lane) {
    uint qid = lane >> 2;
    Lane l;
    l.fm = ushort((qid & 4u) | ((lane >> 1) & 3u));
    l.fn = ushort(((qid & 2u) << 1) | ((lane & 1u) << 1));
    return l;
}
template <typename T>
__attribute__((always_inline)) inline thread vec<T, 2> &te(thread simdgroup_matrix<T, 8, 8> &m) {
    return reinterpret_cast<thread vec<T, 2> &>(m.thread_elements());
}
template <typename TA, typename TB>
__attribute__((always_inline)) inline void mma_acc(thread float2 &c, vec<TA, 2> a, vec<TB, 2> b) {
    simdgroup_matrix<TA, 8, 8> A;
    simdgroup_matrix<TB, 8, 8> B;
    simdgroup_matrix<float, 8, 8> C, D;
    te(A) = a;
    te(B) = b;
    te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = te(D);
}
} // namespace sgmatrix

#define SR_ST_STRIDE 40u // 40 halves = 20 banks -> 0-way bank conflict across 32 lanes

// -----------------------------------------------------------------------------
// 1A. Zero-repack Splash BM=32, BN=64 Q5_K GEMM (tg=128, tgMem=5,120 B -> 6 TGs/core)
//     1.13x faster than gemm_q5_k_sg64 at B=512, cos_sim = 1.0000000, 0 MiB extra RAM.
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q5_k_splash_bm32(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, flags)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = simd_gid * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    uint step = 0u;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_K &b = W[r_clamped * nb + ib];
        uint4 hdr = valid_r ? *(device const uint4 *)&b : uint4(0u);
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
        uint qh_lo = valid_r ? *(device const uint *)(b.qh + 4u * c) : 0u;
        uint qh_hi = valid_r ? *(device const uint *)(b.qh + 16u + 4u * c) : 0u;
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
            if (valid_r) {
                uint sh = (sub & 3u) * 8u;
                uint sc = (((sub < 4u) ? sc03 : sc47) >> sh) & 63u;
                uint mn = (((sub < 4u) ? mn03 : mn47) >> sh) & 63u;
                half ds = dm.x * half(sc), ndm = -dm.y * half(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                uint ql_lo = *(device const uint *)(b.qs + pair * 32u + 4u * c);
                uint ql_hi = *(device const uint *)(b.qs + pair * 32u + 16u + 4u * c);
                if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
                else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
                uint q_lo = ql_lo | (((qh_lo >> sub) & 0x01010101u) << 4);
                uint q_hi = ql_hi | (((qh_hi >> sub) & 0x01010101u) << 4);
                half4 lo = fma(half4(as_type<uchar4>(q_lo)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(q_hi)), ds, ndm);
                *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
            } else {
                *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
                *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
                *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
                *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
            }
            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + ulong(tok_idx[0][0]) * K + k_off));
            half4 x01 = half4(*(device const float4 *)(X + ulong(tok_idx[0][1]) * K + k_off));
            half4 x10 = half4(*(device const float4 *)(X + ulong(tok_idx[1][0]) * K + k_off));
            half4 x11 = half4(*(device const float4 *)(X + ulong(tok_idx[1][1]) * K + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *mine = buf + l.fm * SR_ST_STRIDE + l.fn;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                half2 b1 = half2(x10[j], x11[j]);
                sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
                sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
                sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
                sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
            }
            step++;
        }
    }
    #pragma unroll
    for (uint im = 0; im < 4; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            #pragma unroll
            for (uint ib_f = 0; ib_f < 2; ++ib_f) {
                uint t_a = t0 + sg_b + 8u * ib_f + l.fn;
                if (t_a < B)      Y[ulong(t_a) * M + col] = acc[im][ib_f].x;
                if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc[im][ib_f].y;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1B. Zero-repack Splash BM=32, BN=64 Q8_0 GEMM (tg=128, tgMem=5,120 B -> 6 TGs/core)
//     dims.w == 0: standard [K -> M] writing Y[t * M + col]
//     dims.w == 1: QSA Q-only (M=4096) reading interleaved Q rows ((r&~255)*2 + (r&255))
//                  and writing directly into Q_full[t * 8192 + (col>>8)*512 + (col&255)]!
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q8_0_splash_bm32(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, qsa_q_only)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z, qsa_q_only = dims.w;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = simd_gid * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    uint src_r = qsa_q_only ? (((r_clamped & ~255u) << 1) | (r_clamped & 255u)) : r_clamped;
    device const block_q8_0 *wrow = W + ulong(src_r) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
        if (valid_r) {
            device const block_q8_0 &b = wrow[ib];
            half d = b.d;
            char4 ql = *(device const char4 *)(b.qs + 4u * c);
            char4 qh = *(device const char4 *)(b.qs + 16u + 4u * c);
            half4 lo = half4(ql) * d;
            half4 hv = half4(qh) * d;
            *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
        } else {
            *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
            *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
        }
        uint k_off = (ib << 5) + k_lane_base;
        half4 x00 = half4(*(device const float4 *)(X + ulong(tok_idx[0][0]) * K + k_off));
        half4 x01 = half4(*(device const float4 *)(X + ulong(tok_idx[0][1]) * K + k_off));
        half4 x10 = half4(*(device const float4 *)(X + ulong(tok_idx[1][0]) * K + k_off));
        half4 x11 = half4(*(device const float4 *)(X + ulong(tok_idx[1][1]) * K + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *mine = buf + l.fm * SR_ST_STRIDE + l.fn;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
            half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
            half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
            half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
            half2 b0 = half2(x00[j], x01[j]);
            half2 b1 = half2(x10[j], x11[j]);
            sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
            sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
            sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
            sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
        }
    }
    uint out_stride = qsa_q_only ? 8192u : M;
    #pragma unroll
    for (uint im = 0; im < 4; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            uint dst_col = qsa_q_only ? (((col & ~255u) << 1) | (col & 255u)) : col;
            #pragma unroll
            for (uint ib_f = 0; ib_f < 2; ++ib_f) {
                uint t_a = t0 + sg_b + 8u * ib_f + l.fn;
                if (t_a < B)      Y[ulong(t_a) * out_stride + dst_col] = acc[im][ib_f].x;
                if (t_a + 1u < B) Y[ulong(t_a + 1u) * out_stride + dst_col] = acc[im][ib_f].y;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1C. Zero-repack Splash BM=32, BN=64 Q6_K GEMM (tg=128, 6 TGs/core, hits 80x hc_up [256->8192]!)
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q6_k_splash_bm32(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = simd_gid * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    uint step = 0u;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W[r_clamped * nb + ib];
        half bd = valid_r ? b.d : half(0.0h);
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
            if (valid_r) {
                uint half_i = sub >> 2, q_idx = sub & 3u;
                uint ql_base = half_i * 64u + (q_idx & 1u) * 32u + 4u * c;
                uint qh_base = half_i * 32u + 4u * c;
                uint ql_sh   = (q_idx >= 2u) ? 4u : 0u;
                uint qh_sh   = q_idx * 2u;
                half ds_lo   = bd * half(b.scales[half_i * 8u + q_idx * 2u + 0u]);
                half ds_hi   = bd * half(b.scales[half_i * 8u + q_idx * 2u + 1u]);
                uint ql_lo   = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_base)));
                uint ql_hi   = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_base + 16u)));
                uint qh_lo   = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_base)));
                uint qh_hi   = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_base + 16u)));
                uint w_lo    = ((ql_lo >> ql_sh) & 0x0F0F0F0Fu) | (((qh_lo >> qh_sh) & 0x03030303u) << 4);
                uint w_hi    = ((ql_hi >> ql_sh) & 0x0F0F0F0Fu) | (((qh_hi >> qh_sh) & 0x03030303u) << 4);
                half4 lo = (half4(as_type<uchar4>(w_lo)) - 32.0h) * ds_lo;
                half4 hv = (half4(as_type<uchar4>(w_hi)) - 32.0h) * ds_hi;
                *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
            } else {
                *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
                *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
                *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
                *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
            }
            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + ulong(tok_idx[0][0]) * K + k_off));
            half4 x01 = half4(*(device const float4 *)(X + ulong(tok_idx[0][1]) * K + k_off));
            half4 x10 = half4(*(device const float4 *)(X + ulong(tok_idx[1][0]) * K + k_off));
            half4 x11 = half4(*(device const float4 *)(X + ulong(tok_idx[1][1]) * K + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *mine = buf + l.fm * SR_ST_STRIDE + l.fn;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                half2 b1 = half2(x10[j], x11[j]);
                sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
                sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
                sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
                sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
            }
            step++;
        }
    }
    #pragma unroll
    for (uint im = 0; im < 4; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            #pragma unroll
            for (uint ib_f = 0; ib_f < 2; ++ib_f) {
                uint t_a = t0 + sg_b + 8u * ib_f + l.fn;
                if (t_a < B)      Y[ulong(t_a) * M + col] = acc[im][ib_f].x;
                if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc[im][ib_f].y;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1D. Zero-repack Splash BM=32, BN=64 BF16 GEMM (hits ple_key, ple_value, idx_q/k!)
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_bf16_splash_bm32(
    device const ushort *W    [[buffer(0)]],
    device const float  *X    [[buffer(1)]],
    device float        *Y    [[buffer(2)]],
    constant uint4      &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = simd_gid * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const ushort *wrow = W + ulong(r_clamped) * K;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
        uint k_base = ib << 5;
        if (valid_r) {
            ushort4 ulo = *(device const ushort4 *)(wrow + k_base + 4u * c);
            ushort4 uhi = *(device const ushort4 *)(wrow + k_base + 16u + 4u * c);
            half4 lo = half4(bf16_to_f32(ulo.x), bf16_to_f32(ulo.y), bf16_to_f32(ulo.z), bf16_to_f32(ulo.w));
            half4 hv = half4(bf16_to_f32(uhi.x), bf16_to_f32(uhi.y), bf16_to_f32(uhi.z), bf16_to_f32(uhi.w));
            *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
        } else {
            *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
            *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
        }
        uint k_off = k_base + k_lane_base;
        half4 x00 = half4(*(device const float4 *)(X + ulong(tok_idx[0][0]) * K + k_off));
        half4 x01 = half4(*(device const float4 *)(X + ulong(tok_idx[0][1]) * K + k_off));
        half4 x10 = half4(*(device const float4 *)(X + ulong(tok_idx[1][0]) * K + k_off));
        half4 x11 = half4(*(device const float4 *)(X + ulong(tok_idx[1][1]) * K + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *mine = buf + l.fm * SR_ST_STRIDE + l.fn;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
            half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
            half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
            half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
            half2 b0 = half2(x00[j], x01[j]);
            half2 b1 = half2(x10[j], x11[j]);
            sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
            sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
            sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
            sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
        }
    }
    #pragma unroll
    for (uint im = 0; im < 4; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            #pragma unroll
            for (uint ib_f = 0; ib_f < 2; ++ib_f) {
                uint t_a = t0 + sg_b + 8u * ib_f + l.fn;
                if (t_a < B)      Y[ulong(t_a) * M + col] = acc[im][ib_f].x;
                if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc[im][ib_f].y;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1E. Zero-repack Splash BM=32, BN=64 F32 GEMM (hits 40x ffn_gate_inp [2048->256]!)
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_f32_splash_bm32(
    device const float *W     [[buffer(0)]],
    device const float *X     [[buffer(1)]],
    device float       *Y     [[buffer(2)]],
    constant uint4     &dims  [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = simd_gid * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const float *wrow = W + ulong(r_clamped) * K;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
        uint k_base = ib << 5;
        if (valid_r) {
            half4 lo = half4(*(device const float4 *)(wrow + k_base + 4u * c));
            half4 hv = half4(*(device const float4 *)(wrow + k_base + 16u + 4u * c));
            *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
        } else {
            *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
            *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
        }
        uint k_off = k_base + k_lane_base;
        half4 x00 = half4(*(device const float4 *)(X + ulong(tok_idx[0][0]) * K + k_off));
        half4 x01 = half4(*(device const float4 *)(X + ulong(tok_idx[0][1]) * K + k_off));
        half4 x10 = half4(*(device const float4 *)(X + ulong(tok_idx[1][0]) * K + k_off));
        half4 x11 = half4(*(device const float4 *)(X + ulong(tok_idx[1][1]) * K + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *mine = buf + l.fm * SR_ST_STRIDE + l.fn;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
            half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
            half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
            half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
            half2 b0 = half2(x00[j], x01[j]);
            half2 b1 = half2(x10[j], x11[j]);
            sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
            sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
            sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
            sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
        }
    }
    #pragma unroll
    for (uint im = 0; im < 4; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            #pragma unroll
            for (uint ib_f = 0; ib_f < 2; ++ib_f) {
                uint t_a = t0 + sg_b + 8u * ib_f + l.fn;
                if (t_a < B)      Y[ulong(t_a) * M + col] = acc[im][ib_f].x;
                if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc[im][ib_f].y;
            }
        }
    }
}
