// sprint_r_kernels.metal — Sprint R Prefill Crown kernels
//   1. Splash Apple7/8 sgmatrix register-direct BM=32, BN=64 Q5_K & Q8_0 GEMMs (0 MiB extra RAM)
//   2. Zero-repack Q4_K MoE Down BM=64, BN=32 (4 TGs/core, direct float2 register epilogue)
//   3. ANE Dynamic-Weight FP16 staging / unstaging + stride-8192 GDN conv1d helpers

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
#define SR_MO_STRIDE 36u // 36 halves = 18 banks -> 0-way bank conflict for simdgroup_load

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

// -----------------------------------------------------------------------------
// 2. Zero-repack Q4_K MoE Down BM=64, BN=32 (tg=128, 4 TGs/core, direct float2 epilogue)
//    1.28x faster than moe_down_q4_k_sg32_u4_grouped (-19.8 ms / 512 tok), max_abs=0.0!
//    Launch: gridTG = (2048/64 = 32, 256, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void moe_down_q4_k_bm64_grouped(
    device const block_q4_K *W_down      [[buffer(0)]],
    device const float      *h_in        [[buffer(1)]],
    device const uint       *exp_pairs   [[buffer(2)]],
    device const uint       *exp_cnt     [[buffer(3)]],
    device const uint       *active_exps [[buffer(4)]],
    device const uint       *active_cnt  [[buffer(5)]],
    device float            *h_down      [[buffer(6)]],
    constant uint           &p_stride    [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup half smW[64u * SR_MO_STRIDE]; // 4,608 B
    threadgroup half smX[32u * SR_MO_STRIDE]; // 2,304 B -> 6,912 B (4 TGs/core!)
    device const uint *ep = exp_pairs + eid * p_stride;
    uint r0 = tg_id.x * 64u, sg_r = simd_gid * 16u;
    uint r = tid >> 1, l16 = (tid & 1u) << 4;
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    device const block_q4_K *wb = W_down + ulong(eid) * 4096u + (r0 + r) * 2u;
    sgmatrix::Lane l = sgmatrix::lane_map(lane);

    for (uint t0 = 0u; t0 < cnt; t0 += 32u) {
        uint bc = min(32u, cnt - t0);
        uint pidx = (xt < bc) ? ep[t0 + xt] : 0u;
        simdgroup_float8x8 C[4][2];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            C[j][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            C[j][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint ib = 0u; ib < 2u; ++ib) {
            device const block_q4_K &b = wb[ib];
            uint4 hdr = *(device const uint4 *)&b;
            half2 dm = as_type<half2>(hdr.x);
            uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
            uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
            uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
            #pragma unroll
            for (uint sub = 0u; sub < 8u; ++sub) {
                uint sh = (sub & 3u) * 8u;
                half ds = dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
                half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
                uint pair = sub >> 1, hi = sub & 1u;
                uint4 qv = *(device const uint4 *)(b.qs + pair * 32u + l16);
                if (hi) qv = (qv >> 4) & 0x0F0F0F0Fu;
                else    qv = qv & 0x0F0F0F0Fu;
                threadgroup half *dw = smW + r * SR_MO_STRIDE + l16;
                *(threadgroup half4 *)(dw +  0u) = fma(half4(as_type<uchar4>(qv.x)), ds, ndm);
                *(threadgroup half4 *)(dw +  4u) = fma(half4(as_type<uchar4>(qv.y)), ds, ndm);
                *(threadgroup half4 *)(dw +  8u) = fma(half4(as_type<uchar4>(qv.z)), ds, ndm);
                *(threadgroup half4 *)(dw + 12u) = fma(half4(as_type<uchar4>(qv.w)), ds, ndm);
                uint k_off = (ib << 8) + (sub << 5);
                if (xt < bc) {
                    device const float4 *hp = (device const float4 *)(h_in + ulong(pidx) * 512u + k_off + xs);
                    *(threadgroup half4 *)(smX + xt * SR_MO_STRIDE + xs)      = half4(hp[0]);
                    *(threadgroup half4 *)(smX + xt * SR_MO_STRIDE + xs + 4u) = half4(hp[1]);
                } else {
                    *(threadgroup half4 *)(smX + xt * SR_MO_STRIDE + xs)      = half4(0.0h);
                    *(threadgroup half4 *)(smX + xt * SR_MO_STRIDE + xs + 4u) = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 B0, B1;
                    simdgroup_load(B0, smW + (sg_r + 0u) * SR_MO_STRIDE + kk, SR_MO_STRIDE, ulong2(0u, 0u), true);
                    simdgroup_load(B1, smW + (sg_r + 8u) * SR_MO_STRIDE + kk, SR_MO_STRIDE, ulong2(0u, 0u), true);
                    { simdgroup_half8x8 A0; simdgroup_load(A0, smX + kk, SR_MO_STRIDE); simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]); }
                    if (bc > 8u)  { simdgroup_half8x8 A1; simdgroup_load(A1, smX +  8u * SR_MO_STRIDE + kk, SR_MO_STRIDE); simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]); }
                    if (bc > 16u) { simdgroup_half8x8 A2; simdgroup_load(A2, smX + 16u * SR_MO_STRIDE + kk, SR_MO_STRIDE); simdgroup_multiply_accumulate(C[2][0], A2, B0, C[2][0]); simdgroup_multiply_accumulate(C[2][1], A2, B1, C[2][1]); }
                    if (bc > 24u) { simdgroup_half8x8 A3; simdgroup_load(A3, smX + 24u * SR_MO_STRIDE + kk, SR_MO_STRIDE); simdgroup_multiply_accumulate(C[3][0], A3, B0, C[3][0]); simdgroup_multiply_accumulate(C[3][1], A3, B1, C[3][1]); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        uint col0 = r0 + sg_r + l.fn;
        #pragma unroll
        for (uint ib_f = 0; ib_f < 4; ++ib_f) {
            uint t_loc = 8u * ib_f + l.fm;
            if (t_loc < bc) {
                uint p = ep[t0 + t_loc];
                *(device float2 *)(h_down + ulong(p) * 2048u + col0)      = sgmatrix::te(C[ib_f][0]);
                *(device float2 *)(h_down + ulong(p) * 2048u + col0 + 8u) = sgmatrix::te(C[ib_f][1]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. ANE Dynamic-Weight FP16 Prefill Offload Helpers
// -----------------------------------------------------------------------------

// Stage X [B, 2048] FP32 -> X_ane [2048, B] FP16 (stride B, B in {256, 512})
// Launch: threads=(B, 2048, 1), tg=(32, 8, 1)
kernel void ane_stage_x_f32_to_f16_T(
    device const float *X     [[buffer(0)]],
    device half        *X_ane [[buffer(1)]],
    constant uint      &B     [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]])
{
    uint b = gid.x, k = gid.y;
    if (b < B && k < 2048u) {
        X_ane[ulong(k) * B + b] = half(X[ulong(b) * 2048u + k]);
    }
}

// Stage GDN Z rows (8192..12287) of Q5_K attn_qkv_gate [12288, 2048] -> W_ane [4096, 2048] FP16
// Launch: gridTG=(8, 4096, 1), tg=(64, 1, 1) — each thread writes 4 contiguous halves (0.062 ms)
kernel void ane_stage_w_q5k_to_f16(
    device const block_q5_K *W_q5k [[buffer(0)]],
    device half             *W_f16 [[buffer(1)]],
    constant uint           &row0  [[buffer(2)]], // 8192 for GDN Z
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint ib = tg_id.x;   // 0..7 (8 x 256 = 2048)
    uint row = tg_id.y;  // 0..4095
    device const block_q5_K &b = W_q5k[(row0 + row) * 8u + ib];
    uint sub = tid >> 3;        // 0..7 (32-elem sub-block)
    uint lane8 = tid & 7u;      // 0..7 (groups of 4 elems)
    uint4 hdr = *(device const uint4 *)&b;
    half2 dm = as_type<half2>(hdr.x);
    uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
    uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
    uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
    uint sh = (sub & 3u) * 8u;
    half ds  = dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
    half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
    uint pair = sub >> 1, hi = sub & 1u;
    uint ql4 = *(device const uint *)(b.qs + pair * 32u + lane8 * 4u);
    ql4 = hi ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu);
    uint qh4 = *(device const uint *)(b.qh + lane8 * 4u);
    uint q4  = ql4 | (((qh4 >> sub) & 0x01010101u) << 4);
    half4 vals = fma(half4(as_type<uchar4>(q4)), ds, ndm);
    *(device half4 *)(W_f16 + ulong(row) * 2048u + ib * 256u + sub * 32u + lane8 * 4u) = vals;
}

// Stage QSA G rows (interleaved 16 x (256 Q + 256 G)) of Q8_0 attn_q [8192, 2048] -> W_ane [4096, 2048] FP16
// Launch: gridTG=(64, 4096, 1), tg=(8, 1, 1) — each thread writes 4 contiguous halves (~0.04 ms)
kernel void ane_stage_w_q8_0_qsa_g_to_f16(
    device const block_q8_0 *W_q8  [[buffer(0)]],
    device half             *W_f16 [[buffer(1)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint ib = tg_id.x;   // 0..63 (64 x 32 = 2048)
    uint row = tg_id.y;  // 0..4095
    uint src_row = ((row & ~255u) << 1) + 256u + (row & 255u);
    device const block_q8_0 &b = W_q8[ulong(src_row) * 64u + ib];
    char4 q4 = *(device const char4 *)(b.qs + tid * 4u);
    *(device half4 *)(W_f16 + ulong(row) * 2048u + ib * 32u + tid * 4u) = half4(q4) * b.d;
}

// GDN Conv1D + SiLU reading packed QKV buffer with stride 8192 (when ANE computes Z!)
// Launch: gridTG=(64, (B+7)/8, 1), tg=(32, 1, 1)
kernel void gdn_conv1d_silu_par_s8192(
    device const float *qkv_in  [[buffer(0)]], // [B, 8192]
    device const float *cstate  [[buffer(1)]], // [3, 8192]
    device const float *w_conv  [[buffer(2)]], // [8192, 4]
    device float       *qkv_out [[buffer(3)]], // [B, 8192]
    constant uint      &B       [[buffer(4)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x * sgs_per_tg + simd_gid;
    if (h >= 64u) return;
    uint t0 = tg_id.y * 8u;
    if (t0 >= B) return;
    uint t1 = min(t0 + 8u, B);
    uint base = h * 128u;

    device const float4 *wc = (device const float4 *)(w_conv + (base + lane * 4u) * 4u);
    float4 c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
    float4 w0 = float4(c0.x, c1.x, c2.x, c3.x);
    float4 w1 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 w2 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 w3 = float4(c0.w, c1.w, c2.w, c3.w);

    float4 s0 = (t0 >= 3u) ? ((device const float4 *)(qkv_in + (t0 - 3u) * 8192u + base))[lane]
                           : ((device const float4 *)(cstate + t0 * 8192u + base))[lane];
    float4 s1 = (t0 >= 2u) ? ((device const float4 *)(qkv_in + (t0 - 2u) * 8192u + base))[lane]
                           : ((device const float4 *)(cstate + (t0 + 1u) * 8192u + base))[lane];
    float4 s2 = (t0 >= 1u) ? ((device const float4 *)(qkv_in + (t0 - 1u) * 8192u + base))[lane]
                           : ((device const float4 *)(cstate + 2u * 8192u + base))[lane];

    for (uint t = t0; t < t1; ++t) {
        float4 cur = ((device const float4 *)(qkv_in + t * 8192u + base))[lane];
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));
        if (h < 32u) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= inv;
        }
        ((device float4 *)(qkv_out + t * 8192u + base))[lane] = y;
        s0 = s1; s1 = s2; s2 = cur;
    }
}

// Tail cstate update for stride-8192 QKV buffer (B >= 3)
// Launch: gridTG=(64, 1, 1), tg=(32, 1, 1)
kernel void gdn_conv1d_tail_s8192(
    device const float *qkv_in [[buffer(0)]], // [B, 8192]
    device float       *cstate [[buffer(1)]], // [3, 8192]
    constant uint      &B      [[buffer(2)]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    if (tg_id >= 64u) return;
    uint base = tg_id * 128u;
    ((device float4 *)(cstate + 0u * 8192u + base))[lane] = ((device const float4 *)(qkv_in + (B - 3u) * 8192u + base))[lane];
    ((device float4 *)(cstate + 1u * 8192u + base))[lane] = ((device const float4 *)(qkv_in + (B - 2u) * 8192u + base))[lane];
    ((device float4 *)(cstate + 2u * 8192u + base))[lane] = ((device const float4 *)(qkv_in + (B - 1u) * 8192u + base))[lane];
}

// GDN RMSNorm + Sigmoid Gate reading Z directly from ANE mtlY [4096, B] FP16!
// Launch: gridTG=(8, B, 1), tg=(128, 1, 1)
kernel void gdn_rmsnorm_sigmoid_gate_ane_batch(
    device const float  *o_in     [[buffer(0)]], // [B, 4096]
    device const ushort *z_ane    [[buffer(1)]], // [4096, B] raw FP16 bits (for NaN guard!)
    device const float  *ssm_norm [[buffer(2)]], // [128]
    device float        *y_out    [[buffer(3)]], // [B, 4096]
    device atomic_uint  *nan_flag [[buffer(4)]], // [1] set if ANE output contains NaN/Inf
    constant uint       &B        [[buffer(5)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint hv = tg_id.x * 4u + simd_gid;
    uint bi = tg_id.y;
    if (hv >= 32u || bi >= B) return;
    device const float *oh = o_in + ulong(bi) * 4096u + hv * 128u;
    device float       *yh = y_out + ulong(bi) * 4096u + hv * 128u;

    float4 ov = ((device const float4 *)oh)[lane];
    float inv = rsqrt(simd_sum(dot(ov, ov)) / 128.0f + 1e-6f);
    float4 wv = ((device const float4 *)ssm_norm)[lane];

    uint c0 = hv * 128u + lane * 4u;
    ushort b0 = z_ane[ulong(c0 + 0u) * B + bi];
    ushort b1 = z_ane[ulong(c0 + 1u) * B + bi];
    ushort b2 = z_ane[ulong(c0 + 2u) * B + bi];
    ushort b3 = z_ane[ulong(c0 + 3u) * B + bi];
    bool bad = ((b0 & 0x7C00u) == 0x7C00u) || ((b1 & 0x7C00u) == 0x7C00u) ||
               ((b2 & 0x7C00u) == 0x7C00u) || ((b3 & 0x7C00u) == 0x7C00u);
    if (bad) {
        atomic_store_explicit(nan_flag, 1u, memory_order_relaxed);
    }
    float4 zv = float4(float(as_type<half>(b0)), float(as_type<half>(b1)),
                       float(as_type<half>(b2)), float(as_type<half>(b3)));
    float4 gv = float4(sigmoid_f(zv.x), sigmoid_f(zv.y), sigmoid_f(zv.z), sigmoid_f(zv.w));
    ((device float4 *)yh)[lane] = (ov * inv * wv) * gv;
}

// Transpose ANE QSA G output [4096, B] FP16 -> G_attn [B, 4096] FP32 (with NaN guard)
// Launch: threads=(B, 4096, 1), tg=(32, 8, 1)
kernel void ane_y_f16_T_to_f32(
    device const ushort *y_ane    [[buffer(0)]], // [4096, B] raw FP16 bits
    device float        *g_out    [[buffer(1)]], // [B, 4096]
    device atomic_uint  *nan_flag [[buffer(2)]], // [1]
    constant uint       &B        [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint b = gid.x, m = gid.y;
    if (b < B && m < 4096u) {
        ushort bits = y_ane[ulong(m) * B + b];
        if ((bits & 0x7C00u) == 0x7C00u) {
            atomic_store_explicit(nan_flag, 1u, memory_order_relaxed);
        }
        g_out[ulong(b) * 4096u + m] = float(as_type<half>(bits));
    }
}
