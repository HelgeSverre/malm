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

// -----------------------------------------------------------------------------
// 4. Sprint R2a: Splash Apple7/8 sgmatrix FP16 BM=32, BN=8 Small-Batch GEMMs
//    Speeds up BOTH DFlash2 drafting (25x Q4_K + 20x Q8_0 at B=8) AND trunk B=3..8 verify!
//    Zero smX, 1 barrier/step, 5,120 B TG SRAM -> 6 TGs/core!
//    Launch: gridTG = ((M+31)/32, (B+7)/8, 1), tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q4_k_sg8_splash(
    device const block_q4_K *W    [[buffer(0)]],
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
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_r = simd_gid * 8u;
    float2 acc = float2(0.0f);

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok0 = min(t0 + l.fn + 0u, B - 1u);
    uint tok1 = min(t0 + l.fn + 1u, B - 1u);

    uint step = 0u;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q4_K &b = W[r_clamped * nb + ib];
        uint4 hdr = valid_r ? *(device const uint4 *)&b : uint4(0u);
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
            if (valid_r) {
                uint sh = (sub & 3u) * 8u;
                half ds  = dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
                half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
                uint pair = sub >> 1, hi = sub & 1u;
                uint ql_lo = *(device const uint *)(b.qs + pair * 32u + 4u * c);
                uint ql_hi = *(device const uint *)(b.qs + pair * 32u + 16u + 4u * c);
                if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
                else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
                half4 lo = fma(half4(as_type<uchar4>(ql_lo)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi)), ds, ndm);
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
            half4 x0 = half4(*(device const float4 *)(X + ulong(tok0) * K + k_off));
            half4 x1 = half4(*(device const float4 *)(X + ulong(tok1) * K + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *mine = buf + (sg_r + l.fm) * SR_ST_STRIDE + l.fn;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                half2 a = *(threadgroup const half2 *)(mine + 8u * j);
                half2 b0 = half2(x0[j], x1[j]);
                sgmatrix::mma_acc(acc, a, b0);
            }
            step++;
        }
    }
    uint col = r0 + sg_r + l.fm;
    if (col < M) {
        uint t_a = t0 + l.fn;
        if (t_a < B)      Y[ulong(t_a) * M + col] = acc.x;
        if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc.y;
    }
}

kernel void gemm_q5_k_sg8_splash(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_r = simd_gid * 8u;
    float2 acc = float2(0.0f);

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok0 = min(t0 + l.fn + 0u, B - 1u);
    uint tok1 = min(t0 + l.fn + 1u, B - 1u);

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
                half ds  = dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
                half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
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
            half4 x0 = half4(*(device const float4 *)(X + ulong(tok0) * K + k_off));
            half4 x1 = half4(*(device const float4 *)(X + ulong(tok1) * K + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *mine = buf + (sg_r + l.fm) * SR_ST_STRIDE + l.fn;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                half2 a = *(threadgroup const half2 *)(mine + 8u * j);
                half2 b0 = half2(x0[j], x1[j]);
                sgmatrix::mma_acc(acc, a, b0);
            }
            step++;
        }
    }
    uint col = r0 + sg_r + l.fm;
    if (col < M) {
        uint t_a = t0 + l.fn;
        if (t_a < B)      Y[ulong(t_a) * M + col] = acc.x;
        if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc.y;
    }
}

kernel void gemm_q8_0_sg8_splash(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_r = simd_gid * 8u;
    float2 acc = float2(0.0f);

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const block_q8_0 *wrow = W + ulong(r_clamped) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok0 = min(t0 + l.fn + 0u, B - 1u);
    uint tok1 = min(t0 + l.fn + 1u, B - 1u);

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
        half4 x0 = half4(*(device const float4 *)(X + ulong(tok0) * K + k_off));
        half4 x1 = half4(*(device const float4 *)(X + ulong(tok1) * K + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *mine = buf + (sg_r + l.fm) * SR_ST_STRIDE + l.fn;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            half2 a = *(threadgroup const half2 *)(mine + 8u * j);
            half2 b0 = half2(x0[j], x1[j]);
            sgmatrix::mma_acc(acc, a, b0);
        }
    }
    uint col = r0 + sg_r + l.fm;
    if (col < M) {
        uint t_a = t0 + l.fn;
        if (t_a < B)      Y[ulong(t_a) * M + col] = acc.x;
        if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc.y;
    }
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

// =============================================================================
// 5. Sprint R2b: Zero-Extra-RAM Branching Tree Speculative Verification (B <= 8)
// =============================================================================

struct MalmTreeMeta {
    uint B;
    uint pos0;
    uint pend_B;
    uint pad0;
    int  parent[8];       // parent[0] = -1, parent[i] < i
    uint depth[8];        // depth[0] = 0
    uint anc_mask[8];     // bitmask of ancestors including self
    uint gdn_restore[8];  // 0..2 TG snapshot slot or 0xFF
    uint gdn_save[8];     // 0..2 TG snapshot slot or 0xFF
};

struct MalmTreePath {
    uint n_emitted;       // 1..8
    uint pos0;
    uint max_ctx;
    uint pad0;
    uint win_nodes[8];    // strictly increasing DFS indices: win_nodes[k] >= k!
};

inline float ple_tree_anc(
    int node, uint steps,
    constant int *parent,
    device const float *G_hat,
    device const float *hist,
    uint j
) {
    int cur = node;
    for (uint s = 0u; s < steps; ++s) {
        if (cur < 0) {
            uint rem = steps - s; // 1..9 back into hist[0..8] (hist[8] = t-1, hist[0] = t-9)
            return hist[(9u - rem) * 8192u + j];
        }
        cur = parent[cur];
    }
    if (cur < 0) return hist[8u * 8192u + j]; // unreachable for steps>=1 since loop handles cur<0
    return G_hat[uint(cur) * 8192u + j];
}

// 5A. PLE Dilated Conv (dilation=3) over tree (read-only on hist!)
// Launch: threads=(8192, 1, 1), tg=(256, 1, 1)
kernel void ple_dilated_conv_inject_tree(
    device float          *R      [[buffer(0)]],
    device const float    *G      [[buffer(1)]],
    device const float    *G_hat  [[buffer(2)]],
    device const float    *hist   [[buffer(3)]], // [9, 8192] READ-ONLY
    device const half     *w_conv [[buffer(4)]],
    constant MalmTreeMeta &tm     [[buffer(5)]],
    uint j                        [[thread_position_in_grid]])
{
    if (j >= 8192u) return;
    device const half *wc = w_conv + j * 4u;
    float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);

    for (uint t = 0u; t < tm.B; ++t) {
        // Walk parent pointers: 3, 6, 9 steps back (hist[8] is parent of root!)
        int c = int(t);
        float v3 = 0.0f, v6 = 0.0f, v9 = 0.0f;
        uint back = 0u;
        for (uint s = 1u; s <= 9u; ++s) {
            if (c >= 0) c = tm.parent[c];
            else back++;
            float val = (c >= 0) ? G_hat[uint(c) * 8192u + j] : hist[(8u - back) * 8192u + j];
            if (s == 3u) v3 = val;
            else if (s == 6u) v6 = val;
            else if (s == 9u) v9 = val;
        }
        float cur = G_hat[t * 8192u + j];
        float conv_v = w0 * v9 + w1 * v6 + w2 * v3 + w3 * cur;
        R[t * 8192u + j] += G[t * 8192u + j] + silu_f(conv_v);
    }
}

// 5B. Advance PLE hist[9, 8192] along winning path win_nodes[0..n_emitted-1]
// Launch: threads=(8192, 1, 1), tg=(256, 1, 1)
kernel void ple_hist_advance_path(
    device const float    *G_hat [[buffer(0)]],
    device float          *hist  [[buffer(1)]],
    constant MalmTreePath &tp    [[buffer(2)]],
    uint j                       [[thread_position_in_grid]])
{
    if (j >= 8192u) return;
    float h[9];
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) h[k] = hist[k * 8192u + j];
    for (uint i = 0u; i < tp.n_emitted; ++i) {
        uint node = tp.win_nodes[i];
        float cur = G_hat[node * 8192u + j];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) h[k] = h[k + 1u];
        h[8] = cur;
    }
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) hist[k * 8192u + j] = h[k];
}

// 5C. GDN Conv1D + SiLU + L2-Norm(Q, K) over tree (read-only on cstate!)
// Launch: gridTG=(64, 1, 1), tg=(32, 1, 1)
kernel void gdn_conv1d_silu_tree(
    device const float    *qkvz    [[buffer(0)]], // [B, 12288]
    device const float    *cstate  [[buffer(1)]], // [3, 8192] READ-ONLY
    device const float    *w_conv  [[buffer(2)]], // [8192, 4]
    device float          *qkv_out [[buffer(3)]], // [B, 8192]
    constant MalmTreeMeta &tm      [[buffer(4)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tg_id;
    if (h >= 64u) return;
    uint base = h * 128u;
    float4 cs0 = ((device const float4 *)(cstate + 0u * 8192u + base))[lane]; // t-3
    float4 cs1 = ((device const float4 *)(cstate + 1u * 8192u + base))[lane]; // t-2
    float4 cs2 = ((device const float4 *)(cstate + 2u * 8192u + base))[lane]; // t-1

    device const float4 *wc = (device const float4 *)(w_conv + (base + lane * 4u) * 4u);
    float4 c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
    float4 w0 = float4(c0.x, c1.x, c2.x, c3.x);
    float4 w1 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 w2 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 w3 = float4(c0.w, c1.w, c2.w, c3.w);

    for (uint t = 0u; t < tm.B; ++t) {
        int p1 = tm.parent[t];
        int p2 = (p1 >= 0) ? tm.parent[p1] : -2;
        int p3 = (p2 >= 0) ? tm.parent[p2] : ((p1 >= 0) ? -2 : -3);

        float4 s2 = (p1 >= 0) ? ((device const float4 *)(qkvz + uint(p1) * 12288u + base))[lane] : cs2;
        float4 s1 = (p2 >= 0) ? ((device const float4 *)(qkvz + uint(p2) * 12288u + base))[lane]
                              : ((p1 >= 0) ? cs2 : cs1);
        float4 s0;
        if (p3 >= 0)      s0 = ((device const float4 *)(qkvz + uint(p3) * 12288u + base))[lane];
        else if (p2 >= 0) s0 = cs2;
        else if (p1 >= 0) s0 = cs1;
        else              s0 = cs0;

        float4 cur = ((device const float4 *)(qkvz + t * 12288u + base))[lane];
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));
        if (h < 32u) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= inv;
        }
        ((device float4 *)(qkv_out + t * 8192u + base))[lane] = y;
    }
}

// 5D. Advance GDN cstate[3, 8192] along winning path win_nodes[0..n_emitted-1]
// Launch: gridTG=(64, 30, 1), tg=(32, 1, 1) — updates ALL 30 GDN layers in 1 dispatch!
kernel void gdn_conv1d_advance_path_all30(
    device const float    *spec_qkvz [[buffer(0)]], // [30, 8, 12288]
    device float          *cstate    [[buffer(1)]], // [30, 3, 8192]
    constant MalmTreePath &tp        [[buffer(2)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x, gdn_idx = tg_id.y;
    if (h >= 64u || gdn_idx >= 30u) return;
    uint base = h * 128u;
    device const float *qkvz = spec_qkvz + ulong(gdn_idx) * 8ULL * 12288ULL;
    device float       *cs   = cstate    + ulong(gdn_idx) * 3ULL * 8192ULL;

    float4 s0 = ((device const float4 *)(cs + 0u * 8192u + base))[lane];
    float4 s1 = ((device const float4 *)(cs + 1u * 8192u + base))[lane];
    float4 s2 = ((device const float4 *)(cs + 2u * 8192u + base))[lane];
    for (uint i = 0u; i < tp.n_emitted; ++i) {
        uint node = tp.win_nodes[i];
        float4 cur = ((device const float4 *)(qkvz + node * 12288u + base))[lane];
        s0 = s1; s1 = s2; s2 = cur;
    }
    ((device float4 *)(cs + 0u * 8192u + base))[lane] = s0;
    ((device float4 *)(cs + 1u * 8192u + base))[lane] = s1;
    ((device float4 *)(cs + 2u * 8192u + base))[lane] = s2;
}

// 5E. GDN BF16 Tree Recurrence with ZERO-DRAM 24 KiB TG-SRAM Branch Snapshots!
//     Each TG owns 32 dv rows x 128 dk = 4,096 elements -> 1 BF16 snapshot = 8 KiB -> 3 slots = 24 KiB!
//     Launch: gridTG=(4, 32, 1), tg=(128, 1, 1)
kernel void gdn_recurrence_tree_bf16(
    device const float    *qkv        [[buffer(0)]],
    device const float    *beta_alpha [[buffer(1)]],
    device const float    *ssm_a      [[buffer(2)]],
    device const float    *dt_bias    [[buffer(3)]],
    device ushort         *S          [[buffer(4)]], // [32, 128, 128] BF16
    device float          *o_out      [[buffer(5)]],
    constant MalmTreeMeta &tm         [[buffer(6)]],
    device const float    *pend_qkv   [[buffer(7)]],
    device const float    *pend_ba    [[buffer(8)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_gid                     [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float2 tg_bd[8];
    threadgroup ushort snap[3][4096]; // 24 KiB TG SRAM (3 branch-point snapshots, ZERO DRAM!)

    uint hv = tg_id.y;
    uint hk = hv & 15u;
    uint dv0 = tg_id.x * 32u + simd_gid * 8u;
    uint tid = simd_gid * 32u + lane;
    float a_val = ssm_a[hv];
    float dt_b  = dt_bias[hv];
    const float inv_sqrt_d = 0.08838834764831845f;

    float4 sv[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        sv[r] = bf16x4_to_f32(((device const ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane]);
    }

    // 1. Fold any lazy pending accepted tape from previous step directly into BF16 S!
    if (tm.pend_B > 0u) {
        if (tid < tm.pend_B) {
            device const float *bat = pend_ba + tid * 64u;
            tg_bd[tid] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ti = 0u; ti < tm.pend_B; ++ti) {
            device const float *qkvt = pend_qkv + ti * 8192u;
            float2 bd = tg_bd[ti];
            float4 kv = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
            float4 v4a = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
            float4 v4b = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
            float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
            float pm[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { sv[r] *= bd.y; pm[r] = dot(sv[r], kv); }
            float m[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(bd.x * (vv[r] - m[r]), kv, sv[r]); }
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            ((device ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Precompute beta & decay for all B <= 8 tree nodes
    if (tid < tm.B) {
        device const float *bat = beta_alpha + tid * 64u;
        tg_bd[tid] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. DFS pre-order tree walk with thread-local BF16 TG-SRAM branch restore/save (NO barrier needed per node!)
    uint tg_row0 = simd_gid * 8u;
    for (uint t = 0u; t < tm.B; ++t) {
        uint rslot = tm.gdn_restore[t];
        if (rslot < 3u) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                sv[r] = bf16x4_to_f32(((threadgroup const ushort4 *)(snap[rslot] + (tg_row0 + r) * 128u))[lane]);
            }
        }
        device const float *qkvt = qkv + t * 8192u;
        float2 bd = tg_bd[t];
        float4 kv = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
        float4 v4a = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
        float4 v4b = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
        float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
        float pm[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { sv[r] *= bd.y; pm[r] = dot(sv[r], kv); }
        float m[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(bd.x * (vv[r] - m[r]), kv, sv[r]); }

        float4 qv = ((device const float4 *)(qkvt + hk * 128u))[lane];
        float po[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { po[r] = dot(sv[r], qv); }
        float o[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { o[r] = simd_sum(po[r]) * inv_sqrt_d; }
        if (lane == 0u) {
            device float4 *op = (device float4 *)(o_out + t * 4096u + hv * 128u + dv0);
            op[0] = float4(o[0], o[1], o[2], o[3]);
            op[1] = float4(o[4], o[5], o[6], o[7]);
        }

        uint sslot = tm.gdn_save[t];
        if (sslot < 3u) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                ((threadgroup ushort4 *)(snap[sslot] + (tg_row0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
            }
        }
    }
}

// 5F. QSA QK-Norm + Tree RoPE (rope_pos = pos0 + depth[bi]) + KV-Store (at slot pos0 + bi)
// Launch: gridTG=(5, B, 1), tg=(128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_tree(
    device const float    *Q_full  [[buffer(0)]],
    device const float    *K_raw   [[buffer(1)]],
    device const float    *V_raw   [[buffer(2)]],
    device const float    *w_qnorm [[buffer(3)]],
    device const float    *w_knorm [[buffer(4)]],
    device float          *Q_out   [[buffer(5)]],
    device float          *G_out   [[buffer(6)]],
    device half           *K_cache [[buffer(7)]],
    device half           *V_cache [[buffer(8)]],
    constant MalmTreeMeta &tm      [[buffer(9)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u || bi >= tm.B) return;
    uint rope_pos = tm.pos0 + tm.depth[bi];
    uint kv_pos   = tm.pos0 + bi;

    if (idx < 16u) {
        device const float *qh = Q_full + bi * 8192u + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = Q_out + bi * 4096u + idx * 256u;
        device float *go = G_out + bi * 4096u + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) { float v = qh[i]; ss += v * v; go[i] = gh[i]; }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) qo[i] = qh[i] * inv * w_qnorm[i];
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + bi * 512u + kh_i * 256u;
        device const float *vh = V_raw + bi * 512u + kh_i * 256u;
        device half *kc = K_cache + (kv_pos * 2u + kh_i) * 256u;
        device half *vc = V_cache + (kv_pos * 2u + kh_i) * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) { float v = kh[i]; ss += v * v; vc[i] = half(vh[i]); }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane] * inv * w_knorm[lane];
        float x1 = kh[lane + 32u] * inv * w_knorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
        kc[lane]       = half(x0 * c - x1 * s);
        kc[lane + 32u] = half(x0 * s + x1 * c);
        for (uint i = 64u + lane; i < 256u; i += 32u) kc[i] = half(kh[i] * inv * w_knorm[i]);
    }
}

// 5G. QSA Tree Causal Attention (FP16 KV, attends prefix [0..pos0-1] + tree ancestors via anc_mask!)
// Launch: gridTG=(16, B, 1), tg=(128, 1, 1)
kernel void qsa_attn_tree_causal(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const half     *K_cache [[buffer(2)]],
    device const half     *V_cache [[buffer(3)]],
    device float          *out     [[buffer(4)]],
    constant MalmTreeMeta &tm      [[buffer(5)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h  = tg_id.x;
    uint bi = tg_id.y;
    uint hk = h >> 3;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    const float scale = 0.0625f;

    // 1. All prefix positions [0 .. pos0 - 1]
    for (uint t = simd_gid; t < tm.pos0; t += 4u) {
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float score = simd_sum(dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]))) * scale;
        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(vt[0]);
        o1 = o1 * exp_old + exp_cur * float4(vt[1]);
        m_max = new_max;
    }

    // 2. Tree ancestor nodes j in [0 .. B - 1] where (anc_mask[bi] >> j) & 1u
    uint mask = tm.anc_mask[bi];
    for (uint j = simd_gid; j < tm.B; j += 4u) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint t = tm.pos0 + j;
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float score = simd_sum(dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]))) * scale;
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
        float inv_l = 1.0f / (sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3);
        float4 f0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 f1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        g0 = float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        g1 = float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = f0 * g0;
        op[1] = f1 * g1;
    }
}

// 5H. QSA Tree Sparse Attention (FP16 KV, attends selected prefix < pos0 + tree ancestors via anc_mask!)
// Launch: gridTG=(16, B, 1), tg=(128, 1, 1)
kernel void qsa_attn_tree_sparse(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const half     *K_cache [[buffer(2)]],
    device const half     *V_cache [[buffer(3)]],
    device const uint     *sel_pos [[buffer(4)]], // [B, 2056]
    device const uint     *sel_len [[buffer(5)]], // [B]
    device float          *out     [[buffer(6)]],
    constant MalmTreeMeta &tm      [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h  = tg_id.x;
    uint bi = tg_id.y;
    uint hk = h >> 3;
    uint n_sel = sel_len[bi];
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint idx = simd_gid; idx < n_sel; idx += 4u) {
        uint t = sp[idx];
        if (t >= tm.pos0) continue; // tree slots handled explicitly below via anc_mask!
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float score = simd_sum(dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]))) * scale;
        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(vt[0]);
        o1 = o1 * exp_old + exp_cur * float4(vt[1]);
        m_max = new_max;
    }

    uint mask = tm.anc_mask[bi];
    for (uint j = simd_gid; j < tm.B; j += 4u) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint t = tm.pos0 + j;
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float score = simd_sum(dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]))) * scale;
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
        float inv_l = 1.0f / (sh_l[0] * w0 + sh_l[1] * w1 + sh_l[2] * w2 + sh_l[3] * w3);
        float4 f0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 f1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        g0 = float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        g1 = float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = f0 * g0;
        op[1] = f1 * g1;
    }
}

// 5I. In-place Winning-Path Compaction (DFS pre-order guarantees win_nodes[k] >= k -> 100% alias-safe!)
//     Compacts QSA K/V (10L), idx_k_raw (10L), DFlash2 tap, and deferred GDN tape (30L) in 1 tiny dispatch!
//     Launch: gridTG=(64, 1, 1), tg=(256, 1, 1)
//       tg_id in [0..9]:   QSA layer l -> compact K_cache, V_cache, idx_k_raw
//       tg_id in [10..39]: GDN layer l-10 -> compact pend_qkv_conv [8, 8192] & pend_ba [8, 64]
//       tg_id in [40..49]: DFlash2 tap [8, 10240] (10 chunks of 1024 floats!)
kernel void spec_compact_tree_state(
    device half           *K_cache    [[buffer(0)]], // [10, max_ctx, 2, 256]
    device half           *V_cache    [[buffer(1)]], // [10, max_ctx, 2, 256]
    device float          *idx_k_raw  [[buffer(2)]], // [10, 2048, 128]
    device float          *pend_conv  [[buffer(3)]], // [30, 8, 8192]
    device float          *pend_ba    [[buffer(4)]], // [30, 8, 64]
    device float          *df_tap     [[buffer(5)]], // [8, 10240]
    constant MalmTreePath &tp         [[buffer(6)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint n = tp.n_emitted;
    if (tg_id < 10u) {
        uint l = tg_id;
        ulong layer_kv = ulong(l) * ulong(tp.max_ctx) * 512ULL;
        device half *kl = K_cache + layer_kv;
        device half *vl = V_cache + layer_kv;
        device float *ik = idx_k_raw + ulong(l) * 2048ULL * 128ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            uint s_pos = tp.pos0 + src, d_pos = tp.pos0 + k;
            // 512 halves = 256 threads x 2 halves
            ((device half2 *)(kl + ulong(d_pos) * 512ULL))[tid] = ((device const half2 *)(kl + ulong(s_pos) * 512ULL))[tid];
            ((device half2 *)(vl + ulong(d_pos) * 512ULL))[tid] = ((device const half2 *)(vl + ulong(s_pos) * 512ULL))[tid];
            if (tid < 128u && tp.max_ctx > 2051u) {
                ik[(d_pos & 2047u) * 128u + tid] = ik[(s_pos & 2047u) * 128u + tid];
            }
        }
    } else if (tg_id < 40u) {
        uint g = tg_id - 10u;
        device float *cv = pend_conv + ulong(g) * 8ULL * 8192ULL;
        device float *ba = pend_ba   + ulong(g) * 8ULL * 64ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            for (uint j = tid; j < 2048u; j += 256u) {
                ((device float4 *)(cv + ulong(k) * 8192ULL))[j] = ((device const float4 *)(cv + ulong(src) * 8192ULL))[j];
            }
            if (tid < 64u) {
                ba[k * 64u + tid] = ba[src * 64u + tid];
            }
        }
    } else if (tg_id < 50u) {
        uint chunk = tg_id - 40u; // 0..9 -> 1024 floats each (256 float4s)
        uint off4 = chunk * 256u + tid;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            ((device float4 *)(df_tap + ulong(k) * 10240ULL))[off4] = ((device const float4 *)(df_tap + ulong(src) * 10240ULL))[off4];
        }
    }
}

// 5J. Sprint S: Q8_0 KV Tree QK-Norm + RoPE + KV-Store (enables --dflash branching tree with Q8_0 KV!)
// Launch: gridTG=(5, B, 1), tg=(128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_tree_q8(
    device const float    *Q_full  [[buffer(0)]],
    device const float    *K_raw   [[buffer(1)]],
    device const float    *V_raw   [[buffer(2)]],
    device const float    *w_qnorm [[buffer(3)]],
    device const float    *w_knorm [[buffer(4)]],
    device float          *Q_out   [[buffer(5)]],
    device float          *G_out   [[buffer(6)]],
    device char           *K_q     [[buffer(7)]],
    device char           *V_q     [[buffer(8)]],
    device half           *K_sc    [[buffer(9)]],
    device half           *V_sc    [[buffer(10)]],
    constant MalmTreeMeta &tm      [[buffer(11)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u || bi >= tm.B) return;
    uint rope_pos = tm.pos0 + tm.depth[bi];
    uint kv_pos   = tm.pos0 + bi;

    if (idx < 16u) {
        device const float *qh = Q_full + bi * 8192u + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = Q_out + bi * 4096u + idx * 256u;
        device float *go = G_out + bi * 4096u + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) { float v = qh[i]; ss += v * v; go[i] = gh[i]; }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) qo[i] = qh[i] * inv * w_qnorm[i];
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + bi * 512u + kh_i * 256u;
        device const float *vh = V_raw + bi * 512u + kh_i * 256u;
        device char *kq  = K_q  + (kv_pos * 2u + kh_i) * 256u;
        device half *ksc = K_sc + (kv_pos * 2u + kh_i) * 8u;
        device char *vq  = V_q  + (kv_pos * 2u + kh_i) * 256u;
        device half *vsc = V_sc + (kv_pos * 2u + kh_i) * 8u;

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
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
        qsa_quant_store_q8_blk32(x0 * c - x1 * s, kq, ksc, 0u, lane);
        qsa_quant_store_q8_blk32(x0 * s + x1 * c, kq, ksc, 1u, lane);
        for (uint blk = 2u; blk < 8u; ++blk) {
            uint i = blk * 32u + lane;
            qsa_quant_store_q8_blk32(kh[i] * inv * w_knorm[i], kq, ksc, blk, lane);
        }
    }
}

// 5K. Sprint S: Q8_0 KV Tree Causal Attention (dense <=2051 ctx)
// Launch: gridTG=(16, B, 1), tg=(128, 1, 1)
kernel void qsa_attn_tree_causal_q8(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const char     *K_q     [[buffer(2)]],
    device const char     *V_q     [[buffer(3)]],
    device const half     *K_sc    [[buffer(4)]],
    device const half     *V_sc    [[buffer(5)]],
    device float          *out     [[buffer(6)]],
    constant MalmTreeMeta &tm      [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h   = tg_id.x;
    uint bi  = tg_id.y;
    uint hk  = h >> 3;
    uint blk = lane >> 2;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint t = simd_gid; t < tm.pos0; t += 4u) {
        uint kv_q_off  = (t * 2u + hk) * 256u + lane * 8u;
        uint kv_sc_off = (t * 2u + hk) * 8u + blk;
        device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
        device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
        half ks = K_sc[kv_sc_off];
        half vs = V_sc[kv_sc_off];
        half4 k0 = half4(kt[0]) * ks, k1 = half4(kt[1]) * ks;
        half4 v0 = half4(vt[0]) * vs, v1 = half4(vt[1]) * vs;
        float score = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1))) * scale;
        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(v0);
        o1 = o1 * exp_old + exp_cur * float4(v1);
        m_max = new_max;
    }

    uint mask = tm.anc_mask[bi];
    for (uint j = simd_gid; j < tm.B; j += 4u) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint t = tm.pos0 + j;
        uint kv_q_off  = (t * 2u + hk) * 256u + lane * 8u;
        uint kv_sc_off = (t * 2u + hk) * 8u + blk;
        device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
        device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
        half ks = K_sc[kv_sc_off];
        half vs = V_sc[kv_sc_off];
        half4 k0 = half4(kt[0]) * ks, k1 = half4(kt[1]) * ks;
        half4 v0 = half4(vt[0]) * vs, v1 = half4(vt[1]) * vs;
        float score = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1))) * scale;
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
        float4 f0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 f1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        g0 = float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        g1 = float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = f0 * g0;
        op[1] = f1 * g1;
    }
}

// 5L. Sprint S: Q8_0 KV In-place Winning-Path Compaction
// Launch: gridTG=(50, 1, 1), tg=(256, 1, 1)
kernel void spec_compact_tree_state_q8(
    device char           *K_q        [[buffer(0)]], // [10, max_ctx, 2, 256]
    device char           *V_q        [[buffer(1)]], // [10, max_ctx, 2, 256]
    device half           *K_sc       [[buffer(2)]], // [10, max_ctx, 2, 8]
    device half           *V_sc       [[buffer(3)]], // [10, max_ctx, 2, 8]
    device float          *idx_k_raw  [[buffer(4)]], // [10, 2048, 128]
    device float          *pend_conv  [[buffer(5)]], // [30, 8, 8192]
    device float          *pend_ba    [[buffer(6)]], // [30, 8, 64]
    device float          *df_tap     [[buffer(7)]], // [8, 10240]
    constant MalmTreePath &tp         [[buffer(8)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint n = tp.n_emitted;
    if (tg_id < 10u) {
        uint l = tg_id;
        ulong layer_kv = ulong(l) * ulong(tp.max_ctx) * 512ULL;
        ulong layer_sc = ulong(l) * ulong(tp.max_ctx) * 16ULL;
        device char  *kl  = K_q  + layer_kv;
        device char  *vl  = V_q  + layer_kv;
        device half  *ksl = K_sc + layer_sc;
        device half  *vsl = V_sc + layer_sc;
        device float *ik  = idx_k_raw + ulong(l) * 2048ULL * 128ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            uint s_pos = tp.pos0 + src, d_pos = tp.pos0 + k;
            // 512 bytes = 256 threads x 2 bytes
            ((device char2 *)(kl + ulong(d_pos) * 512ULL))[tid] = ((device const char2 *)(kl + ulong(s_pos) * 512ULL))[tid];
            ((device char2 *)(vl + ulong(d_pos) * 512ULL))[tid] = ((device const char2 *)(vl + ulong(s_pos) * 512ULL))[tid];
            if (tid < 16u) {
                ksl[ulong(d_pos) * 16ULL + tid] = ksl[ulong(s_pos) * 16ULL + tid];
                vsl[ulong(d_pos) * 16ULL + tid] = vsl[ulong(s_pos) * 16ULL + tid];
            }
            if (tid < 128u && tp.max_ctx > 2051u) {
                ik[(d_pos & 2047u) * 128u + tid] = ik[(s_pos & 2047u) * 128u + tid];
            }
        }
    } else if (tg_id < 40u) {
        uint g = tg_id - 10u;
        device float *cv = pend_conv + ulong(g) * 8ULL * 8192ULL;
        device float *ba = pend_ba   + ulong(g) * 8ULL * 64ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            for (uint j = tid; j < 2048u; j += 256u) {
                ((device float4 *)(cv + ulong(k) * 8192ULL))[j] = ((device const float4 *)(cv + ulong(src) * 8192ULL))[j];
            }
            if (tid < 64u) {
                ba[k * 64u + tid] = ba[src * 64u + tid];
            }
        }
    } else if (tg_id < 50u) {
        uint chunk = tg_id - 40u;
        uint off4 = chunk * 256u + tid;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            ((device float4 *)(df_tap + ulong(k) * 10240ULL))[off4] = ((device const float4 *)(df_tap + ulong(src) * 10240ULL))[off4];
        }
    }
}
