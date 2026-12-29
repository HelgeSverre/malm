// ============================================================================
// gemm_decode.metal — High-Occupancy Roofline Dense Decode GEMM Kernels (B = 2..8, Apple8)
// Designed to #include at the bottom of metal/kernels.metal.
// Zero duplicate symbols; all helpers live in namespace std_dec.
//
// Microarchitecture (Apple M2 Max, 38 cores, 400 GB/s LPDDR5, 32 KiB TG SRAM):
//   Register-Direct Strided K-Split Apple8 sgmatrix MMA:
//   - Maps each lane via sgmatrix::lane_map(lane) directly to row `r0 + l.fm`
//     and K-chunk `c = l.fn >> 1` (lo=[4c..4c+3], hi=[16+4c..16+4c+3]), matching
//     X loaded at k_lane_base = 4*(l.fm>>1) + 16*(l.fm&1).
//   - Strided K-Split (8..32 SGs/TG: ib = simd_gid; ib < nb; ib += KS) makes
//     all SGs on a core fetch adjacent blocks of the same rows simultaneously
//     (100% 128-byte DRAM cache-line utilization), eliminates 64-128 inner-loop
//     barriers (ONLY 1 epilogue barrier!), uses 2-8 KiB TG SRAM (max occupancy),
//     and launches 33-3,000+ TGs with small BM=8..32 saturating all 38 cores.
// ============================================================================

namespace std_dec {

// Low-register Q5_K 1-block (256-elem) register-direct sgmatrix MMA helper.
// Hoists header & qh, masks dm once for tail rows (zero inner-loop valid selects),
// shift-reduces qh (<<4,3,2,1,0,>>1,2,3), reads each b.qs uint ONCE for lo/hi nibbles.
inline void q5_k_mma_blk_1x8(
    device const block_q5_K &b,
    bool valid,
    device const float *xt0,
    device const float *xt1,
    uint ib_off,
    uint c,
    thread float2 &acc)
{
    uint4 h = *(device const uint4 *)&b;
    half2 dm = valid ? as_type<half2>(h.x) : half2(0.0h);
    half ndmin = -dm.y;
    uint qh_l = *(device const uint *)(b.qh + 4u * c);
    uint qh_h = *(device const uint *)(b.qh + 16u + 4u * c);

    // Sub-blocks 0..3
    {
        half4 ds_v  = half4(as_type<uchar4>(h.y & 0x3F3F3F3Fu)) * dm.x;
        half4 ndm_v = half4(as_type<uchar4>(h.z & 0x3F3F3F3Fu)) * ndmin;
        uint ql_l = *(device const uint *)(b.qs + 4u * c);
        uint ql_h = *(device const uint *)(b.qs + 16u + 4u * c);
        {
            half4 lo = fma(half4(as_type<uchar4>((ql_l & 0x0F0F0F0Fu) | ((qh_l << 4) & 0x10101010u))), ds_v[0], ndm_v[0]);
            half4 hv = fma(half4(as_type<uchar4>((ql_h & 0x0F0F0F0Fu) | ((qh_h << 4) & 0x10101010u))), ds_v[0], ndm_v[0]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 0u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 0u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        {
            half4 lo = fma(half4(as_type<uchar4>(((ql_l >> 4) & 0x0F0F0F0Fu) | ((qh_l << 3) & 0x10101010u))), ds_v[1], ndm_v[1]);
            half4 hv = fma(half4(as_type<uchar4>(((ql_h >> 4) & 0x0F0F0F0Fu) | ((qh_h << 3) & 0x10101010u))), ds_v[1], ndm_v[1]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 32u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 32u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        ql_l = *(device const uint *)(b.qs + 32u + 4u * c);
        ql_h = *(device const uint *)(b.qs + 48u + 4u * c);
        {
            half4 lo = fma(half4(as_type<uchar4>((ql_l & 0x0F0F0F0Fu) | ((qh_l << 2) & 0x10101010u))), ds_v[2], ndm_v[2]);
            half4 hv = fma(half4(as_type<uchar4>((ql_h & 0x0F0F0F0Fu) | ((qh_h << 2) & 0x10101010u))), ds_v[2], ndm_v[2]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 64u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 64u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        {
            half4 lo = fma(half4(as_type<uchar4>(((ql_l >> 4) & 0x0F0F0F0Fu) | ((qh_l << 1) & 0x10101010u))), ds_v[3], ndm_v[3]);
            half4 hv = fma(half4(as_type<uchar4>(((ql_h >> 4) & 0x0F0F0F0Fu) | ((qh_h << 1) & 0x10101010u))), ds_v[3], ndm_v[3]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 96u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 96u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
    }
    // Sub-blocks 4..7
    {
        uint sc47 = (h.w & 0x0F0F0F0Fu) | ((h.y >> 2) & 0x30303030u);
        uint mn47 = ((h.w >> 4) & 0x0F0F0F0Fu) | ((h.z >> 2) & 0x30303030u);
        half4 ds_v  = half4(as_type<uchar4>(sc47)) * dm.x;
        half4 ndm_v = half4(as_type<uchar4>(mn47)) * ndmin;
        uint ql_l = *(device const uint *)(b.qs + 64u + 4u * c);
        uint ql_h = *(device const uint *)(b.qs + 80u + 4u * c);
        {
            half4 lo = fma(half4(as_type<uchar4>((ql_l & 0x0F0F0F0Fu) | (qh_l & 0x10101010u))), ds_v[0], ndm_v[0]);
            half4 hv = fma(half4(as_type<uchar4>((ql_h & 0x0F0F0F0Fu) | (qh_h & 0x10101010u))), ds_v[0], ndm_v[0]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 128u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 128u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        {
            half4 lo = fma(half4(as_type<uchar4>(((ql_l >> 4) & 0x0F0F0F0Fu) | ((qh_l >> 1) & 0x10101010u))), ds_v[1], ndm_v[1]);
            half4 hv = fma(half4(as_type<uchar4>(((ql_h >> 4) & 0x0F0F0F0Fu) | ((qh_h >> 1) & 0x10101010u))), ds_v[1], ndm_v[1]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 160u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 160u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        ql_l = *(device const uint *)(b.qs + 96u + 4u * c);
        ql_h = *(device const uint *)(b.qs + 112u + 4u * c);
        {
            half4 lo = fma(half4(as_type<uchar4>((ql_l & 0x0F0F0F0Fu) | ((qh_l >> 2) & 0x10101010u))), ds_v[2], ndm_v[2]);
            half4 hv = fma(half4(as_type<uchar4>((ql_h & 0x0F0F0F0Fu) | ((qh_h >> 2) & 0x10101010u))), ds_v[2], ndm_v[2]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 192u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 192u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        {
            half4 lo = fma(half4(as_type<uchar4>(((ql_l >> 4) & 0x0F0F0F0Fu) | ((qh_l >> 3) & 0x10101010u))), ds_v[3], ndm_v[3]);
            half4 hv = fma(half4(as_type<uchar4>(((ql_h >> 4) & 0x0F0F0F0Fu) | ((qh_h >> 3) & 0x10101010u))), ds_v[3], ndm_v[3]);
            half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + 224u));
            half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + 224u));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
    }
}

// Low-register Q4_K 2x8 Shared-X 1-block (256-elem) register-direct sgmatrix MMA helper.
// Loads X once per sub-block and shares across both 8-row tiles (2x fewer X loads/convs!),
// masks dm once for tail rows, keeps full FP16 precision (no subnormal underflow).
inline void q4_k_mma_blk_2x8(
    device const block_q4_K &ba, bool va,
    device const block_q4_K &bb, bool vb,
    device const float *xt0, device const float *xt1,
    uint ib_off, uint c,
    thread float2 &acc0, thread float2 &acc1)
{
    uint4 ha = *(device const uint4 *)&ba;
    uint4 hb = *(device const uint4 *)&bb;
    half2 dma = va ? as_type<half2>(ha.x) : half2(0.0h);
    half2 dmb = vb ? as_type<half2>(hb.x) : half2(0.0h);
    half ndma = -dma.y, ndmb = -dmb.y;

    // Pairs 0..1 (sub-blocks 0..3)
    {
        half4 dsa = half4(as_type<uchar4>(ha.y & 0x3F3F3F3Fu)) * dma.x;
        half4 mna = half4(as_type<uchar4>(ha.z & 0x3F3F3F3Fu)) * ndma;
        half4 dsb = half4(as_type<uchar4>(hb.y & 0x3F3F3F3Fu)) * dmb.x;
        half4 mnb = half4(as_type<uchar4>(hb.z & 0x3F3F3F3Fu)) * ndmb;
        #pragma unroll
        for (uint pair = 0u; pair < 2u; ++pair) {
            uint qla_l = *(device const uint *)(ba.qs + pair * 32u + 4u * c);
            uint qla_h = *(device const uint *)(ba.qs + pair * 32u + 16u + 4u * c);
            uint qlb_l = *(device const uint *)(bb.qs + pair * 32u + 4u * c);
            uint qlb_h = *(device const uint *)(bb.qs + pair * 32u + 16u + 4u * c);
            uint sub0 = pair << 1, sub1 = sub0 + 1u;
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + (sub0 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + (sub0 << 5)));
                half4 la = fma(half4(as_type<uchar4>(qla_l & 0x0F0F0F0Fu)), dsa[sub0], mna[sub0]);
                half4 ha_ = fma(half4(as_type<uchar4>(qla_h & 0x0F0F0F0Fu)), dsa[sub0], mna[sub0]);
                half4 lb = fma(half4(as_type<uchar4>(qlb_l & 0x0F0F0F0Fu)), dsb[sub0], mnb[sub0]);
                half4 hb_ = fma(half4(as_type<uchar4>(qlb_h & 0x0F0F0F0Fu)), dsb[sub0], mnb[sub0]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la[j], ha_[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb[j], hb_[j]), xv);
                }
            }
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + (sub1 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + (sub1 << 5)));
                half4 la = fma(half4(as_type<uchar4>((qla_l >> 4) & 0x0F0F0F0Fu)), dsa[sub1], mna[sub1]);
                half4 ha_ = fma(half4(as_type<uchar4>((qla_h >> 4) & 0x0F0F0F0Fu)), dsa[sub1], mna[sub1]);
                half4 lb = fma(half4(as_type<uchar4>((qlb_l >> 4) & 0x0F0F0F0Fu)), dsb[sub1], mnb[sub1]);
                half4 hb_ = fma(half4(as_type<uchar4>((qlb_h >> 4) & 0x0F0F0F0Fu)), dsb[sub1], mnb[sub1]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la[j], ha_[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb[j], hb_[j]), xv);
                }
            }
        }
    }
    // Pairs 2..3 (sub-blocks 4..7)
    {
        half4 dsa = half4(as_type<uchar4>((ha.w & 0x0F0F0F0Fu) | ((ha.y >> 2) & 0x30303030u))) * dma.x;
        half4 mna = half4(as_type<uchar4>(((ha.w >> 4) & 0x0F0F0F0Fu) | ((ha.z >> 2) & 0x30303030u))) * ndma;
        half4 dsb = half4(as_type<uchar4>((hb.w & 0x0F0F0F0Fu) | ((hb.y >> 2) & 0x30303030u))) * dmb.x;
        half4 mnb = half4(as_type<uchar4>(((hb.w >> 4) & 0x0F0F0F0Fu) | ((hb.z >> 2) & 0x30303030u))) * ndmb;
        #pragma unroll
        for (uint pair = 2u; pair < 4u; ++pair) {
            uint qla_l = *(device const uint *)(ba.qs + pair * 32u + 4u * c);
            uint qla_h = *(device const uint *)(ba.qs + pair * 32u + 16u + 4u * c);
            uint qlb_l = *(device const uint *)(bb.qs + pair * 32u + 4u * c);
            uint qlb_h = *(device const uint *)(bb.qs + pair * 32u + 16u + 4u * c);
            uint sub0 = pair << 1, sub1 = sub0 + 1u;
            uint idx0 = sub0 - 4u, idx1 = idx0 + 1u;
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + (sub0 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + (sub0 << 5)));
                half4 la = fma(half4(as_type<uchar4>(qla_l & 0x0F0F0F0Fu)), dsa[idx0], mna[idx0]);
                half4 ha_ = fma(half4(as_type<uchar4>(qla_h & 0x0F0F0F0Fu)), dsa[idx0], mna[idx0]);
                half4 lb = fma(half4(as_type<uchar4>(qlb_l & 0x0F0F0F0Fu)), dsb[idx0], mnb[idx0]);
                half4 hb_ = fma(half4(as_type<uchar4>(qlb_h & 0x0F0F0F0Fu)), dsb[idx0], mnb[idx0]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la[j], ha_[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb[j], hb_[j]), xv);
                }
            }
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + ib_off + (sub1 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + ib_off + (sub1 << 5)));
                half4 la = fma(half4(as_type<uchar4>((qla_l >> 4) & 0x0F0F0F0Fu)), dsa[idx1], mna[idx1]);
                half4 ha_ = fma(half4(as_type<uchar4>((qla_h >> 4) & 0x0F0F0F0Fu)), dsa[idx1], mna[idx1]);
                half4 lb = fma(half4(as_type<uchar4>((qlb_l >> 4) & 0x0F0F0F0Fu)), dsb[idx1], mnb[idx1]);
                half4 hb_ = fma(half4(as_type<uchar4>((qlb_h >> 4) & 0x0F0F0F0Fu)), dsb[idx1], mnb[idx1]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la[j], ha_[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb[j], hb_[j]), xv);
                }
            }
        }
    }
}

// Shared Q4_0 SoA Strided K-Split-8 4x8 (BM=32, tg=256, 8 KiB sh) helper.
// Hoists row pointers, computes shared xsum = sum(-7.5 * X) ONCE per 4 rows,
// and applies FP32 post-scale (eliminates per-row sub & mul -> +14% faster & higher precision!).
// Supports both full vocab (n_base=M) and DFlash2 narrow remap (r>=n_base -> spec_base + r - n_base).
inline void lm_head_q4_0_ks8_4x8(
    device const uint4 *W_qs,
    device const half  *W_sc,
    device const float *X,
    device float       *Y,
    uint K, uint M, uint B, uint n_base, uint spec_base,
    uint r0, uint t0,
    ushort simd_gid, ushort lane,
    threadgroup float2 (&sh)[8][4][32])
{
    uint nb = K >> 5;
    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row_base = r0 + l.fm;
    device const uint *wqs[4];
    device const half *wsc[4];
    float vmask[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint row = row_base + k * 8u;
        vmask[k] = (row < M) ? 1.0f : 0.0f;
        uint r_c = min(row, M - 1u);
        uint src_row = (r_c < n_base) ? r_c : (spec_base + (r_c - n_base));
        ulong blk_off = ulong(src_row) * nb;
        wqs[k] = (device const uint *)(W_qs + blk_off) + c;
        wsc[k] = W_sc + blk_off;
    }
    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * K + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * K + k_lane_base;

    float2 acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    for (uint ib = simd_gid; ib < nb; ib += 8u) {
        uint xblk = ib << 5;
        half4 x0 = half4(*(device const float4 *)(xt0 + xblk));
        half4 x1 = half4(*(device const float4 *)(xt1 + xblk));
        float2 xsum = float2(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(xsum, half2(-7.5h, -7.5h), half2(x0[j], x1[j]));
        uint qidx = ib << 2;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint qv = wqs[k][qidx];
            float sc = float(wsc[k][ib]) * vmask[k];
            half4 lo = half4(as_type<uchar4>(qv & 0x0F0F0F0Fu));
            half4 hv = half4(as_type<uchar4>((qv >> 4) & 0x0F0F0F0Fu));
            float2 blk = xsum;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(blk, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
            acc[k] = fma(blk, sc, acc[k]);
        }
    }
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) sh[simd_gid][k][lane] = acc[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid < 4u) {
        uint row = row_base + simd_gid * 8u;
        if (row < M) {
            float2 tot = ((sh[0][simd_gid][lane] + sh[1][simd_gid][lane]) + (sh[2][simd_gid][lane] + sh[3][simd_gid][lane]))
                       + ((sh[4][simd_gid][lane] + sh[5][simd_gid][lane]) + (sh[6][simd_gid][lane] + sh[7][simd_gid][lane]));
            uint t_a = t0 + l.fn;
            if (t_a < B)      Y[ulong(t_a)      * M + row] = tot.x;
            if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + row] = tot.y;
        }
    }
}

} // namespace std_dec

// ============================================================================
// 1. gemm_q5_k_b8_fast — Strided K-Split-8 Low-Reg sgmatrix Q5_K GEMM (B=2..8)
//    Targets GDN qkv_gate (519 MB, M=2048..12288, K=2048).
//    BM = 16 rows/TG (2x8 tiles), tg = 256 (8 SGs), 4 KiB TG SRAM, 1 barrier total!
//    Launch: gridTG = ((M + 15) / 16, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void gemm_q5_k_b8_fast(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][2][32]; // 4 KiB
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 16u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint ra = r0 + l.fm, rb = r0 + 8u + l.fm;
    bool va = (ra < M), vb = (rb < M);
    device const block_q5_K *wa = W + ulong(min(ra, M - 1u)) * nb;
    device const block_q5_K *wb = W + ulong(min(rb, M - 1u)) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * K + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * K + k_lane_base;

    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    for (uint ib = simd_gid; ib < nb; ib += 8u) {
        std_dec::q5_k_mma_blk_1x8(wa[ib], va, xt0, xt1, ib << 8, c, acc0);
        std_dec::q5_k_mma_blk_1x8(wb[ib], vb, xt0, xt1, ib << 8, c, acc1);
    }

    sh[simd_gid][0][lane] = acc0;
    sh[simd_gid][1][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid < 2u) {
        uint row = (simd_gid == 0u) ? ra : rb;
        if (row < M) {
            float2 tot = ((sh[0][simd_gid][lane] + sh[1][simd_gid][lane]) + (sh[2][simd_gid][lane] + sh[3][simd_gid][lane]))
                       + ((sh[4][simd_gid][lane] + sh[5][simd_gid][lane]) + (sh[6][simd_gid][lane] + sh[7][simd_gid][lane]));
            uint t_a = t0 + l.fn;
            if (t_a < B)      Y[ulong(t_a)      * M + row] = tot.x;
            if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + row] = tot.y;
        }
    }
}

// ============================================================================
// 2. gemm_q8_0_b8_fast — Strided K-Split-8 sgmatrix Q8_0 GEMM (B=2..8)
//    Targets ssm_out, attn_output, attn_q/k/v, shexp_down, ssm_beta_alpha, DFlash2 Q8_0.
//    BM = 8 rows/TG, tg = 256 (8 SGs), 2 KiB TG SRAM, 1 barrier total!
//    dims.w == 0: standard [K -> M] writing Y[t * M + col]
//    dims.w == 1: QSA Q-only (M=4096) reading/writing interleaved Q slots (stride 8192)
//    Launch: gridTG = ((M + 7) / 8, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void gemm_q8_0_b8_fast(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, qsa_q_only)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][32]; // 2 KiB
    uint K = dims.x, M = dims.y, B = dims.z, qsa_q_only = dims.w;
    uint r0 = tg_id.x * 8u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row = r0 + l.fm;
    bool valid = (row < M);
    uint r_c = min(row, M - 1u);
    uint src_r = qsa_q_only ? (((r_c & ~255u) << 1) | (r_c & 255u)) : r_c;
    device const block_q8_0 *wrow = W + ulong(src_r) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * K + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * K + k_lane_base;

    float vm = valid ? 1.0f : 0.0f;
    float2 acc = float2(0.0f);
    for (uint ib = simd_gid; ib < nb; ib += 8u) {
        device const block_q8_0 &b = wrow[ib];
        half4 lo = half4(*(device const packed_char4 *)(b.qs + 4u * c));
        half4 hv = half4(*(device const packed_char4 *)(b.qs + 16u + 4u * c));
        uint xblk = ib << 5;
        half4 x0 = half4(*(device const float4 *)(xt0 + xblk));
        half4 x1 = half4(*(device const float4 *)(xt1 + xblk));
        float2 blk = float2(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            sgmatrix::mma_acc(blk, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
        acc = fma(blk, float(b.d) * vm, acc);
    }

    sh[simd_gid][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u && valid) {
        float2 tot = ((sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]))
                   + ((sh[4][lane] + sh[5][lane]) + (sh[6][lane] + sh[7][lane]));
        uint out_stride = qsa_q_only ? 8192u : M;
        uint t_a = t0 + l.fn;
        if (t_a < B)      Y[ulong(t_a)      * out_stride + src_r] = tot.x;
        if (t_a + 1u < B) Y[ulong(t_a + 1u) * out_stride + src_r] = tot.y;
    }
}

// ============================================================================
// 3. gemm_q4_k_b8_fast — Strided K-Split-8 Shared-X 2x8 sgmatrix Q4_K GEMM (B=2..8)
//    Targets DFlash2 5L dense projections (q/o/gate/up/down) & trunk Q4_K!
//    BM = 16 rows/TG (2x8 shared-X), tg = 256 (8 SGs), 4 KiB TG SRAM, 1 barrier total!
//    Launch: gridTG = ((M + 15) / 16, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void gemm_q4_k_b8_fast(
    device const block_q4_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][2][32]; // 4 KiB
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 16u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint ra = r0 + l.fm, rb = r0 + 8u + l.fm;
    bool va = (ra < M), vb = (rb < M);
    device const block_q4_K *wa = W + ulong(min(ra, M - 1u)) * nb;
    device const block_q4_K *wb = W + ulong(min(rb, M - 1u)) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * K + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * K + k_lane_base;

    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    for (uint ib = simd_gid; ib < nb; ib += 8u) {
        std_dec::q4_k_mma_blk_2x8(wa[ib], va, wb[ib], vb, xt0, xt1, ib << 8, c, acc0, acc1);
    }

    sh[simd_gid][0][lane] = acc0;
    sh[simd_gid][1][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid < 2u) {
        uint row = (simd_gid == 0u) ? ra : rb;
        if (row < M) {
            float2 tot = ((sh[0][simd_gid][lane] + sh[1][simd_gid][lane]) + (sh[2][simd_gid][lane] + sh[3][simd_gid][lane]))
                       + ((sh[4][simd_gid][lane] + sh[5][simd_gid][lane]) + (sh[6][simd_gid][lane] + sh[7][simd_gid][lane]));
            uint t_a = t0 + l.fn;
            if (t_a < B)      Y[ulong(t_a)      * M + row] = tot.x;
            if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + row] = tot.y;
        }
    }
}

// ============================================================================
// 4. hc_down_silu_q8_0_b8_fast — Fused HC Down+Inject+SiLU (Q8_0, K=8192, M=256/260)
//    Strided K-Split-32 (tg=1024, BM=8 -> 33 TGs x 32 SGs = 1,056 SGs, 8 blks/SG!),
//    8x less x_hat L2 traffic, 8 KiB TG SRAM, ONLY 1 epilogue barrier!
//    Launch: gridTG = ((out_m + 7) / 8, (B + 7) / 8, 1), tg = (1024, 1, 1)
// ============================================================================
kernel void hc_down_silu_q8_0_b8_fast(
    device const block_q8_0 *W      [[buffer(0)]], // [out_m, 256] (K=8192)
    device const float      *x_hat  [[buffer(1)]], // [B, 8192]
    device float            *lo     [[buffer(2)]], // [B, 256]
    device float            *inject [[buffer(3)]], // [B, 4]
    constant uint2          &params [[buffer(4)]], // (out_m, B)
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    ushort simd_gid                 [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[32][32]; // 8 KiB
    uint out_m = params.x, B = params.y;
    uint r0 = tg_id.x * 8u, t0 = tg_id.y * 8u;
    if (r0 >= out_m || t0 >= B) return;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row = r0 + l.fm;
    bool valid = (row < out_m);
    device const block_q8_0 *wrow = W + ulong(min(row, out_m - 1u)) * 256u;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = x_hat + ulong(min(t0 + l.fn + 0u, B - 1u)) * 8192u + k_lane_base;
    device const float *xt1 = x_hat + ulong(min(t0 + l.fn + 1u, B - 1u)) * 8192u + k_lane_base;

    float vm = valid ? 1.0f : 0.0f;
    float2 acc = float2(0.0f);
    for (uint ib = simd_gid; ib < 256u; ib += 32u) {
        device const block_q8_0 &b = wrow[ib];
        half4 lo_w = half4(*(device const packed_char4 *)(b.qs + 4u * c));
        half4 hv_w = half4(*(device const packed_char4 *)(b.qs + 16u + 4u * c));
        uint xblk = ib << 5;
        half4 x0 = half4(*(device const float4 *)(xt0 + xblk));
        half4 x1 = half4(*(device const float4 *)(xt1 + xblk));
        float2 blk = float2(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            sgmatrix::mma_acc(blk, half2(lo_w[j], hv_w[j]), half2(x0[j], x1[j]));
        }
        acc = fma(blk, float(b.d) * vm, acc);
    }

    sh[simd_gid][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u && valid) {
        float2 tot = float2(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 32u; ++s) tot += sh[s][lane];
        float v0 = 0.25f * tot.x;
        float v1 = 0.25f * tot.y;
        uint t_a = t0 + l.fn;
        if (row < 256u) {
            if (t_a < B)      lo[ulong(t_a)      * 256u + row] = silu_f(v0);
            if (t_a + 1u < B) lo[ulong(t_a + 1u) * 256u + row] = silu_f(v1);
        } else {
            uint ii = row - 256u;
            if (t_a < B)      inject[ulong(t_a)      * 4u + ii] = v0;
            if (t_a + 1u < B) inject[ulong(t_a + 1u) * 4u + ii] = v1;
        }
    }
}

// ============================================================================
// 5. hc_up_collapse_q6_k_b8_fast — Fused HC Up (Q6_K, K=256, M=8192) + Collapse
//    Splits BOTH 4 streams (s=sg>>1) AND 2 Q6_K halves (h=sg&1) across 8 SGs/TG!
//    256 TGs x 8 SGs = 2,048 SGs, L1-resident lo (no smLo!), 2 KiB sh -> max occ!
//    Launch: gridTG = (2048 / 8, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void hc_up_collapse_q6_k_b8_fast(
    device const block_q6_K *W_up  [[buffer(0)]], // [4 * 2048] (1 block/row, K=256)
    device const float      *lo    [[buffer(1)]], // [B, 256]
    device const float      *x_hat [[buffer(2)]], // [B, 8192]
    device float            *mixed [[buffer(3)]], // [B, 2048]
    constant uint           &B     [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][32]; // 2 KiB: [s*2 + h][lane]
    uint t0 = tg_id.y * 8u;
    if (tg_id.x * 8u >= 2048u || t0 >= B) return;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint d = tg_id.x * 8u + l.fm;
    uint s = simd_gid >> 1; // 0..3 (stream)
    uint h = simd_gid & 1u; // 0..1 (half of 256-elem Q6_K block)

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint h_off = h << 7;
    device const float *lo_t0 = lo + ulong(min(t0 + l.fn + 0u, B - 1u)) * 256u + h_off + k_lane_base;
    device const float *lo_t1 = lo + ulong(min(t0 + l.fn + 1u, B - 1u)) * 256u + h_off + k_lane_base;

    device const block_q6_K &b = W_up[s * 2048u + d];
    uint ql0_lo = as_type<uint>(*(device const packed_ushort2 *)(b.ql + h * 64u + 4u * c));
    uint ql0_hi = as_type<uint>(*(device const packed_ushort2 *)(b.ql + h * 64u + 16u + 4u * c));
    uint ql1_lo = as_type<uint>(*(device const packed_ushort2 *)(b.ql + h * 64u + 32u + 4u * c));
    uint ql1_hi = as_type<uint>(*(device const packed_ushort2 *)(b.ql + h * 64u + 48u + 4u * c));
    uint qh_lo  = as_type<uint>(*(device const packed_ushort2 *)(b.qh + h * 32u + 4u * c));
    uint qh_hi  = as_type<uint>(*(device const packed_ushort2 *)(b.qh + h * 32u + 16u + 4u * c));
    uint sc_b   = h << 3;

    float2 g_part = float2(0.0f);
    // Chunk 0 (0..31)
    {
        half s0 = half(b.scales[sc_b + 0u]), s1 = half(b.scales[sc_b + 1u]);
        half4 w_lo = (half4(as_type<uchar4>((ql0_lo & 0x0F0F0F0Fu) | ((qh_lo << 4) & 0x30303030u))) - 32.0h) * s0;
        half4 w_hi = (half4(as_type<uchar4>((ql0_hi & 0x0F0F0F0Fu) | ((qh_hi << 4) & 0x30303030u))) - 32.0h) * s1;
        half4 x0 = half4(*(device const float4 *)(lo_t0 + 0u));
        half4 x1 = half4(*(device const float4 *)(lo_t1 + 0u));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(g_part, half2(w_lo[j], w_hi[j]), half2(x0[j], x1[j]));
    }
    // Chunk 1 (32..63)
    {
        half s0 = half(b.scales[sc_b + 2u]), s1 = half(b.scales[sc_b + 3u]);
        half4 w_lo = (half4(as_type<uchar4>((ql1_lo & 0x0F0F0F0Fu) | ((qh_lo << 2) & 0x30303030u))) - 32.0h) * s0;
        half4 w_hi = (half4(as_type<uchar4>((ql1_hi & 0x0F0F0F0Fu) | ((qh_hi << 2) & 0x30303030u))) - 32.0h) * s1;
        half4 x0 = half4(*(device const float4 *)(lo_t0 + 32u));
        half4 x1 = half4(*(device const float4 *)(lo_t1 + 32u));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(g_part, half2(w_lo[j], w_hi[j]), half2(x0[j], x1[j]));
    }
    // Chunk 2 (64..95)
    {
        half s0 = half(b.scales[sc_b + 4u]), s1 = half(b.scales[sc_b + 5u]);
        half4 w_lo = (half4(as_type<uchar4>(((ql0_lo >> 4) & 0x0F0F0F0Fu) | (qh_lo & 0x30303030u))) - 32.0h) * s0;
        half4 w_hi = (half4(as_type<uchar4>(((ql0_hi >> 4) & 0x0F0F0F0Fu) | (qh_hi & 0x30303030u))) - 32.0h) * s1;
        half4 x0 = half4(*(device const float4 *)(lo_t0 + 64u));
        half4 x1 = half4(*(device const float4 *)(lo_t1 + 64u));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(g_part, half2(w_lo[j], w_hi[j]), half2(x0[j], x1[j]));
    }
    // Chunk 3 (96..127)
    {
        half s0 = half(b.scales[sc_b + 6u]), s1 = half(b.scales[sc_b + 7u]);
        half4 w_lo = (half4(as_type<uchar4>(((ql1_lo >> 4) & 0x0F0F0F0Fu) | ((qh_lo >> 2) & 0x30303030u))) - 32.0h) * s0;
        half4 w_hi = (half4(as_type<uchar4>(((ql1_hi >> 4) & 0x0F0F0F0Fu) | ((qh_hi >> 2) & 0x30303030u))) - 32.0h) * s1;
        half4 x0 = half4(*(device const float4 *)(lo_t0 + 96u));
        half4 x1 = half4(*(device const float4 *)(lo_t1 + 96u));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) sgmatrix::mma_acc(g_part, half2(w_lo[j], w_hi[j]), half2(x0[j], x1[j]));
    }

    sh[simd_gid][lane] = g_part * float(b.d);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SG 0 combines both halves of all 4 streams and collapses directly to mixed!
    if (simd_gid == 0u) {
        uint t_a = t0 + l.fn;
        bool v0 = (t_a < B);
        bool v1 = (t_a + 1u < B);
        float2 sum_mix = float2(0.0f);
        #pragma unroll
        for (uint st = 0u; st < 4u; ++st) {
            float2 g = sh[st * 2u][lane] + sh[st * 2u + 1u][lane];
            if (v0) sum_mix.x = fma(x_hat[ulong(t_a)      * 8192u + st * 2048u + d], sigmoid_f(g.x), sum_mix.x);
            if (v1) sum_mix.y = fma(x_hat[ulong(t_a + 1u) * 8192u + st * 2048u + d], sigmoid_f(g.y), sum_mix.y);
        }
        if (v0) mixed[ulong(t_a)      * 2048u + d] = 0.25f * sum_mix.x;
        if (v1) mixed[ulong(t_a + 1u) * 2048u + d] = 0.25f * sum_mix.y;
    }
}

// ============================================================================
// 6a. lm_head_q4_0_b8_fast — Strided K-Split-8 4x8 Q4_0 SoA Full LM Head (B=4..8)
//     BM = 32 rows/TG, tg = 256 (8 SGs), 8 KiB sh, 1 barrier total (vs 64 in sg8)!
//     Launch: gridTG = ((M + 31) / 32, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void lm_head_q4_0_b8_fast(
    device const uint4 *W_qs [[buffer(0)]],
    device const half  *W_sc [[buffer(1)]],
    device const float *X    [[buffer(2)]],
    device float       *Y    [[buffer(3)]],
    constant uint4     &dims [[buffer(4)]], // (K, M, B, 0)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][4][32]; // 8 KiB
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    std_dec::lm_head_q4_0_ks8_4x8(W_qs, W_sc, X, Y, K, M, B, M, M, r0, t0, simd_gid, lane, sh);
}

// ============================================================================
// 6b. df2_lm_head_narrow_q4_0_b8_fast — DFlash2 Narrow 96K Q4_0 SoA LM Head
//     Maps narrow row r -> (r < n_base ? r : DF2_NARROW_SPEC_BASE + (r - n_base))
//     Launch: gridTG = ((M + 31) / 32, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void df2_lm_head_narrow_q4_0_b8_fast(
    device const uint4 *W_qs [[buffer(0)]],
    device const half  *W_sc [[buffer(1)]],
    device const float *X    [[buffer(2)]],
    device float       *Y    [[buffer(3)]],
    constant uint4     &dims [[buffer(4)]], // (K=2048, M=96064, B=7, n_base=95744)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][4][32]; // 8 KiB
    uint K = dims.x, M = dims.y, B = dims.z, n_base = dims.w;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    std_dec::lm_head_q4_0_ks8_4x8(W_qs, W_sc, X, Y, K, M, B, n_base, DF2_NARROW_SPEC_BASE, r0, t0, simd_gid, lane, sh);
}

// ============================================================================
// 7. gemm_bf16_b8_fast — Strided K-Split-8 sgmatrix BF16 GEMM (B=2..8)
//    Targets QSA idx_q/idx_k (M=512/128) & PLE key/value (M=8192/2048).
//    BM = 8 rows/TG, tg = 256 (8 SGs), 2 KiB TG SRAM, 1 barrier total!
//    Launch: gridTG = ((M + 7) / 8, (B + 7) / 8, 1), tg = (256, 1, 1)
// ============================================================================
kernel void gemm_bf16_b8_fast(
    device const ushort *W    [[buffer(0)]],
    device const float  *X    [[buffer(1)]],
    device float        *Y    [[buffer(2)]],
    constant uint4      &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[8][32]; // 2 KiB
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 8u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row = r0 + l.fm;
    bool valid = (row < M);
    device const ushort *wrow = W + ulong(min(row, M - 1u)) * K;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * K + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * K + k_lane_base;

    float2 acc = float2(0.0f);
    for (uint ib = simd_gid; ib < nb; ib += 8u) {
        uint kb = ib << 5;
        half4 lo, hv;
        if (valid) {
            ushort4 u0 = *(device const ushort4 *)(wrow + kb + 4u * c);
            ushort4 u1 = *(device const ushort4 *)(wrow + kb + 16u + 4u * c);
            lo = half4(bf16_to_f32(u0.x), bf16_to_f32(u0.y), bf16_to_f32(u0.z), bf16_to_f32(u0.w));
            hv = half4(bf16_to_f32(u1.x), bf16_to_f32(u1.y), bf16_to_f32(u1.z), bf16_to_f32(u1.w));
        } else {
            lo = half4(0.0h); hv = half4(0.0h);
        }
        half4 x0 = half4(*(device const float4 *)(xt0 + kb));
        half4 x1 = half4(*(device const float4 *)(xt1 + kb));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
    }

    sh[simd_gid][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u && valid) {
        float2 tot = ((sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]))
                   + ((sh[4][lane] + sh[5][lane]) + (sh[6][lane] + sh[7][lane]));
        uint t_a = t0 + l.fn;
        if (t_a < B)      Y[ulong(t_a)      * M + row] = tot.x;
        if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + row] = tot.y;
    }
}

// ============================================================================
// 8. shexp_fused_gate_up_swiglu_q8_0_b8_fast — Strided K-Split-16 Fused Shexp
//    BM = 8 rows/TG, tg = 512 (16 SGs -> 4 blks/SG!), 8 KiB sh, 1 barrier total!
//    Launch: gridTG = (512 / 8, (B + 7) / 8, 1), tg = (512, 1, 1)
// ============================================================================
kernel void shexp_fused_gate_up_swiglu_q8_0_b8_fast(
    device const block_q8_0 *W_gate [[buffer(0)]],
    device const block_q8_0 *W_up   [[buffer(1)]],
    device const float      *X      [[buffer(2)]], // [B, 2048]
    device float            *H      [[buffer(3)]], // [B, 512]
    constant uint           &B      [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    ushort simd_gid                 [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[16][2][32]; // 8 KiB
    uint r0 = tg_id.x * 8u, t0 = tg_id.y * 8u;
    if (r0 >= 512u || t0 >= B) return;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row = r0 + l.fm;
    device const block_q8_0 *wg = W_gate + ulong(row) * 64u;
    device const block_q8_0 *wu = W_up   + ulong(row) * 64u;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(t0 + l.fn + 0u, B - 1u)) * 2048u + k_lane_base;
    device const float *xt1 = X + ulong(min(t0 + l.fn + 1u, B - 1u)) * 2048u + k_lane_base;

    float2 acc_g = float2(0.0f), acc_u = float2(0.0f);
    for (uint ib = simd_gid; ib < 64u; ib += 16u) {
        device const block_q8_0 &bg = wg[ib];
        half4 lg = half4(*(device const packed_char4 *)(bg.qs + 4u * c));
        half4 hg = half4(*(device const packed_char4 *)(bg.qs + 16u + 4u * c));

        device const block_q8_0 &bu = wu[ib];
        half4 lu = half4(*(device const packed_char4 *)(bu.qs + 4u * c));
        half4 hu = half4(*(device const packed_char4 *)(bu.qs + 16u + 4u * c));

        uint xblk = ib << 5;
        half4 x0 = half4(*(device const float4 *)(xt0 + xblk));
        half4 x1 = half4(*(device const float4 *)(xt1 + xblk));
        float2 bg_acc = float2(0.0f), bu_acc = float2(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            half2 bv = half2(x0[j], x1[j]);
            sgmatrix::mma_acc(bg_acc, half2(lg[j], hg[j]), bv);
            sgmatrix::mma_acc(bu_acc, half2(lu[j], hu[j]), bv);
        }
        acc_g = fma(bg_acc, float(bg.d), acc_g);
        acc_u = fma(bu_acc, float(bu.d), acc_u);
    }

    sh[simd_gid][0][lane] = acc_g;
    sh[simd_gid][1][lane] = acc_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float2 tg = float2(0.0f), tu = float2(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            tg += sh[s][0][lane];
            tu += sh[s][1][lane];
        }
        uint t_a = t0 + l.fn;
        if (t_a < B)      H[ulong(t_a)      * 512u + row] = silu_f(tg.x) * tu.x;
        if (t_a + 1u < B) H[ulong(t_a + 1u) * 512u + row] = silu_f(tg.y) * tu.y;
    }
}

// ============================================================================
// 9. moe_router_gemv_topk8_b8_fast — Strided K-Split-16 Fused F32 Router + Top-8
//    BM = 8 rows/TG (32 TGs x 16 SGs = 512 SGs -> 4 iters/SG!), 4 KiB sh!
//    Launch: gridTG = (32, 1, 1), tg = (512, 1, 1)
// ============================================================================
kernel void moe_router_gemv_topk8_b8_fast(
    device const float *W       [[buffer(0)]], // [256, 2048] F32
    device const float *X       [[buffer(1)]], // [B, 2048] F32
    device atomic_uint *scratch [[buffer(2)]], // [8 * 256 + 1] u32
    device uint        *top_ids [[buffer(3)]], // [B, 8]
    device float       *top_w   [[buffer(4)]], // [B, 8]
    constant uint      &B       [[buffer(5)]], // 1..8
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint n_tg                   [[threadgroups_per_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    ushort simd_gid             [[simdgroup_index_in_threadgroup]],
    ushort n_sg                 [[simdgroups_per_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float2 sh[16][32]; // 4 KiB
    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint row = tg_id * 8u + l.fm;
    device const float *wrow = W + ulong(row) * 2048u;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(min(l.fn + 0u, B - 1u)) * 2048u + k_lane_base;
    device const float *xt1 = X + ulong(min(l.fn + 1u, B - 1u)) * 2048u + k_lane_base;

    float2 acc = float2(0.0f);
    for (uint ib = simd_gid; ib < 64u; ib += 16u) {
        uint kb = ib << 5;
        half4 lo = half4(*(device const float4 *)(wrow + kb + 4u * c));
        half4 hv = half4(*(device const float4 *)(wrow + kb + 16u + 4u * c));
        half4 x0 = half4(*(device const float4 *)(xt0 + kb));
        half4 x1 = half4(*(device const float4 *)(xt1 + kb));
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            sgmatrix::mma_acc(acc, half2(lo[j], hv[j]), half2(x0[j], x1[j]));
        }
    }

    sh[simd_gid][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float2 tot = float2(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) tot += sh[s][lane];
        if (l.fn < B)      atomic_store_explicit(&scratch[(l.fn + 0u) * 256u + row], as_type<uint>(tot.x), memory_order_relaxed);
        if (l.fn + 1u < B) atomic_store_explicit(&scratch[(l.fn + 1u) * 256u + row], as_type<uint>(tot.y), memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(&scratch[8u * 256u], 1u, memory_order_relaxed);
        is_last[0] = (prev == n_tg - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;

    if (tid == 0u) {
        atomic_store_explicit(&scratch[8u * 256u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    for (uint bi = simd_gid; bi < B; bi += n_sg) {
        uint base = bi * 256u + lane * 8u;
        float vals[8];
        float local_max = -INFINITY;
        for (uint i = 0u; i < 8u; ++i) {
            float v = as_type<float>(atomic_load_explicit(&scratch[base + i], memory_order_relaxed));
            vals[i] = v;
            local_max = max(local_max, v);
        }
        float gmax = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            vals[i] = exp(vals[i] - gmax);
            local_sum += vals[i];
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        float chosen_w[8]; uint chosen_id[8]; float sum_w = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float best_v = -1.0f; uint best_i = 0u;
            for (uint i = 0u; i < 8u; ++i) {
                if (vals[i] > best_v) { best_v = vals[i]; best_i = lane * 8u + i; }
            }
            float win_v = simd_max(best_v);
            uint win_id = simd_min((best_v == win_v) ? best_i : 0xFFFFFFFFu);
            if (win_id >= lane * 8u && win_id < lane * 8u + 8u) vals[win_id - lane * 8u] = -2.0f;
            chosen_id[k] = win_id; chosen_w[k] = win_v; sum_w += win_v;
        }
        if (lane == 0u) {
            float denom = max(sum_w, 6.103515625e-5f);
            for (uint k = 0u; k < 8u; ++k) {
                top_ids[bi * 8u + k] = chosen_id[k];
                top_w[bi * 8u + k]   = chosen_w[k] / denom;
            }
        }
    }
}
