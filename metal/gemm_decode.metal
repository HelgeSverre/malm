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

// Apple8 zero-shift FP16 magic-bias nibble unpack helpers (exact integer -> half4!).
// Low nibbles [0..15] inject into 0x6400 (1024.0h, ULP=1.0h); high nibbles [0..15]
// stay in bits 4..7 and inject into 0x5400 (64.0h, ULP=1/16h -> bits 4..7 == 1..15)
// with ZERO `>> 4` shift! For Q5_K, bit 4 (16) maps to bit 4 of 0x6400 (lo) and
// bit 8 (0x0100) of 0x5400 (hi) -> exact for all 32 values [0..31], bit-exact vs uchar4!
__attribute__((always_inline)) inline half4 unpack_lo4_magic(uint q) {
    half2 e = as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 o = as_type<half2>(((q >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    return half4(e.x, o.x, e.y, o.y);
}

__attribute__((always_inline)) inline half4 unpack_hi4_magic(uint q) {
    half2 e = as_type<half2>((q & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
    half2 o = as_type<half2>(((q >> 8) & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
    return half4(e.x, o.x, e.y, o.y);
}

__attribute__((always_inline)) inline void unpack_lohi4_magic(uint q, thread half4 &lo, thread half4 &hi) {
    uint q8 = q >> 8;
    half2 le = as_type<half2>((q  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 lo_ = as_type<half2>((q8 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 he = as_type<half2>((q  & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
    half2 ho = as_type<half2>((q8 & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
    lo = half4(le.x, lo_.x, le.y, lo_.y);
    hi = half4(he.x, ho.x,  he.y, ho.y);
}

// 5-bit zero-shift magic-bias unpack for Q5_K pair (lo sub-block + hi sub-block from same `q` word).
// `qh_lo_b4` and `qh_hi_b4` carry each byte's 5th bit at bit 4 (mask 0x10101010u).
__attribute__((always_inline)) inline void unpack_q5k_pair_magic(
    uint q, uint qh_lo_b4, uint qh_hi_b4,
    thread half4 &lo, thread half4 &hi)
{
    uint q8 = q >> 8;
    half2 le  = as_type<half2>(((q  & 0x000F000Fu) | (qh_lo_b4 & 0x00100010u)) | 0x64006400u) - half2(1024.0h);
    half2 lo_ = as_type<half2>(((q8 & 0x000F000Fu) | ((qh_lo_b4 >> 8) & 0x00100010u)) | 0x64006400u) - half2(1024.0h);
    half2 he  = as_type<half2>(((q  & 0x00F000F0u) | ((qh_hi_b4 << 4) & 0x01000100u)) | 0x54005400u) - half2(64.0h);
    half2 ho  = as_type<half2>(((q8 & 0x00F000F0u) | ((qh_hi_b4 >> 4) & 0x01000100u)) | 0x54005400u) - half2(64.0h);
    lo = half4(le.x, lo_.x, le.y, lo_.y);
    hi = half4(he.x, ho.x,  he.y, ho.y);
}

// Shared-X Q5_K 2x8 1-block (256-elem) register-direct sgmatrix MMA helper with zero-shift
// 5-bit FP16 magic-bias unpack. Shares X loads across both 8-row tiles (2x fewer X loads)
// and lifts gemm_q5_k_b8_fast maxTG 448 -> 576 (1 -> 2 TGs/core, +7.4% DRAM, bit-exact!).
inline void q5_k_mma_blk_2x8(
    device const block_q5_K &ba, bool va,
    device const block_q5_K &bb, bool vb,
    device const float *xt0, device const float *xt1,
    uint ib_off, uint c,
    thread float2 &acc0, thread float2 &acc1)
{
    uint4 ha = *(device const uint4 *)&ba;
    uint4 hb = *(device const uint4 *)&bb;
    half2 dma = va ? as_type<half2>(ha.x) : half2(0.0h);
    half2 dmb = vb ? as_type<half2>(hb.x) : half2(0.0h);
    half ndma = -dma.y, ndmb = -dmb.y;
    uint qha_l = *(device const uint *)(ba.qh + 4u * c);
    uint qha_h = *(device const uint *)(ba.qh + 16u + 4u * c);
    uint qhb_l = *(device const uint *)(bb.qh + 4u * c);
    uint qhb_h = *(device const uint *)(bb.qh + 16u + 4u * c);

    #pragma clang loop unroll(disable)
    for (uint h_i = 0u; h_i < 2u; ++h_i) {
        uint sca = (h_i == 0u) ? (ha.y & 0x3F3F3F3Fu) : ((ha.w & 0x0F0F0F0Fu) | ((ha.y >> 2) & 0x30303030u));
        uint mna_u = (h_i == 0u) ? (ha.z & 0x3F3F3F3Fu) : (((ha.w >> 4) & 0x0F0F0F0Fu) | ((ha.z >> 2) & 0x30303030u));
        uint scb = (h_i == 0u) ? (hb.y & 0x3F3F3F3Fu) : ((hb.w & 0x0F0F0F0Fu) | ((hb.y >> 2) & 0x30303030u));
        uint mnb_u = (h_i == 0u) ? (hb.z & 0x3F3F3F3Fu) : (((hb.w >> 4) & 0x0F0F0F0Fu) | ((hb.z >> 2) & 0x30303030u));
        half4 dsa = half4(as_type<uchar4>(sca)) * dma.x;
        half4 mna = half4(as_type<uchar4>(mna_u)) * ndma;
        half4 dsb = half4(as_type<uchar4>(scb)) * dmb.x;
        half4 mnb = half4(as_type<uchar4>(mnb_u)) * ndmb;
        uint q_base = h_i * 64u + 4u * c;
        uint x_base = ib_off + h_i * 128u;
        uint qha_l_s = (h_i == 0u) ? (qha_l << 4) : qha_l;
        uint qha_h_s = (h_i == 0u) ? (qha_h << 4) : qha_h;
        uint qhb_l_s = (h_i == 0u) ? (qhb_l << 4) : qhb_l;
        uint qhb_h_s = (h_i == 0u) ? (qhb_h << 4) : qhb_h;

        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            uint qla_l = *(device const uint *)(ba.qs + q_base + p * 32u);
            uint qla_h = *(device const uint *)(ba.qs + q_base + p * 32u + 16u);
            uint qlb_l = *(device const uint *)(bb.qs + q_base + p * 32u);
            uint qlb_h = *(device const uint *)(bb.qs + q_base + p * 32u + 16u);
            uint sh0 = p << 1, sh1 = sh0 + 1u;
            half4 la0, la1, ha0, ha1, lb0, lb1, hb0, hb1;
            unpack_q5k_pair_magic(qla_l, qha_l_s >> sh0, qha_l_s >> sh1, la0, la1);
            unpack_q5k_pair_magic(qla_h, qha_h_s >> sh0, qha_h_s >> sh1, ha0, ha1);
            unpack_q5k_pair_magic(qlb_l, qhb_l_s >> sh0, qhb_l_s >> sh1, lb0, lb1);
            unpack_q5k_pair_magic(qlb_h, qhb_h_s >> sh0, qhb_h_s >> sh1, hb0, hb1);
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + x_base + (sh0 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + x_base + (sh0 << 5)));
                la0 = fma(la0, dsa[sh0], mna[sh0]); ha0 = fma(ha0, dsa[sh0], mna[sh0]);
                lb0 = fma(lb0, dsb[sh0], mnb[sh0]); hb0 = fma(hb0, dsb[sh0], mnb[sh0]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la0[j], ha0[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb0[j], hb0[j]), xv);
                }
            }
            {
                half4 x0 = half4(*(device const float4 *)(xt0 + x_base + (sh1 << 5)));
                half4 x1 = half4(*(device const float4 *)(xt1 + x_base + (sh1 << 5)));
                la1 = fma(la1, dsa[sh1], mna[sh1]); ha1 = fma(ha1, dsa[sh1], mna[sh1]);
                lb1 = fma(lb1, dsb[sh1], mnb[sh1]); hb1 = fma(hb1, dsb[sh1], mnb[sh1]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    half2 xv = half2(x0[j], x1[j]);
                    sgmatrix::mma_acc(acc0, half2(la1[j], ha1[j]), xv);
                    sgmatrix::mma_acc(acc1, half2(lb1[j], hb1[j]), xv);
                }
            }
        }
    }
}

// Low-register Q4_K 2x8 Shared-X 1-block (256-elem) register-direct sgmatrix MMA helper.
// Uses Apple8 zero-shift FP16 magic-bias nibble unpack (+5.3% DRAM, +8.5-10.1% SLC, bit-exact!),
// shares X across both 8-row tiles, masks dm once for tail rows.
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
                half4 la  = fma(unpack_lo4_magic(qla_l), dsa[sub0], mna[sub0]);
                half4 ha_ = fma(unpack_lo4_magic(qla_h), dsa[sub0], mna[sub0]);
                half4 lb  = fma(unpack_lo4_magic(qlb_l), dsb[sub0], mnb[sub0]);
                half4 hb_ = fma(unpack_lo4_magic(qlb_h), dsb[sub0], mnb[sub0]);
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
                half4 la  = fma(unpack_hi4_magic(qla_l), dsa[sub1], mna[sub1]);
                half4 ha_ = fma(unpack_hi4_magic(qla_h), dsa[sub1], mna[sub1]);
                half4 lb  = fma(unpack_hi4_magic(qlb_l), dsb[sub1], mnb[sub1]);
                half4 hb_ = fma(unpack_hi4_magic(qlb_h), dsb[sub1], mnb[sub1]);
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
                half4 la  = fma(unpack_lo4_magic(qla_l), dsa[idx0], mna[idx0]);
                half4 ha_ = fma(unpack_lo4_magic(qla_h), dsa[idx0], mna[idx0]);
                half4 lb  = fma(unpack_lo4_magic(qlb_l), dsb[idx0], mnb[idx0]);
                half4 hb_ = fma(unpack_lo4_magic(qlb_h), dsb[idx0], mnb[idx0]);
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
                half4 la  = fma(unpack_hi4_magic(qla_l), dsa[idx1], mna[idx1]);
                half4 ha_ = fma(unpack_hi4_magic(qla_h), dsa[idx1], mna[idx1]);
                half4 lb  = fma(unpack_hi4_magic(qlb_l), dsb[idx1], mnb[idx1]);
                half4 hb_ = fma(unpack_hi4_magic(qlb_h), dsb[idx1], mnb[idx1]);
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
// Zero-shift FP16 magic-bias nibble unpack lifts maxTG 576 -> 832 (+15.6% DRAM, bit-exact!),
// shares xsum = sum(-7.5 * X) across 4 rows, and applies FP32 post-scale.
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
            half4 lo, hv;
            unpack_lohi4_magic(qv, lo, hv);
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
// 1. gemm_q5_k_b8_fast — Strided K-Split-8 Shared-X 2x8 Magic-Bias sgmatrix Q5_K GEMM (B=2..8)
//    Targets GDN qkv_gate (519 MB, M=2048..12288, K=2048).
//    BM = 16 rows/TG (2x8 tiles), tg = 256 (8 SGs), 4 KiB TG SRAM, maxTG=576 (2 TGs/core)!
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
        std_dec::q5_k_mma_blk_2x8(wa[ib], va, wb[ib], vb, xt0, xt1, ib << 8, c, acc0, acc1);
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

// ============================================================================
// Expert-Deduplicated Register-Direct sgmatrix MoE for B=2..8 Speculative Verify
// ============================================================================
// Across B=2..8 consecutive verify tokens (8*B <= 64 token-expert slots), hot
// experts repeat 2..8x. We deduplicate experts in a single 256-thread TG into
// two disjoint buckets (reusing existing b_moe_work_pool & b_moe_indirect with
// 0 B extra wired RAM and ZERO indirect dispatches):
//   - Bucket A (cnt == 1 or 2, entries[0..63], cnts[0] <= 8*B):
//       Top-branch specialized coalesced IQ4_XS Gate+Up & Q4_K Down reading
//       each unique expert's weights ONCE (~340-355 GB/s at cnt==1, ~266 GB/s
//       unique = ~531 GB/s effective at cnt==2).
//   - Bucket B (cnt >= 3, entries[64..87], cnts[1] <= (8*B)/3 <= 21):
//       Pure high-occupancy register-direct sgmatrix IQ4_XS Gate+Up (maxTG=1024)
//       and Q4_K Down 2x8 (maxTG=832), reading each unique expert ONCE across
//       all 3..8 tokens in its tok_mask (skipped entirely at B==2).
// Both buckets write strictly disjoint pair slots p in [0..8*B-1] and dispatch
// concurrently under MTLDispatchTypeConcurrent before moe_reduce_top8_batch.

namespace moe_b8 {

struct DedupEntry {
    ushort expert;   // 0..255
    uchar  tok_mask; // 8-bit bitmask of active tokens in [0..B-1]
    uchar  cnt;      // 1..8 active (token, slot) pairs
    uchar  pairs[8]; // pair indices p = token*8 + slot (pairs[cnt..7] clamped to pairs[cnt-1])
    uint   pad;      // 16-byte aligned for single uint4 load/store
};

inline void decode_entry_pairs(
    uint4 raw, ushort fn,
    thread uint &eid, thread uint &cnt,
    thread uint &p0, thread uint &p1)
{
    eid = raw.x & 0xFFFFu;
    cnt = (raw.x >> 24) & 0xFFu;
    uint pw = (fn < 4u) ? raw.y : raw.z;
    uint sh = (fn & 2u) << 3;
    p0 = (pw >> sh) & 0xFFu;
    p1 = (pw >> (sh + 8u)) & 0xFFu;
}

} // namespace moe_b8

// 1-TG (256 threads = 1 thread/expert) bitmask dedup for B=2..8 (<2 us compute,
// 1,408 B in b_moe_work_pool + 8 B in b_moe_indirect, ascending expert ID order).
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
kernel void moe_dedup_b8(
    device const uint             *top_ids [[buffer(0)]], // [B, 8]
    device moe_b8::DedupEntry     *entries [[buffer(1)]], // [0..63]=c12, [64..87]=c3p
    device uint                   *cnts    [[buffer(2)]], // [0]=u12, [1]=u3p
    constant uint                 &B       [[buffer(3)]], // 2..8
    uint tid                               [[thread_index_in_threadgroup]],
    ushort simd_gid                        [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]])
{
    threadgroup ushort tg_e[64];
    threadgroup uint   sg1[8];
    threadgroup uint   sg2[8];

    uint n_pairs = B * 8u;
    if (tid < 64u) tg_e[tid] = (tid < n_pairs) ? ushort(top_ids[tid]) : ushort(256u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort me = ushort(tid);
    uint mask = 0u, cnt = 0u, p_lo = 0u, p_hi = 0u;
    for (uint t = 0u; t < B; ++t) {
        uint base = t << 3;
        ushort4 a = *(threadgroup const ushort4 *)(tg_e + base);
        ushort4 b = *(threadgroup const ushort4 *)(tg_e + base + 4u);
        uint m = (uint(a.x == me) << 0) | (uint(a.y == me) << 1) |
                 (uint(a.z == me) << 2) | (uint(a.w == me) << 3) |
                 (uint(b.x == me) << 4) | (uint(b.y == me) << 5) |
                 (uint(b.z == me) << 6) | (uint(b.w == me) << 7);
        if (m != 0u) {
            mask |= (1u << t);
            while (m != 0u) {
                uint s = ctz(m);
                m &= m - 1u;
                if (cnt < 8u) {
                    uint p = base + s;
                    if (cnt < 4u) p_lo |= (p << (cnt << 3));
                    else          p_hi |= (p << ((cnt - 4u) << 3));
                    cnt++;
                }
            }
        }
    }

    uint v1 = (cnt == 1u || cnt == 2u) ? 1u : 0u;
    uint v2 = (cnt >= 3u) ? 1u : 0u;
    uint ex1 = simd_prefix_exclusive_sum(v1);
    uint ex2 = simd_prefix_exclusive_sum(v2);
    if (lane == 31u) { sg1[simd_gid] = ex1 + v1; sg2[simd_gid] = ex2 + v2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint s1 = (lane < 8u) ? sg1[lane] : 0u;
    uint s2 = (lane < 8u) ? sg2[lane] : 0u;
    uint base1 = simd_sum((lane < simd_gid) ? s1 : 0u);
    uint base2 = simd_sum((lane < simd_gid) ? s2 : 0u);
    if (simd_gid == 7u && lane == 0u) {
        cnts[0] = base1 + sg1[7];
        cnts[1] = base2 + sg2[7];
    }

    if (v1 != 0u) {
        uint out_idx = base1 + ex1;
        if (out_idx < 64u) {
            if (cnt == 1u) {
                p_lo = (p_lo & 0xFFu) * 0x01010101u;
                p_hi = p_lo;
            } else {
                uint p1 = (p_lo >> 8) & 0xFFu;
                p_lo |= p1 * 0x01010000u;
                p_hi  = p1 * 0x01010101u;
            }
            *(device uint4 *)&entries[out_idx] = uint4(tid | (mask << 16) | (cnt << 24), p_lo, p_hi, 0u);
        }
    } else if (v2 != 0u) {
        uint out_idx = base2 + ex2;
        if (out_idx < 24u) {
            uint last_p = (cnt <= 4u) ? ((p_lo >> ((cnt - 1u) << 3)) & 0xFFu)
                                      : ((p_hi >> ((cnt - 5u) << 3)) & 0xFFu);
            for (uint k = cnt; k < 8u; ++k) {
                if (k < 4u) p_lo |= (last_p << (k << 3));
                else        p_hi |= (last_p << ((k - 4u) << 3));
            }
            *(device uint4 *)&entries[64u + out_idx] = uint4(tid | (mask << 16) | (cnt << 24), p_lo, p_hi, 0u);
        }
    }
}

// Bucket A (cnt == 1 or 2): IQ4_XS Gate+Up+SwiGLU with shared-X NR=2 & pair_lut[256].
// Launch: gridTG = (64, 8 * B, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_iq4_xs_b8_c12(
    device const block_iq4_xs       *W_gate   [[buffer(0)]],
    device const block_iq4_xs       *W_up     [[buffer(1)]],
    device const float              *X        [[buffer(2)]], // [B, 2048]
    device const moe_b8::DedupEntry *entries  [[buffer(3)]], // [0..63]
    device const uint               *uniq_cnt [[buffer(4)]], // &cnts[0]
    device float                    *h_out    [[buffer(5)]], // [B, 8, 512]
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    ushort simd_gid                           [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]])
{
    uint u = tg_id.y;
    if (u >= uniq_cnt[0]) return;

    threadgroup half2 pair_lut[256];
    pair_lut[tid]        = half2(half(kvalues_iq4nl_f[tid & 15u]), half(kvalues_iq4nl_f[tid >> 4]));
    pair_lut[tid + 128u] = half2(half(kvalues_iq4nl_f[(tid + 128u) & 15u]), half(kvalues_iq4nl_f[(tid + 128u) >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    uint2 raw = *(device const uint2 *)&entries[u];
    uint eid  = raw.x & 0xFFFFu;
    uint cnt  = (raw.x >> 24) & 0xFFu;
    uint p0   = raw.y & 0xFFu;
    uint row0 = (tg_id.x * 4u + uint(simd_gid)) * 2u;
    ulong exp_base = ulong(eid) * 4096ul + ulong(row0) * 8ul;
    device const block_iq4_xs *wg0 = W_gate + exp_base;
    device const block_iq4_xs *wu0 = W_up   + exp_base;

    uint ix = lane >> 4, it = lane & 15u, sb = it >> 1, il = it & 1u;
    uint sb_sh4 = sb << 2, sb_sh2 = 12u + (sb << 1), q_off = 16u * sb + 8u * il;
    uint y_sub = sb * 32u + il * 8u;
    device const float *xa = X + ulong(p0 >> 3) * 2048u + y_sub;

    if (cnt == 1u) {
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint ibl = ix; ibl < 8u; ibl += 2u) {
            device const float4 *y4 = (device const float4 *)(xa + ibl * 256u);
            float4 y0 = y4[0], y2 = y4[1], y1 = y4[4], y3 = y4[5];
            #define B8_IQ4_C1(B_REF, ACC) { \
                uint2 hdr = *(device const uint2 *)&(B_REF); \
                uint2 qv  = *(device const uint2 *)((B_REF).qs + q_off); \
                uint qa = qv.x, qb = qv.y; \
                float sc = float(as_type<half2>(hdr.x).x) * float(int(((hdr.y >> sb_sh4) & 15u) | ((hdr.x >> sb_sh2) & 48u)) - 32); \
                half2 a0 = *(threadgroup const half2 *)(plut_b + ((qa & 0xFFu) << 2)); \
                half2 a1 = *(threadgroup const half2 *)(plut_b + ((qa >> 6) & 0x3FCu)); \
                half2 a2 = *(threadgroup const half2 *)(plut_b + ((qa >> 14) & 0x3FCu)); \
                half2 a3 = *(threadgroup const half2 *)(plut_b + ((qa >> 22) & 0x3FCu)); \
                float4 s = fma(y1, float4(a0.y, a1.y, a2.y, a3.y), y0 * float4(a0.x, a1.x, a2.x, a3.x)); \
                a0 = *(threadgroup const half2 *)(plut_b + ((qb & 0xFFu) << 2)); \
                a1 = *(threadgroup const half2 *)(plut_b + ((qb >> 6) & 0x3FCu)); \
                a2 = *(threadgroup const half2 *)(plut_b + ((qb >> 14) & 0x3FCu)); \
                a3 = *(threadgroup const half2 *)(plut_b + ((qb >> 22) & 0x3FCu)); \
                s = fma(y3, float4(a0.y, a1.y, a2.y, a3.y), fma(y2, float4(a0.x, a1.x, a2.x, a3.x), s)); \
                ACC = fma(sc, (s.x + s.y) + (s.z + s.w), ACC); \
            }
            B8_IQ4_C1(wg0[ibl],      g0) B8_IQ4_C1(wu0[ibl],      u0)
            B8_IQ4_C1(wg0[ibl + 8u], g1) B8_IQ4_C1(wu0[ibl + 8u], u1)
            #undef B8_IQ4_C1
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
        if (lane == 0u) {
            device float *ho = h_out + ulong(p0) * 512ul + row0;
            ho[0] = silu_f(g0) * u0;
            ho[1] = silu_f(g1) * u1;
        }
        return;
    }

    uint p1 = (raw.y >> 8) & 0xFFu;
    device const float *xb = X + ulong(p1 >> 3) * 2048u + y_sub;
    float g0a = 0.0f, g0b = 0.0f, u0a = 0.0f, u0b = 0.0f;
    float g1a = 0.0f, g1b = 0.0f, u1a = 0.0f, u1b = 0.0f;
    for (uint ibl = ix; ibl < 8u; ibl += 2u) {
        device const float4 *ya = (device const float4 *)(xa + ibl * 256u);
        device const float4 *yb = (device const float4 *)(xb + ibl * 256u);
        half4 ya0 = half4(ya[0]), ya2 = half4(ya[1]), ya1 = half4(ya[4]), ya3 = half4(ya[5]);
        half4 yb0 = half4(yb[0]), yb2 = half4(yb[1]), yb1 = half4(yb[4]), yb3 = half4(yb[5]);
        #define B8_IQ4_C2(B_REF, AA, AB) { \
            uint2 hdr = *(device const uint2 *)&(B_REF); \
            uint2 qv  = *(device const uint2 *)((B_REF).qs + q_off); \
            uint qa = qv.x, qb = qv.y; \
            float sc = float(as_type<half2>(hdr.x).x) * float(int(((hdr.y >> sb_sh4) & 15u) | ((hdr.x >> sb_sh2) & 48u)) - 32); \
            half2 a0 = *(threadgroup const half2 *)(plut_b + ((qa & 0xFFu) << 2)); \
            half2 a1 = *(threadgroup const half2 *)(plut_b + ((qa >> 6) & 0x3FCu)); \
            half2 a2 = *(threadgroup const half2 *)(plut_b + ((qa >> 14) & 0x3FCu)); \
            half2 a3 = *(threadgroup const half2 *)(plut_b + ((qa >> 22) & 0x3FCu)); \
            float4 wl = float4(a0.x, a1.x, a2.x, a3.x), wh = float4(a0.y, a1.y, a2.y, a3.y); \
            float4 sa  = fma(float4(ya1), wh, float4(ya0) * wl); \
            float4 sbv = fma(float4(yb1), wh, float4(yb0) * wl); \
            a0 = *(threadgroup const half2 *)(plut_b + ((qb & 0xFFu) << 2)); \
            a1 = *(threadgroup const half2 *)(plut_b + ((qb >> 6) & 0x3FCu)); \
            a2 = *(threadgroup const half2 *)(plut_b + ((qb >> 14) & 0x3FCu)); \
            a3 = *(threadgroup const half2 *)(plut_b + ((qb >> 22) & 0x3FCu)); \
            wl = float4(a0.x, a1.x, a2.x, a3.x); wh = float4(a0.y, a1.y, a2.y, a3.y); \
            sa  = fma(float4(ya3), wh, fma(float4(ya2), wl, sa)); \
            sbv = fma(float4(yb3), wh, fma(float4(yb2), wl, sbv)); \
            AA = fma(sc, (sa.x + sa.y) + (sa.z + sa.w), AA); \
            AB = fma(sc, (sbv.x + sbv.y) + (sbv.z + sbv.w), AB); \
        }
        B8_IQ4_C2(wg0[ibl],      g0a, g0b) B8_IQ4_C2(wu0[ibl],      u0a, u0b)
        B8_IQ4_C2(wg0[ibl + 8u], g1a, g1b) B8_IQ4_C2(wu0[ibl + 8u], u1a, u1b)
        #undef B8_IQ4_C2
    }
    g0a = simd_sum(g0a); g0b = simd_sum(g0b); u0a = simd_sum(u0a); u0b = simd_sum(u0b);
    g1a = simd_sum(g1a); g1b = simd_sum(g1b); u1a = simd_sum(u1a); u1b = simd_sum(u1b);
    if (lane == 0u) {
        h_out[ulong(p0) * 512ul + row0]      = silu_f(g0a) * u0a;
        h_out[ulong(p1) * 512ul + row0]      = silu_f(g0b) * u0b;
        h_out[ulong(p0) * 512ul + row0 + 1u] = silu_f(g1a) * u1a;
        h_out[ulong(p1) * 512ul + row0 + 1u] = silu_f(g1b) * u1b;
    }
}

// Bucket B (cnt >= 3): Register-Direct sgmatrix IQ4_XS Gate+Up+SwiGLU (KS=4, BM=8, maxTG=1024).
// Launch: gridTG = (64, (8 * B) / 3, 1), tg = (128, 1, 1)
kernel void moe_gate_up_swiglu_iq4_xs_b8_sgmat(
    device const block_iq4_xs       *W_gate   [[buffer(0)]],
    device const block_iq4_xs       *W_up     [[buffer(1)]],
    device const float              *X        [[buffer(2)]], // [B, 2048]
    device const moe_b8::DedupEntry *entries  [[buffer(3)]], // &entries[64]
    device const uint               *uniq_cnt [[buffer(4)]], // &cnts[1]
    device float                    *h_out    [[buffer(5)]], // [B, 8, 512]
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    ushort simd_gid                           [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]])
{
    uint u = tg_id.y;
    if (u >= uniq_cnt[0]) return;

    threadgroup half2  pair_lut[256];
    threadgroup float2 sh[4][2][32];
    pair_lut[tid]        = half2(half(kvalues_iq4nl_f[tid & 15u]), half(kvalues_iq4nl_f[tid >> 4]));
    pair_lut[tid + 128u] = half2(half(kvalues_iq4nl_f[(tid + 128u) & 15u]), half(kvalues_iq4nl_f[(tid + 128u) >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint eid, cnt, p0, p1;
    moe_b8::decode_entry_pairs(*(device const uint4 *)&entries[u], l.fn, eid, cnt, p0, p1);

    uint row = tg_id.x * 8u + l.fm;
    ulong woff = ulong(eid) * 4096ul + ulong(row) * 8ul;
    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *xt0 = X + ulong(p0 >> 3) * 2048u + k_lane_base;
    device const float *xt1 = X + ulong(p1 >> 3) * 2048u + k_lane_base;

    float2 accG = float2(0.0f), accU = float2(0.0f);
    for (uint ib = simd_gid; ib < 8u; ib += 4u) {
        device const block_iq4_xs &bg = W_gate[woff + ib], &bu = W_up[woff + ib];
        uint2 hg = *(device const uint2 *)&bg, hu = *(device const uint2 *)&bu;
        float dg = float(as_type<half2>(hg.x).x), du = float(as_type<half2>(hu.x).x);
        uint ib_off = ib << 8;
        #pragma unroll
        for (uint sb = 0u; sb < 8u; ++sb) {
            uint xoff = ib_off + (sb << 5);
            half4 x0 = half4(*(device const float4 *)(xt0 + xoff));
            half4 x1 = half4(*(device const float4 *)(xt1 + xoff));
            half2 b0 = half2(x0.x, x1.x), b1 = half2(x0.y, x1.y), b2 = half2(x0.z, x1.z), b3 = half2(x0.w, x1.w);
            int lsg = int(((hg.y >> (sb << 2)) & 15u) | ((hg.x >> (12u + (sb << 1))) & 48u)) - 32;
            int lsu = int(((hu.y >> (sb << 2)) & 15u) | ((hu.x >> (12u + (sb << 1))) & 48u)) - 32;
            uint qvg = ((device const uint *)(bg.qs + (sb << 4)))[c];
            uint qvu = ((device const uint *)(bu.qs + (sb << 4)))[c];
            float2 bg_a = float2(0.0f), bu_a = float2(0.0f);
            sgmatrix::mma_acc(bg_a, *(threadgroup const half2 *)(plut_b + ((qvg & 0xFFu) << 2)), b0);
            sgmatrix::mma_acc(bu_a, *(threadgroup const half2 *)(plut_b + ((qvu & 0xFFu) << 2)), b0);
            sgmatrix::mma_acc(bg_a, *(threadgroup const half2 *)(plut_b + ((qvg >>  6) & 0x3FCu)), b1);
            sgmatrix::mma_acc(bu_a, *(threadgroup const half2 *)(plut_b + ((qvu >>  6) & 0x3FCu)), b1);
            sgmatrix::mma_acc(bg_a, *(threadgroup const half2 *)(plut_b + ((qvg >> 14) & 0x3FCu)), b2);
            sgmatrix::mma_acc(bu_a, *(threadgroup const half2 *)(plut_b + ((qvu >> 14) & 0x3FCu)), b2);
            sgmatrix::mma_acc(bg_a, *(threadgroup const half2 *)(plut_b + ((qvg >> 22) & 0x3FCu)), b3);
            sgmatrix::mma_acc(bu_a, *(threadgroup const half2 *)(plut_b + ((qvu >> 22) & 0x3FCu)), b3);
            accG = fma(bg_a, dg * float(lsg), accG);
            accU = fma(bu_a, du * float(lsu), accU);
        }
    }

    sh[simd_gid][0][lane] = accG;
    sh[simd_gid][1][lane] = accU;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float2 tg = (sh[0][0][lane] + sh[1][0][lane]) + (sh[2][0][lane] + sh[3][0][lane]);
        float2 tu = (sh[0][1][lane] + sh[1][1][lane]) + (sh[2][1][lane] + sh[3][1][lane]);
        if (l.fn < cnt)      h_out[ulong(p0) * 512ul + row] = silu_f(tg.x) * tu.x;
        if (l.fn + 1u < cnt) h_out[ulong(p1) * 512ul + row] = silu_f(tg.y) * tu.y;
    }
}

// Bucket A (cnt == 1 or 2): Q4_K Down (BM=32, tg=64, 4 KiB FP32 TG SRAM for shared x, bit-exact FP32 acc).
// Launch: gridTG = (64, 8 * B, 1), tg = (64, 1, 1)
kernel void moe_down_q4_k_b8_c12(
    device const block_q4_K         *W_down   [[buffer(0)]],
    device const float              *h_in     [[buffer(1)]], // [B, 8, 512]
    device const moe_b8::DedupEntry *entries  [[buffer(2)]], // [0..63]
    device const uint               *uniq_cnt [[buffer(3)]], // &cnts[0]
    device float                    *h_down   [[buffer(4)]], // [B, 8, 2048]
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    ushort simd_gid                           [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]])
{
    uint u = tg_id.y;
    if (u >= uniq_cnt[0]) return;

    uint2 raw = *(device const uint2 *)&entries[u];
    uint eid = raw.x & 0xFFFFu;
    uint cnt = (raw.x >> 24) & 0xFFu;
    uint p0  = raw.y & 0xFFu;
    uint p1  = (raw.y >> 8) & 0xFFu;

    // Cooperative load of h_in[p0] (and h_in[p1] if cnt==2) into TG SRAM:
    // 8x fewer h_in loads and prevents LLVM LICM from hoisting 32 float4s into registers!
    threadgroup float4 sh_y[2][128];
    uint tid = uint(simd_gid) * 32u + uint(lane);
    device const float4 *src0 = (device const float4 *)(h_in + ulong(p0) * 512ul);
    sh_y[0][tid]       = src0[tid];
    sh_y[0][tid + 64u] = src0[tid + 64u];
    if (cnt >= 2u) {
        device const float4 *src1 = (device const float4 *)(h_in + ulong(p1) * 512ul);
        sh_y[1][tid]       = src1[tid];
        sh_y[1][tid + 64u] = src1[tid + 64u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint ib = lane & 1u, iq = (lane >> 1) & 1u, ir = (lane >> 2) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh_iq = iq << 4;
    uint y_base4 = (ib * 256u + y_offset) >> 2;
    threadgroup const float4 *ya = &sh_y[0][y_base4];
    uint base_row = tg_id.x * 32u + uint(simd_gid) * 16u + (uint(lane) >> 3);

    #define B8_Q4K_DOT(YP, YOFF, Q, SC, MC, VOUT) { \
        float4 y = (YP)[(YOFF)+0]; float4 sm = y; float4 a = y * float4(as_type<uchar4>((Q).x & 0x0F0F0F0Fu)); \
        y = (YP)[(YOFF)+1]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).y & 0x0F0F0F0Fu)), a); \
        y = (YP)[(YOFF)+2]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).z & 0x0F0F0F0Fu)), a); \
        y = (YP)[(YOFF)+3]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).w & 0x0F0F0F0Fu)), a); \
        VOUT = fma(d * float((SC) & 0xFFu), (a.x+a.y)+(a.z+a.w), fma(ndm * float((MC) & 0xFFu), (sm.x+sm.y)+(sm.z+sm.w), VOUT)); \
        y = (YP)[(YOFF)+8]; sm = y; a = y * float4(as_type<uchar4>((Q).x & 0xF0F0F0F0u)); \
        y = (YP)[(YOFF)+9]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).y & 0xF0F0F0F0u)), a); \
        y = (YP)[(YOFF)+10]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).z & 0xF0F0F0F0u)), a); \
        y = (YP)[(YOFF)+11]; sm += y; a = fma(y, float4(as_type<uchar4>((Q).w & 0xF0F0F0F0u)), a); \
        VOUT = fma(d * 0.0625f * float((SC) >> 8), (a.x+a.y)+(a.z+a.w), fma(ndm * float((MC) >> 8), (sm.x+sm.y)+(sm.z+sm.w), VOUT)); \
    }

    if (cnt == 1u) {
        #pragma clang loop unroll(disable)
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint row = base_row + rr * 4u;
            device const block_q4_K &b = W_down[ulong(eid) * 4096ul + ulong(row) * 2ul + ib];
            uint4 hdr = *(device const uint4 *)&b;
            half2 dm = as_type<half2>(hdr.x);
            float d = float(dm.x), ndm = -float(dm.y);
            ushort a0_s = ushort(hdr.y >> sh_iq), a2_s = ushort(hdr.z >> sh_iq), a4_s = ushort(hdr.w >> sh_iq);
            ushort sc0 = a0_s & kmask1, sc1 = a2_s & kmask1;
            ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2);
            ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2);
            float val = 0.0f;
            { uint4 q1 = *(device const uint4 *)(b.qs + q_offset);       B8_Q4K_DOT(ya,  0u, q1, sc0, sc1, val) }
            { uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); B8_Q4K_DOT(ya, 32u, q2, sc2, sc3, val) }
            val += simd_shuffle_xor(val, 1);
            val += simd_shuffle_xor(val, 2);
            val += simd_shuffle_xor(val, 4);
            if ((lane & 7u) == 0u) h_down[ulong(p0) * 2048ul + row] = val;
        }
        return;
    }

    threadgroup const float4 *yb = &sh_y[1][y_base4];
    #define B8_Q4K_DOT2(YOFF, Q, SC, MC) { \
        float4 w = float4(as_type<uchar4>((Q).x & 0x0F0F0F0Fu)); \
        float4 y0 = ya[(YOFF)+0], y1 = yb[(YOFF)+0]; float4 s0 = y0, a0 = y0 * w, s1 = y1, a1 = y1 * w; \
        w = float4(as_type<uchar4>((Q).y & 0x0F0F0F0Fu)); \
        y0 = ya[(YOFF)+1]; y1 = yb[(YOFF)+1]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        w = float4(as_type<uchar4>((Q).z & 0x0F0F0F0Fu)); \
        y0 = ya[(YOFF)+2]; y1 = yb[(YOFF)+2]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        w = float4(as_type<uchar4>((Q).w & 0x0F0F0F0Fu)); \
        y0 = ya[(YOFF)+3]; y1 = yb[(YOFF)+3]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        float ds = d * float((SC) & 0xFFu), dm_ = ndm * float((MC) & 0xFFu); \
        v0 = fma(ds, (a0.x+a0.y)+(a0.z+a0.w), fma(dm_, (s0.x+s0.y)+(s0.z+s0.w), v0)); \
        v1 = fma(ds, (a1.x+a1.y)+(a1.z+a1.w), fma(dm_, (s1.x+s1.y)+(s1.z+s1.w), v1)); \
        w = float4(as_type<uchar4>((Q).x & 0xF0F0F0F0u)); \
        y0 = ya[(YOFF)+8]; y1 = yb[(YOFF)+8]; s0 = y0; a0 = y0 * w; s1 = y1; a1 = y1 * w; \
        w = float4(as_type<uchar4>((Q).y & 0xF0F0F0F0u)); \
        y0 = ya[(YOFF)+9]; y1 = yb[(YOFF)+9]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        w = float4(as_type<uchar4>((Q).z & 0xF0F0F0F0u)); \
        y0 = ya[(YOFF)+10]; y1 = yb[(YOFF)+10]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        w = float4(as_type<uchar4>((Q).w & 0xF0F0F0F0u)); \
        y0 = ya[(YOFF)+11]; y1 = yb[(YOFF)+11]; s0 += y0; a0 = fma(y0, w, a0); s1 += y1; a1 = fma(y1, w, a1); \
        ds = d * 0.0625f * float((SC) >> 8); dm_ = ndm * float((MC) >> 8); \
        v0 = fma(ds, (a0.x+a0.y)+(a0.z+a0.w), fma(dm_, (s0.x+s0.y)+(s0.z+s0.w), v0)); \
        v1 = fma(ds, (a1.x+a1.y)+(a1.z+a1.w), fma(dm_, (s1.x+s1.y)+(s1.z+s1.w), v1)); \
    }
    #pragma clang loop unroll(disable)
    for (uint rr = 0u; rr < 4u; ++rr) {
        uint row = base_row + rr * 4u;
        device const block_q4_K &b = W_down[ulong(eid) * 4096ul + ulong(row) * 2ul + ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        float d = float(dm.x), ndm = -float(dm.y);
        ushort a0_s = ushort(hdr.y >> sh_iq), a2_s = ushort(hdr.z >> sh_iq), a4_s = ushort(hdr.w >> sh_iq);
        ushort sc0 = a0_s & kmask1, sc1 = a2_s & kmask1;
        ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2);
        ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2);
        float v0 = 0.0f, v1 = 0.0f;
        { uint4 q1 = *(device const uint4 *)(b.qs + q_offset);       B8_Q4K_DOT2( 0u, q1, sc0, sc1) }
        { uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); B8_Q4K_DOT2(32u, q2, sc2, sc3) }
        float2 v = float2(v0, v1);
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if ((lane & 7u) == 0u) {
            h_down[ulong(p0) * 2048ul + row] = v.x;
            h_down[ulong(p1) * 2048ul + row] = v.y;
        }
    }
    #undef B8_Q4K_DOT2
    #undef B8_Q4K_DOT
}

// Bucket B (cnt >= 3): Register-Direct sgmatrix Q4_K Down (BM=64, 2x8, maxTG=832, 0 B TG SRAM).
// Launch: gridTG = (32, (8 * B) / 3, 1), tg = (128, 1, 1)
kernel void moe_down_q4_k_b8_sgmat(
    device const block_q4_K         *W_down   [[buffer(0)]],
    device const float              *h_in     [[buffer(1)]], // [B, 8, 512]
    device const moe_b8::DedupEntry *entries  [[buffer(2)]], // &entries[64]
    device const uint               *uniq_cnt [[buffer(3)]], // &cnts[1]
    device float                    *h_down   [[buffer(4)]], // [B, 8, 2048]
    uint2 tg_id                               [[threadgroup_position_in_grid]],
    ushort simd_gid                           [[simdgroup_index_in_threadgroup]],
    ushort lane                               [[thread_index_in_simdgroup]])
{
    uint u = tg_id.y;
    if (u >= uniq_cnt[0]) return;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint c = l.fn >> 1;
    uint eid, cnt, p0, p1;
    moe_b8::decode_entry_pairs(*(device const uint4 *)&entries[u], l.fn, eid, cnt, p0, p1);

    uint ra = tg_id.x * 64u + uint(simd_gid) * 16u + l.fm;
    uint rb = ra + 8u;
    device const block_q4_K *wa = W_down + ulong(eid) * 4096ul + ulong(ra) * 2ul;
    device const block_q4_K *wb = wa + 16ul;
    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    device const float *ht0 = h_in + ulong(p0) * 512u + k_lane_base;
    device const float *ht1 = h_in + ulong(p1) * 512u + k_lane_base;

    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    std_dec::q4_k_mma_blk_2x8(wa[0], true, wb[0], true, ht0, ht1,   0u, c, acc0, acc1);
    std_dec::q4_k_mma_blk_2x8(wa[1], true, wb[1], true, ht0, ht1, 256u, c, acc0, acc1);
    if (l.fn < cnt) {
        h_down[ulong(p0) * 2048ul + ra] = acc0.x;
        h_down[ulong(p0) * 2048ul + rb] = acc1.x;
    }
    if (l.fn + 1u < cnt) {
        h_down[ulong(p1) * 2048ul + ra] = acc0.y;
        h_down[ulong(p1) * 2048ul + rb] = acc1.y;
    }
}
