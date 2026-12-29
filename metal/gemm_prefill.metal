// gemm_prefill.metal — Apple7/8 sgmatrix Register-Direct Splash BM=32, BN=64 Prefill GEMMs
//   (Q5_K, Q8_0, Q6_K, BF16, F32; 0 MiB extra RAM; shared sgmatrix::* helpers)
//
// Sprint U (Apple8 M2 Max hardware-truth verified):
//   - Apple8 FP16xFP16->FP16 MMA peaks at the SAME 13.6 TFLOPS as FP16xFP16->FP32 (not 27.2 TF),
//     while dual half+float accumulators drop occupancy (-3..-9% slower) and fail +/-30..100
//     outlier cancellation (max_rel 0.12..44.8). All kernels therefore retain exact FP32 acc.
//   - Zero-RAM Apple8 wins applied in place (bit-exact FP32 parity, cos_sim = 1.0000000):
//       * Coalesced float4 epilogue stores via TG stage (eliminates uncoalesced scalar scatter)
//       * Branchless valid_r masking + precomputed 32-bit X base offsets
//       * Q5_K split-pass sub=0..3/4..7 + AGX magic-bias 5-bit half2 unpack (+6.9%)
//       * Q8_0 packed_char4 (2-byte safe) + swap_xy (dims.w bit 1) for M<512 (+8.1% / +18.7% hc_down)
//       * Q6_K non-unrolled 6-TG/core loop + AGX magic-bias 6-bit half2 unpack (+5.9..6.9%)
//       * BF16 & F32 branchless select + coalesced float4 store + swap_xy (+6.0..67.3%)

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

namespace sgmatrix {
__attribute__((always_inline)) inline void splash_mma_4x2(
    thread float2 (&acc)[4][2],
    threadgroup const half *mine,
    half4 x00, half4 x01, half4 x10, half4 x11)
{
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
        half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
        half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
        half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
        half2 b0 = half2(x00[j], x01[j]);
        half2 b1 = half2(x10[j], x11[j]);
        mma_acc(acc[0][0], a0, b0); mma_acc(acc[0][1], a0, b1);
        mma_acc(acc[1][0], a1, b0); mma_acc(acc[1][1], a1, b1);
        mma_acc(acc[2][0], a2, b0); mma_acc(acc[2][1], a2, b1);
        mma_acc(acc[3][0], a3, b0); mma_acc(acc[3][1], a3, b1);
    }
}

// Coalesced float4 epilogue store reusing the 5,120 B TG stage buffer (32 tokens x 36 floats = 4,608 B/pass).
// When qsa_q_only == true (M = 4096), r0 is 32-aligned so r0..r0+31 never crosses a 256-elem head boundary;
// every lane in the tile maps contiguously to r0_dst = ((r0 & ~255u) << 1) | (r0 & 255u) with stride 8192.
inline void splash_store_bm32_bn64(
    threadgroup float *sh_y,
    device float      *Y,
    uint r0, uint t0, uint M, uint B,
    uint tid, ushort simd_gid, Lane l,
    thread float2 (&acc)[4][2],
    bool qsa_q_only = false)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint yt0 = tid >> 3, yd4 = tid & 7u;
    uint out_stride = qsa_q_only ? 8192u : M;
    uint r0_dst = qsa_q_only ? (((r0 & ~255u) << 1) | (r0 & 255u)) : r0;
    // float4 store requires both full 32-row tile in bounds AND 16-byte row stride alignment
    bool fast_f4 = (r0 + 32u <= M) && ((out_stride & 3u) == 0u);
    #pragma unroll
    for (uint ib_f = 0u; ib_f < 2u; ++ib_f) {
        uint slot_a = uint(simd_gid) * 8u + uint(l.fn);
        #pragma unroll
        for (uint im = 0u; im < 4u; ++im) {
            uint d_loc = im * 8u + uint(l.fm);
            sh_y[(slot_a + 0u) * 36u + d_loc] = acc[im][ib_f].x;
            sh_y[(slot_a + 1u) * 36u + d_loc] = acc[im][ib_f].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint slot = yt0 + pass * 16u;
            uint tok  = t0 + (slot >> 3) * 16u + ib_f * 8u + (slot & 7u);
            if (tok < B) {
                if (fast_f4) {
                    *(device float4 *)(Y + ulong(tok) * out_stride + r0_dst + yd4 * 4u) =
                        *(threadgroup const float4 *)(sh_y + slot * 36u + yd4 * 4u);
                } else {
                    uint base_c = r0 + yd4 * 4u;
                    float4 v = *(threadgroup const float4 *)(sh_y + slot * 36u + yd4 * 4u);
                    if (base_c + 0u < M) Y[ulong(tok) * out_stride + r0_dst + yd4 * 4u + 0u] = v.x;
                    if (base_c + 1u < M) Y[ulong(tok) * out_stride + r0_dst + yd4 * 4u + 1u] = v.y;
                    if (base_c + 2u < M) Y[ulong(tok) * out_stride + r0_dst + yd4 * 4u + 2u] = v.z;
                    if (base_c + 3u < M) Y[ulong(tok) * out_stride + r0_dst + yd4 * 4u + 3u] = v.w;
                }
            }
        }
        if (ib_f == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
} // namespace sgmatrix

// -----------------------------------------------------------------------------
// 1A. Zero-repack Splash BM=32, BN=64 Q5_K GEMM (tg=128, tgMem=5,120 B)
//     Split-pass sub=0..3 & 4..7 + magic-bias 5-bit half2 unpack + coalesced float4 store.
//     dims.w bit 1: swap_xy (grid = ((B+63)/64, (M+31)/32, 1) when set).
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1) [or swapped if dims.w&2], tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q5_k_splash_bm32(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, flags: bit1=swap_xy)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    bool swap_xy = (dims.w & 2u) != 0u;
    uint r0 = (swap_xy ? tg_id.y : tg_id.x) * 32u;
    uint t0 = (swap_xy ? tg_id.x : tg_id.y) * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    uint d_off = sr * SR_ST_STRIDE + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);
    uint x00_b = min(t0 + sg_b + 0u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x01_b = min(t0 + sg_b + 0u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;
    uint x10_b = min(t0 + sg_b + 8u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x11_b = min(t0 + sg_b + 8u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_K &b = W[ulong(r_clamped) * nb + ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = valid_r ? as_type<half2>(hdr.x) : half2(0.0h);
        uint qh_lo = *(device const uint *)(b.qh + 4u * c);
        uint qh_hi = *(device const uint *)(b.qh + 16u + 4u * c);

        // Pass 1: sub = 0..3 (only sc4/mn4 for first half live!)
        uint sc4 = hdr.y & 0x3F3F3F3Fu, mn4 = hdr.z & 0x3F3F3F3Fu;
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            threadgroup half *buf = stage[sub & 1u];
            threadgroup half *dst = buf + d_off;
            uint sh = sub * 8u;
            half ds  =  dm.x * half((sc4 >> sh) & 63u);
            half ndm = -dm.y * half((mn4 >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint ql_lo = *(device const uint *)(b.qs + pair * 32u + 4u * c);
            uint ql_hi = *(device const uint *)(b.qs + pair * 32u + 16u + 4u * c);
            if (hi) { ql_lo >>= 4; ql_hi >>= 4; }
            uint q_lo = (ql_lo & 0x0F0F0F0Fu) | (((qh_lo >> sub) & 0x01010101u) << 4);
            uint q_hi = (ql_hi & 0x0F0F0F0Fu) | (((qh_hi >> sub) & 0x01010101u) << 4);
            half2 l02 = fma(as_type<half2>((q_lo & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 l13 = fma(as_type<half2>(((q_lo >> 8) & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 h02 = fma(as_type<half2>((q_hi & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 h13 = fma(as_type<half2>(((q_hi >> 8) & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            *(threadgroup half2 *)(dst +  0u) = half2(l02.x, h02.x);
            *(threadgroup half2 *)(dst +  8u) = half2(l13.x, h13.x);
            *(threadgroup half2 *)(dst + 16u) = half2(l02.y, h02.y);
            *(threadgroup half2 *)(dst + 24u) = half2(l13.y, h13.y);
            uint k_off = (ib << 8) + (sub << 5);
            half4 x00 = half4(*(device const float4 *)(X + x00_b + k_off));
            half4 x01 = half4(*(device const float4 *)(X + x01_b + k_off));
            half4 x10 = half4(*(device const float4 *)(X + x10_b + k_off));
            half4 x11 = half4(*(device const float4 *)(X + x11_b + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
        }

        // Pass 2: sub = 4..7 (reuses sc4/mn4 registers!)
        sc4 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        mn4 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
        #pragma unroll
        for (uint s0 = 0u; s0 < 4u; ++s0) {
            uint sub = 4u + s0;
            threadgroup half *buf = stage[s0 & 1u];
            threadgroup half *dst = buf + d_off;
            uint sh = s0 * 8u;
            half ds  =  dm.x * half((sc4 >> sh) & 63u);
            half ndm = -dm.y * half((mn4 >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint ql_lo = *(device const uint *)(b.qs + pair * 32u + 4u * c);
            uint ql_hi = *(device const uint *)(b.qs + pair * 32u + 16u + 4u * c);
            if (hi) { ql_lo >>= 4; ql_hi >>= 4; }
            uint q_lo = (ql_lo & 0x0F0F0F0Fu) | (((qh_lo >> sub) & 0x01010101u) << 4);
            uint q_hi = (ql_hi & 0x0F0F0F0Fu) | (((qh_hi >> sub) & 0x01010101u) << 4);
            half2 l02 = fma(as_type<half2>((q_lo & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 l13 = fma(as_type<half2>(((q_lo >> 8) & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 h02 = fma(as_type<half2>((q_hi & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            half2 h13 = fma(as_type<half2>(((q_hi >> 8) & 0x001F001Fu) | 0x64006400u) - 1024.0h, ds, ndm);
            *(threadgroup half2 *)(dst +  0u) = half2(l02.x, h02.x);
            *(threadgroup half2 *)(dst +  8u) = half2(l13.x, h13.x);
            *(threadgroup half2 *)(dst + 16u) = half2(l02.y, h02.y);
            *(threadgroup half2 *)(dst + 24u) = half2(l13.y, h13.y);
            uint k_off = (ib << 8) + (sub << 5);
            half4 x00 = half4(*(device const float4 *)(X + x00_b + k_off));
            half4 x01 = half4(*(device const float4 *)(X + x01_b + k_off));
            half4 x10 = half4(*(device const float4 *)(X + x10_b + k_off));
            half4 x11 = half4(*(device const float4 *)(X + x11_b + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
        }
    }
    sgmatrix::splash_store_bm32_bn64((threadgroup float *)stage, Y, r0, t0, M, B, tid, simd_gid, l, acc, false);
}

// -----------------------------------------------------------------------------
// 1B. Zero-repack Splash BM=32, BN=64 Q8_0 GEMM (tg=128, tgMem=5,120 B -> 6 TGs/core!)
//     dims.w bit 0: qsa_q_only (M=4096 interleaved Q rows -> Q_full[t*8192 + (col>>8)*512 + (col&255)])
//     dims.w bit 1: swap_xy (grid = ((B+63)/64, (M+31)/32, 1) for M < 512 -> +18.7% on hc_down!)
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1) [or swapped if dims.w&2], tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q8_0_splash_bm32(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, flags: bit0=qsa_q_only, bit1=swap_xy)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    bool qsa_q_only = (dims.w & 1u) != 0u;
    bool swap_xy    = (dims.w & 2u) != 0u;
    uint r0 = (swap_xy ? tg_id.y : tg_id.x) * 32u;
    uint t0 = (swap_xy ? tg_id.x : tg_id.y) * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    uint src_r = qsa_q_only ? (((r_clamped & ~255u) << 1) | (r_clamped & 255u)) : r_clamped;
    device const block_q8_0 *wrow = W + ulong(src_r) * nb;
    uint d_off = sr * SR_ST_STRIDE + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);
    uint x00_b = min(t0 + sg_b + 0u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x01_b = min(t0 + sg_b + 0u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;
    uint x10_b = min(t0 + sg_b + 8u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x11_b = min(t0 + sg_b + 8u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + d_off;
        device const block_q8_0 &b = wrow[ib];
        half d = valid_r ? b.d : half(0.0h);
        // block_q8_0 is 34 bytes (2-byte aligned); packed_char4 avoids unaligned 4-byte UB
        char4 ql = char4(*(device const packed_char4 *)(b.qs + 4u * c));
        char4 qh = char4(*(device const packed_char4 *)(b.qs + 16u + 4u * c));
        half4 lo = half4(ql) * d;
        half4 hv = half4(qh) * d;
        *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
        *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
        *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
        *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);

        uint k_off = ib << 5;
        half4 x00 = half4(*(device const float4 *)(X + x00_b + k_off));
        half4 x01 = half4(*(device const float4 *)(X + x01_b + k_off));
        half4 x10 = half4(*(device const float4 *)(X + x10_b + k_off));
        half4 x11 = half4(*(device const float4 *)(X + x11_b + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
    }
    sgmatrix::splash_store_bm32_bn64((threadgroup float *)stage, Y, r0, t0, M, B, tid, simd_gid, l, acc, qsa_q_only);
}

// -----------------------------------------------------------------------------
// 1C. Zero-repack Splash BM=32, BN=64 Q6_K GEMM (tg=128, 6 TGs/core!)
//     Non-unrolled 8-sub loop keeps maxTG=768 (6 TGs/core) + magic-bias 6-bit unpack + coal float4 store.
//     dims.w bit 1: swap_xy.
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1) [or swapped if dims.w&2], tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_q6_k_splash_bm32(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, flags: bit1=swap_xy)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    bool swap_xy = (dims.w & 2u) != 0u;
    uint r0 = (swap_xy ? tg_id.y : tg_id.x) * 32u;
    uint t0 = (swap_xy ? tg_id.x : tg_id.y) * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    uint d_off = sr * SR_ST_STRIDE + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);
    uint x00_b = min(t0 + sg_b + 0u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x01_b = min(t0 + sg_b + 0u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;
    uint x10_b = min(t0 + sg_b + 8u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x11_b = min(t0 + sg_b + 8u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;

    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W[ulong(r_clamped) * nb + ib];
        half bd = valid_r ? b.d : half(0.0h);
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[sub & 1u];
            threadgroup half *dst = buf + d_off;
            uint half_i  = sub >> 2, q_idx = sub & 3u;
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
            half2 l02 = (as_type<half2>((w_lo & 0x003F003Fu) | 0x64006400u) - 1056.0h) * ds_lo;
            half2 l13 = (as_type<half2>(((w_lo >> 8) & 0x003F003Fu) | 0x64006400u) - 1056.0h) * ds_lo;
            half2 h02 = (as_type<half2>((w_hi & 0x003F003Fu) | 0x64006400u) - 1056.0h) * ds_hi;
            half2 h13 = (as_type<half2>(((w_hi >> 8) & 0x003F003Fu) | 0x64006400u) - 1056.0h) * ds_hi;
            *(threadgroup half2 *)(dst +  0u) = half2(l02.x, h02.x);
            *(threadgroup half2 *)(dst +  8u) = half2(l13.x, h13.x);
            *(threadgroup half2 *)(dst + 16u) = half2(l02.y, h02.y);
            *(threadgroup half2 *)(dst + 24u) = half2(l13.y, h13.y);

            uint k_off = (ib << 8) + (sub << 5);
            half4 x00 = half4(*(device const float4 *)(X + x00_b + k_off));
            half4 x01 = half4(*(device const float4 *)(X + x01_b + k_off));
            half4 x10 = half4(*(device const float4 *)(X + x10_b + k_off));
            half4 x11 = half4(*(device const float4 *)(X + x11_b + k_off));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
        }
    }
    sgmatrix::splash_store_bm32_bn64((threadgroup float *)stage, Y, r0, t0, M, B, tid, simd_gid, l, acc, false);
}

// -----------------------------------------------------------------------------
// 1D. Zero-repack Splash BM=32, BN=64 BF16 GEMM (hits ple_key, ple_value, 20x idx_q/k!)
//     Branchless valid_r select + 32-bit X offsets + coalesced float4 store + swap_xy (dims.w&2).
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1) [or swapped if dims.w&2], tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_bf16_splash_bm32(
    device const ushort *W    [[buffer(0)]],
    device const float  *X    [[buffer(1)]],
    device float        *Y    [[buffer(2)]],
    constant uint4      &dims [[buffer(3)]], // (K, M, B, flags: bit1=swap_xy)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    bool swap_xy = (dims.w & 2u) != 0u;
    uint r0 = (swap_xy ? tg_id.y : tg_id.x) * 32u;
    uint t0 = (swap_xy ? tg_id.x : tg_id.y) * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const ushort *wrow = W + ulong(r_clamped) * K;
    uint d_off = sr * SR_ST_STRIDE + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);
    uint x00_b = min(t0 + sg_b + 0u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x01_b = min(t0 + sg_b + 0u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;
    uint x10_b = min(t0 + sg_b + 8u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x11_b = min(t0 + sg_b + 8u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + d_off;
        uint k_base = ib << 5;
        ushort4 ulo = *(device const ushort4 *)(wrow + k_base + 4u * c);
        ushort4 uhi = *(device const ushort4 *)(wrow + k_base + 16u + 4u * c);
        half4 lo = valid_r
            ? half4(bf16_to_f32(ulo.x), bf16_to_f32(ulo.y), bf16_to_f32(ulo.z), bf16_to_f32(ulo.w))
            : half4(0.0h);
        half4 hv = valid_r
            ? half4(bf16_to_f32(uhi.x), bf16_to_f32(uhi.y), bf16_to_f32(uhi.z), bf16_to_f32(uhi.w))
            : half4(0.0h);
        *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
        *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
        *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
        *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);

        half4 x00 = half4(*(device const float4 *)(X + x00_b + k_base));
        half4 x01 = half4(*(device const float4 *)(X + x01_b + k_base));
        half4 x10 = half4(*(device const float4 *)(X + x10_b + k_base));
        half4 x11 = half4(*(device const float4 *)(X + x11_b + k_base));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
    }
    sgmatrix::splash_store_bm32_bn64((threadgroup float *)stage, Y, r0, t0, M, B, tid, simd_gid, l, acc, false);
}

// -----------------------------------------------------------------------------
// 1E. Zero-repack Splash BM=32, BN=64 F32 GEMM (hits 40x ffn_gate_inp [2048->256]!)
//     Branchless valid_r select + 32-bit X offsets + coalesced float4 store + swap_xy (dims.w&2).
//     Launch: gridTG = ((M+31)/32, (B+63)/64, 1) [or swapped if dims.w&2], tg = (128, 1, 1)
// -----------------------------------------------------------------------------
kernel void gemm_f32_splash_bm32(
    device const float *W     [[buffer(0)]],
    device const float *X     [[buffer(1)]],
    device float       *Y     [[buffer(2)]],
    constant uint4     &dims  [[buffer(3)]], // (K, M, B, flags: bit1=swap_xy)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * SR_ST_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    bool swap_xy = (dims.w & 2u) != 0u;
    uint r0 = (swap_xy ? tg_id.y : tg_id.x) * 32u;
    uint t0 = (swap_xy ? tg_id.x : tg_id.y) * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2, c = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const float *wrow = W + ulong(r_clamped) * K;
    uint d_off = sr * SR_ST_STRIDE + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);
    uint x00_b = min(t0 + sg_b + 0u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x01_b = min(t0 + sg_b + 0u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;
    uint x10_b = min(t0 + sg_b + 8u + uint(l.fn) + 0u, B - 1u) * K + k_lane_base;
    uint x11_b = min(t0 + sg_b + 8u + uint(l.fn) + 1u, B - 1u) * K + k_lane_base;

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + d_off;
        uint k_base = ib << 5;
        half4 lo = valid_r ? half4(*(device const float4 *)(wrow + k_base + 4u * c)) : half4(0.0h);
        half4 hv = valid_r ? half4(*(device const float4 *)(wrow + k_base + 16u + 4u * c)) : half4(0.0h);
        *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
        *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
        *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
        *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);

        half4 x00 = half4(*(device const float4 *)(X + x00_b + k_base));
        half4 x01 = half4(*(device const float4 *)(X + x01_b + k_base));
        half4 x10 = half4(*(device const float4 *)(X + x10_b + k_base));
        half4 x11 = half4(*(device const float4 *)(X + x11_b + k_base));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sgmatrix::splash_mma_4x2(acc, buf + m_off, x00, x01, x10, x11);
    }
    sgmatrix::splash_store_bm32_bn64((threadgroup float *)stage, Y, r0, t0, M, B, tid, simd_gid, l, acc, false);
}
