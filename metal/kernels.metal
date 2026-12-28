#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Malm Metal 3 Compute Kernels for Qwen4-35B-A3B (qwen4exp) on Apple M2 Max
// - Target: MTLGPUFamilyApple8 (38 cores, 32-wide SIMD, 32 KiB TG SRAM)
// - Avoids MSL `bfloat` (software-emulated on M2); unpacks BF16 via bit-shift.
// - Fixes llama.cpp's 50%-idle-lane bug on Q4_K K=512 using RG=2 (16 lanes/row).
// ============================================================================

constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// ============================================================================
// GGML Block Layouts (exact byte-packed structs)
// ============================================================================

struct block_q8_0 {
    half d;
    char qs[32];
};

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

struct block_q5_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qh[32];
    uchar qs[128];
};

struct block_q6_K {
    uchar ql[128];
    uchar qh[64];
    char  scales[16];
    half  d;
};

struct block_iq4_xs {
    half   d;
    ushort scales_h;
    uchar  scales_l[4];
    uchar  qs[128];
};

inline void get_scale_min_k4(uint j, thread const uchar *q, thread uchar &d_out, thread uchar &m_out) {
    if (j < 4) {
        d_out = q[j] & 63;
        m_out = q[j + 4] & 63;
    } else {
        d_out = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m_out = (q[j + 4] >> 4)  | ((q[j] >> 6) << 4);
    }
}

// Fast direct scale/min read from device memory (2-3 bytes instead of copying 12-byte stack array!)
inline void get_scale_min_k4_dev(uint j, device const uchar *q, thread uchar &d_out, thread uchar &m_out) {
    if (j < 4) {
        d_out = q[j] & 63u;
        m_out = q[j + 4] & 63u;
    } else {
        uchar qhi = q[j + 4];
        d_out = (qhi & 0xFu) | ((q[j - 4] >> 6) << 4);
        m_out = (qhi >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// ============================================================================
// 1. Token Embedding Lookup (Q5_K, [2048, vocab]) -> 4-Stream Residual [8192]
// ============================================================================

kernel void embed_q5_k_4stream(
    device const block_q5_K *embd [[buffer(0)]],
    device float            *R    [[buffer(1)]],
    constant uint           &tok  [[buffer(2)]],
    constant uint           &dim  [[buffer(3)]],
    uint tid                      [[thread_position_in_grid]])
{
    if (tid >= dim) return;
    uint nb_per_row = dim / 256;
    uint blk_idx = tid / 256;
    uint in_blk  = tid & 255;

    device const block_q5_K &b = embd[tok * nb_per_row + blk_idx];
    float d = float(b.d);
    float dmin = float(b.dmin);

    uchar scales[12];
    for (uint i = 0; i < 12; ++i) scales[i] = b.scales[i];

    uint pair = in_blk / 64;          // 0..3
    uint sub  = (in_blk & 63) / 32;   // 0 or 1
    uint l    = in_blk & 31;          // 0..31
    uint is   = pair * 2 + sub;

    uchar sc, mn;
    get_scale_min_k4(is, scales, sc, mn);

    uchar ql_byte = b.qs[pair * 32 + l];
    uchar qh_byte = b.qh[l];
    uint  q_low   = (sub == 0) ? (ql_byte & 0xFu) : (ql_byte >> 4);
    uint  qh_bit  = (qh_byte >> (pair * 2 + sub)) & 1u;
    float val     = (d * float(sc)) * float(q_low + (qh_bit << 4)) - (dmin * float(mn));

    // Broadcast identically to all 4 hyper-connection residual streams
    R[tid]            = val;
    R[tid + dim]      = val;
    R[tid + dim * 2]  = val;
    R[tid + dim * 3]  = val;
}

// ============================================================================
// 2. Quantized Matrix-Vector Multiply Kernels: y[M] = W[M, K] @ x[K]
//    Each SIMDgroup (32 threads) computes 1 output row (or 2 rows for Q4_K K=512).
//    Launch: grid = (32 * n_groups, 1, 1), tg = (128, 1, 1) -> 4 SIMDgroups/TG.
// ============================================================================

// --- F32 GEMV (NSG=2 -> 2 rows/TG for higher 38-core occupancy on small M=256 routers!) ---
// Launch: gridTG = ((M + 1) / 2, 1, 1), tg = (64, 1, 1)
kernel void gemv_f32(
    device const float *W [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float       *y [[buffer(2)]],
    constant uint2     &dims [[buffer(3)]], // (K, M)
    uint tg_id         [[threadgroup_position_in_grid]],
    uint simd_gid      [[simdgroup_index_in_threadgroup]],
    uint lane          [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 2u + simd_gid;
    uint K = dims.x, M = dims.y;
    if (row >= M) return;

    device const float4 *w4 = (device const float4 *)(W + row * K);
    device const float4 *x4 = (device const float4 *)x;
    uint k4 = K >> 2;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(w4[i], x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// --- BF16 GEMV (manual shift unpack — avoids M2 software bfloat) ---
kernel void gemv_bf16(
    device const ushort *W [[buffer(0)]],
    device const float  *x [[buffer(1)]],
    device float        *y [[buffer(2)]],
    constant uint2      &dims [[buffer(3)]], // (K, M)
    uint tg_id          [[threadgroup_position_in_grid]],
    uint simd_gid       [[simdgroup_index_in_threadgroup]],
    uint lane           [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 4 + simd_gid;
    uint K = dims.x, M = dims.y;
    if (row >= M) return;

    device const ushort4 *w4 = (device const ushort4 *)(W + row * K);
    device const float4  *x4 = (device const float4 *)x;
    uint k4 = K / 4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32) {
        ushort4 u = w4[i];
        float4 wf = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
        acc += dot(wf, x4[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0) y[row] = acc;
}

// --- Q8_0 GEMV (NR=4 rows per SIMDgroup, packed_char4 + float4 x reuse!) ---
// Launch: gridTG = ((M + 15) / 16, 1, 1), tg = (128, 1, 1) -> 4 SIMDgroups * 4 rows = 16 rows/TG
kernel void gemv_q8_0(
    device const block_q8_0 *W [[buffer(0)]],
    device const float      *x [[buffer(1)]],
    device float            *y [[buffer(2)]],
    constant uint2          &dims [[buffer(3)]], // (K, M)
    uint tg_id              [[threadgroup_position_in_grid]],
    uint simd_gid           [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 4u + simd_gid) * 4u;
    uint K = dims.x, M = dims.y;
    if (row0 >= M) return;

    uint nb = K >> 5; // K / 32
    uint r1 = min(row0 + 1u, M - 1u);
    uint r2 = min(row0 + 2u, M - 1u);
    uint r3 = min(row0 + 3u, M - 1u);

    device const block_q8_0 *w0 = W + row0 * nb;
    device const block_q8_0 *w1 = W + r1 * nb;
    device const block_q8_0 *w2 = W + r2 * nb;
    device const block_q8_0 *w3 = W + r3 * nb;

    // 4 lanes per block (8 elems/lane) -> 8 blocks in flight per SIMDgroup
    uint b_lane = lane >> 2;         // 0..7
    uint sub    = (lane & 3u) << 3;  // 0, 8, 16, 24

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
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (lane == 0) {
        y[row0] = acc0;
        if (row0 + 1u < M) y[row0 + 1u] = acc1;
        if (row0 + 2u < M) y[row0 + 2u] = acc2;
        if (row0 + 3u < M) y[row0 + 3u] = acc3;
    }
}

// --- Q8_0 GEMV Small-M (NR=2, NSG=2 -> 4 rows/TG, saturates all 38 cores for M=256..4096!) ---
// Launch: gridTG = ((M + 3) / 4, 1, 1), tg = (64, 1, 1)
kernel void gemv_q8_0_small(
    device const block_q8_0 *W [[buffer(0)]],
    device const float      *x [[buffer(1)]],
    device float            *y [[buffer(2)]],
    constant uint2          &dims [[buffer(3)]], // (K, M)
    uint tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 2u + simd_gid) * 2u;
    uint K = dims.x, M = dims.y;
    if (row0 >= M) return;

    uint nb = K >> 5;
    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q8_0 *w0 = W + row0 * nb;
    device const block_q8_0 *w1 = W + r1 * nb;

    uint b_lane = lane >> 2;        // 0..7
    uint sub    = (lane & 3u) << 3; // 0, 8, 16, 24

    float acc0 = 0.0f, acc1 = 0.0f;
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
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (row0 + 1u < M) y[row0 + 1u] = acc1;
    }
}

// --- Q4_K GEMV (FMA-rearranged, uint4 header, shiftless high-nibble 0xF0 + 0.0625f, NR=2, NSG=2) ---
// Launch: gridTG = ((M + 3) / 4, 1, 1), tg = (64, 1, 1)
kernel void gemv_q4_k(
    device const block_q4_K *W [[buffer(0)]],
    device const float      *x [[buffer(1)]],
    device float            *y [[buffer(2)]],
    constant uint2          &dims [[buffer(3)]], // (K, M)
    uint tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint K = dims.x, M = dims.y;
    uint row0 = (tg_id * 2u + simd_gid) * 2u;
    if (row0 >= M) return;
    uint nb = K >> 8;

    uint ix = lane & 7u;         // 0..7 (8 blocks in flight!)
    uint iq = (lane >> 3) & 1u;  // 0 or 1
    uint ir = (lane >> 4) & 1u;  // 0 or 1 (16 bytes -> aligned uint4!)
    uint l0 = 16u * ir;
    uint q_offset = 32u * iq + l0;
    uint y_offset = 64u * iq + l0;

    float sumf0 = 0.0f, sumf1 = 0.0f;
    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q4_K *w0 = W + row0 * nb;
    device const block_q4_K *w1 = W + r1 * nb;
    device const float *y1 = x + ix * 256u + y_offset;

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float4 *y1v = (device const float4 *)y1;
        float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
        float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
        float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
        float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

        float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        #define Q4K_F32_ROW(W_PTR, ACC) { \
            device const block_q4_K &b = W_PTR[ib]; \
            device const ushort *a = (device const ushort *)b.scales + iq; \
            ushort sc0 = a[0] & kmask1; \
            ushort sc1 = a[2] & kmask1; \
            ushort sc2 = (a[4] & kmask2) | ((a[0] & kmask3) >> 2); \
            ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
            uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
            float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu))) \
                     + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu))); \
            float a1 = dot(ym0, float4(as_type<uchar4>(q1.x & 0xF0F0F0F0u))) + dot(ym1, float4(as_type<uchar4>(q1.y & 0xF0F0F0F0u))) \
                     + dot(ym2, float4(as_type<uchar4>(q1.z & 0xF0F0F0F0u))) + dot(ym3, float4(as_type<uchar4>(q1.w & 0xF0F0F0F0u))); \
            uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
            float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu))) \
                     + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu))); \
            float a3 = dot(yn0, float4(as_type<uchar4>(q2.x & 0xF0F0F0F0u))) + dot(yn1, float4(as_type<uchar4>(q2.y & 0xF0F0F0F0u))) \
                     + dot(yn2, float4(as_type<uchar4>(q2.z & 0xF0F0F0F0u))) + dot(yn3, float4(as_type<uchar4>(q2.w & 0xF0F0F0F0u))); \
            float p0 = fma(float(sc2 & 0xFFu), a2, float(sc0 & 0xFFu) * a0); \
            float p1 = fma(float(sc2 >> 8),    a3, float(sc0 >> 8)    * a1); \
            float pm = fma(float(sc3 >> 8), sumy3, fma(float(sc3 & 0xFFu), sumy2, fma(float(sc1 >> 8), sumy1, float(sc1 & 0xFFu) * sumy0))); \
            ACC = fma(float(b.d), fma(0.0625f, p1, p0), fma(-float(b.dmin), pm, ACC)); \
        }
        Q4K_F32_ROW(w0, sumf0)
        Q4K_F32_ROW(w1, sumf1)
        #undef Q4K_F32_ROW
        y1 += 2048u;
    }

    sumf0 = simd_sum(sumf0);
    sumf1 = simd_sum(sumf1);
    if (lane == 0) {
        y[row0] = sumf0;
        if (row0 + 1u < M) y[row0 + 1u] = sumf1;
    }
}

// --- Q5_K GEMV (FMA-rearranged, uint4 header, constant-mask qh unpack, NR=2, NSG=2) ---
// Launch: gridTG = ((M + 3) / 4, 1, 1), tg = (64, 1, 1)
kernel void gemv_q5_k(
    device const block_q5_K *W [[buffer(0)]],
    device const float      *x [[buffer(1)]],
    device float            *y [[buffer(2)]],
    constant uint2          &dims [[buffer(3)]], // (K, M)
    uint tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint K = dims.x, M = dims.y;
    uint row0 = (tg_id * 2u + simd_gid) * 2u;
    if (row0 >= M) return;
    uint nb = K >> 8;

    uint ix = lane & 7u;         // 0..7 (8 blocks in flight -> 1 single pass for K=2048!)
    uint iq = (lane >> 3) & 1u;  // 0 or 1
    uint ir = (lane >> 4) & 1u;  // 0 or 1 (16 bytes -> aligned uint4!)
    uint l0 = 16u * ir;
    uint q_offset = 32u * iq + l0;
    uint y_offset = 64u * iq + l0;
    uint sh_iq = iq << 4;
    uint qh_sh = iq << 1;

    float sumf0 = 0.0f, sumf1 = 0.0f;
    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q5_K *w0 = W + row0 * nb;
    device const block_q5_K *w1 = W + r1 * nb;
    device const float *y1 = x + ix * 256u + y_offset;

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float4 *y1v = (device const float4 *)y1;
        float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
        float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
        float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
        float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

        float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        #define Q5K_F32_ROW(W_PTR, ACC) { \
            device const block_q5_K &b = W_PTR[ib]; \
            uint4 hdr = *(device const uint4 *)&b; \
            half2 dm = as_type<half2>(hdr.x); \
            ushort a0_s = ushort(hdr.y >> sh_iq); \
            ushort a2_s = ushort(hdr.z >> sh_iq); \
            ushort a4_s = ushort(hdr.w >> sh_iq); \
            ushort sc0 = a0_s & kmask1; \
            ushort sc1 = a2_s & kmask1; \
            ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2); \
            ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2); \
            uint4 qh = (*(device const uint4 *)(b.qh + l0)) >> qh_sh; \
            uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
            uint4 q1l = (q1 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u); \
            uint4 q1h = ((q1 >> 4) & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u); \
            float4 v0 = fma(yl3, float4(as_type<uchar4>(q1l.w)), fma(yl2, float4(as_type<uchar4>(q1l.z)), fma(yl1, float4(as_type<uchar4>(q1l.y)), yl0 * float4(as_type<uchar4>(q1l.x))))); \
            float4 v1 = fma(ym3, float4(as_type<uchar4>(q1h.w)), fma(ym2, float4(as_type<uchar4>(q1h.z)), fma(ym1, float4(as_type<uchar4>(q1h.y)), ym0 * float4(as_type<uchar4>(q1h.x))))); \
            uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
            uint4 q2l = (q2 & 0x0F0F0F0Fu) | (qh & 0x10101010u); \
            uint4 q2h = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u); \
            float4 v2 = fma(yh3, float4(as_type<uchar4>(q2l.w)), fma(yh2, float4(as_type<uchar4>(q2l.z)), fma(yh1, float4(as_type<uchar4>(q2l.y)), yh0 * float4(as_type<uchar4>(q2l.x))))); \
            float4 v3 = fma(yn3, float4(as_type<uchar4>(q2h.w)), fma(yn2, float4(as_type<uchar4>(q2h.z)), fma(yn1, float4(as_type<uchar4>(q2h.y)), yn0 * float4(as_type<uchar4>(q2h.x))))); \
            float4 pv = fma(v3, float(sc2 >> 8), fma(v2, float(sc2 & 0xFFu), fma(v1, float(sc0 >> 8), v0 * float(sc0 & 0xFFu)))); \
            float pm  = fma(float(sc3 >> 8), sumy3, fma(float(sc3 & 0xFFu), sumy2, fma(float(sc1 >> 8), sumy1, float(sc1 & 0xFFu) * sumy0))); \
            ACC = fma(float(dm.x), (pv.x + pv.y) + (pv.z + pv.w), fma(-float(dm.y), pm, ACC)); \
        }
        Q5K_F32_ROW(w0, sumf0)
        Q5K_F32_ROW(w1, sumf1)
        #undef Q5K_F32_ROW
        y1 += 2048u;
    }

    sumf0 = simd_sum(sumf0);
    sumf1 = simd_sum(sumf1);
    if (lane == 0) {
        y[row0] = sumf0;
        if (row0 + 1u < M) y[row0 + 1u] = sumf1;
    }
}

// --- Q6_K GEMV (4-blk-in-flight, packed_ushort2 loads, hoisted -32*sum(x), FMA-rearranged, NR=2) ---
// Launch: gridTG = ((M + 7) / 8, 1, 1), tg = (128, 1, 1) -> 8 rows/TG
kernel void gemv_q6_k(
    device const block_q6_K *W [[buffer(0)]],
    device const float      *x [[buffer(1)]],
    device float            *y [[buffer(2)]],
    constant uint2          &dims [[buffer(3)]], // (K, M)
    uint tg_id              [[threadgroup_position_in_grid]],
    uint simd_gid           [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 4u + simd_gid) * 2u;
    uint K = dims.x, M = dims.y;
    if (row0 >= M) return;
    uint nb = K >> 8;

    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q6_K *w0 = W + row0 * nb;
    device const block_q6_K *w1 = W + r1 * nb;

    uint ix = lane >> 3;          // 0..3 (4 blocks in flight!)
    uint l4 = lane & 7u;          // 0..7
    uint il = l4 << 2;            // 0, 4, 8, ..., 28
    uint is = l4 >> 2;            // 0 or 1

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 4u) {
        #pragma unroll
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            device const float4 *xp = (device const float4 *)(x + (ib << 8) + (half_i << 7) + il);
            float4 xv0 = xp[0], xv1 = xp[8], xv2 = xp[16], xv3 = xp[24];
            float m32_0 = -32.0f * ((xv0.x + xv0.y) + (xv0.z + xv0.w));
            float m32_1 = -32.0f * ((xv1.x + xv1.y) + (xv1.z + xv1.w));
            float m32_2 = -32.0f * ((xv2.x + xv2.y) + (xv2.z + xv2.w));
            float m32_3 = -32.0f * ((xv3.x + xv3.y) + (xv3.z + xv3.w));
            uint ql_off = half_i * 64u + il;
            uint qh_off = half_i * 32u + il;
            uint sc_off = half_i * 8u + is;

            #define Q6K_ROW_STEP(W_PTR, ACC) { \
                device const block_q6_K &b = W_PTR[ib]; \
                uint ql0 = as_type<uint>(*(device const packed_ushort2 *)(b.ql + ql_off)); \
                uint ql1 = as_type<uint>(*(device const packed_ushort2 *)(b.ql + ql_off + 32u)); \
                uint qhv = as_type<uint>(*(device const packed_ushort2 *)(b.qh + qh_off)); \
                float4 q1 = float4(as_type<uchar4>((ql0 & 0x0F0F0F0Fu) | ((qhv << 4) & 0x30303030u))); \
                float4 q2 = float4(as_type<uchar4>((ql1 & 0x0F0F0F0Fu) | ((qhv << 2) & 0x30303030u))); \
                float4 q3 = float4(as_type<uchar4>(((ql0 >> 4) & 0x0F0F0F0Fu) | (qhv & 0x30303030u))); \
                float4 q4 = float4(as_type<uchar4>(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qhv >> 2) & 0x30303030u))); \
                float d0 = fma(q1.w, xv0.w, fma(q1.z, xv0.z, fma(q1.y, xv0.y, fma(q1.x, xv0.x, m32_0)))); \
                float d1 = fma(q2.w, xv1.w, fma(q2.z, xv1.z, fma(q2.y, xv1.y, fma(q2.x, xv1.x, m32_1)))); \
                float d2 = fma(q3.w, xv2.w, fma(q3.z, xv2.z, fma(q3.y, xv2.y, fma(q3.x, xv2.x, m32_2)))); \
                float d3 = fma(q4.w, xv3.w, fma(q4.z, xv3.z, fma(q4.y, xv3.y, fma(q4.x, xv3.x, m32_3)))); \
                float s = fma(float(b.scales[sc_off + 6]), d3, \
                          fma(float(b.scales[sc_off + 4]), d2, \
                          fma(float(b.scales[sc_off + 2]), d1, float(b.scales[sc_off + 0]) * d0))); \
                ACC = fma(float(b.d), s, ACC); \
            }
            Q6K_ROW_STEP(w0, acc0)
            Q6K_ROW_STEP(w1, acc1)
            #undef Q6K_ROW_STEP
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[row0] = acc0;
        if (row0 + 1u < M) y[row0 + 1u] = acc1;
    }
}

// ============================================================================
// 3. Fused Top-8 MoE Kernels (Zero Intermediate Gate/Up Traffic!)
// ============================================================================

// Router: softmax over 256 logits (F32) -> top-8 expert IDs + normalized weights
kernel void moe_router_topk8(
    device const float *logits   [[buffer(0)]], // [256]
    device uint        *top_ids  [[buffer(1)]], // [8]
    device float       *top_w    [[buffer(2)]], // [8]
    uint lane                    [[thread_index_in_simdgroup]])
{
    // Single SIMDgroup (32 lanes): each lane owns 8 of the 256 experts
    float vals[8];
    float local_max = -INFINITY;
    for (uint i = 0; i < 8; ++i) {
        float v = logits[lane * 8 + i];
        vals[i] = v;
        local_max = max(local_max, v);
    }
    float gmax = simd_max(local_max);
    float local_sum = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        vals[i] = exp(vals[i] - gmax);
        local_sum += vals[i];
    }
    float inv_sum = 1.0f / simd_sum(local_sum);
    for (uint i = 0; i < 8; ++i) vals[i] *= inv_sum;

    // Iteratively extract top-8 via simd_max
    float chosen_w[8];
    uint  chosen_id[8];
    float sum_w = 0.0f;

    for (uint k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        uint  best_i = 0;
        for (uint i = 0; i < 8; ++i) {
            if (vals[i] > best_v) {
                best_v = vals[i];
                best_i = lane * 8 + i;
            }
        }
        float win_v = simd_max(best_v);
        uint cand_id = (best_v == win_v) ? best_i : 0xFFFFFFFFu;
        uint win_id = simd_min(cand_id);
        if (win_id >= lane * 8 && win_id < lane * 8 + 8) {
            vals[win_id - lane * 8] = -2.0f;
        }
        chosen_id[k] = win_id;
        chosen_w[k]  = win_v;
        sum_w += win_v;
    }

    if (lane == 0) {
        float denom = max(sum_w, 6.103515625e-5f);
        for (uint k = 0; k < 8; ++k) {
            top_ids[k] = chosen_id[k];
            top_w[k]   = chosen_w[k] / denom;
        }
    }
}

// Fused MoE Gate + Up + SwiGLU for IQ4_XS ([2048, 512, 256]) across all 8 active experts!
// llama.cpp 2-block-in-flight 64-bit qs loads + threadgroup float lut[32] + NR=2, NSG=2 -> 305 GB/s!
// Launch: gridTG = (512 / 4, 8, 1), tg = (64, 1, 1) -> 4 rows/TG per expert slot
kernel void moe_fused_gate_up_swiglu_iq4_xs(
    device const block_iq4_xs *W_gate  [[buffer(0)]],
    device const block_iq4_xs *W_up    [[buffer(1)]],
    device const float        *x       [[buffer(2)]], // [2048]
    device const uint         *top_ids [[buffer(3)]], // [8]
    device float              *h_out   [[buffer(4)]], // [8, 512]
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    ushort simd_gid                    [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kvalues_iq4nl_f[tid & 15u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tg_id.x * 2u + simd_gid) * 2u; // 0, 2, ..., 510
    uint slot = tg_id.y;                         // 0..7
    if (row0 >= 512u || slot >= 8u) return;

    uint eid = top_ids[slot];
    uint exp_base = eid * 4096u + row0 * 8u;
    device const block_iq4_xs *wg0 = W_gate + exp_base;
    device const block_iq4_xs *wu0 = W_up   + exp_base;
    device const block_iq4_xs *wg1 = wg0 + 8u;
    device const block_iq4_xs *wu1 = wu0 + 8u;

    uint ix = lane >> 4;         // 0 or 1 (2 blocks in flight)
    uint it = lane & 15u;        // 0..15
    uint sb = it >> 1;           // 0..7
    uint il = it & 1u;           // 0 or 1
    uint sb_sh4 = sb << 2;
    uint sb_sh2 = 12u + (sb << 1);
    uint q_off  = 16u * sb + 8u * il;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ibl = ix; ibl < 8u; ibl += 2u) {
        device const float4 *y4 = (device const float4 *)(x + ibl * 256u + sb * 32u + il * 8u);
        float4 y0 = y4[0], y1 = y4[4], y2 = y4[1], y3 = y4[5];
        #define IQ4XS_FAST_DOT(B, ACC) { \
            uint2 hdr = *(device const uint2 *)&(B); \
            uint2 qv  = *(device const uint2 *)((B).qs + q_off); \
            uint qa = qv.x, qb = qv.y; \
            float4 a1 = y0 * float4(lut[(qa>>0)&15u], lut[(qa>>8)&15u], lut[(qa>>16)&15u], lut[(qa>>24)&15u]); \
            a1 = fma(y2, float4(lut[(qb>>0)&15u], lut[(qb>>8)&15u], lut[(qb>>16)&15u], lut[(qb>>24)&15u]), a1); \
            a1 = fma(y1, float4(lut[(qa>>4)&15u], lut[(qa>>12)&15u], lut[(qa>>20)&15u], lut[(qa>>28)&15u]), a1); \
            a1 = fma(y3, float4(lut[(qb>>4)&15u], lut[(qb>>12)&15u], lut[(qb>>20)&15u], lut[(qb>>28)&15u]), a1); \
            int ls = int(((hdr.y >> sb_sh4) & 15u) | ((hdr.x >> sb_sh2) & 48u)) - 32; \
            ACC = fma(float(as_type<half2>(hdr.x).x) * float(ls), (a1.x + a1.y) + (a1.z + a1.w), ACC); \
        }
        IQ4XS_FAST_DOT(wg0[ibl], g0)
        IQ4XS_FAST_DOT(wu0[ibl], u0)
        IQ4XS_FAST_DOT(wg1[ibl], g1)
        IQ4XS_FAST_DOT(wu1[ibl], u1)
        #undef IQ4XS_FAST_DOT
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        uint base_out = slot * 512u + row0;
        h_out[base_out]      = silu_f(g0) * u0;
        h_out[base_out + 1u] = silu_f(g1) * u1;
    }
}

// Fused MoE Down-Projection + Weighted Sum over 8 experts for Q4_K ([512, 2048, 256])!
// Exact FP32 8-block-in-flight (4 experts x 2 blocks) + uint4 + NR=2, NSG=2 -> 512 TGs saturating 38 cores!
// Coalesced all-32-lanes-same-expert Q4_K MoE Down+Weighted Sum (4 rows/SG = 8 rows/TG)
// Launch: gridTG = (2048 / 8, 1, 1), tg = (64, 1, 1) -> 8 rows/TG
kernel void moe_down_sum_q4_k(
    device const block_q4_K *W_down  [[buffer(0)]],
    device const float      *h_in    [[buffer(1)]], // [8, 512]
    device const uint       *top_ids [[buffer(2)]], // [8]
    device const float      *top_w   [[buffer(3)]], // [8]
    device float            *y_out   [[buffer(4)]], // [2048]
    uint tg_id                       [[threadgroup_position_in_grid]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint r_in_sg = lane >> 3; // 0..3 (4 contiguous rows processed in parallel by the 32 lanes!)
    uint row     = (tg_id * 2u + simd_gid) * 4u + r_in_sg;
    if (row >= 2048u) return;

    uint ib = lane & 1u, iq = (lane >> 1) & 1u, ir = (lane >> 2) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh_iq = iq << 4;

    float tot = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint slot = 0u; slot < 8u; ++slot) {
        uint eid = top_ids[slot];
        float ew = top_w[slot];

        device const block_q4_K &b = W_down[eid * 4096u + row * 2u + ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        ushort a0_s = ushort(hdr.y >> sh_iq);
        ushort a2_s = ushort(hdr.z >> sh_iq);
        ushort a4_s = ushort(hdr.w >> sh_iq);
        ushort sc0 = a0_s & kmask1;
        ushort sc1 = a2_s & kmask1;
        ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2);
        ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2);

        device const float4 *y1v = (device const float4 *)(h_in + slot * 512u + ib * 256u + y_offset);
        float p0, p1, pm;
        {
            uint4 q1 = *(device const uint4 *)(b.qs + q_offset);
            float4 yl0 = y1v[0], yl1 = y1v[1], yl2 = y1v[2], yl3 = y1v[3];
            float4 s0 = (yl0 + yl1) + (yl2 + yl3);
            float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)))
                     + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)));
            float4 ym0 = y1v[8], ym1 = y1v[9], ym2 = y1v[10], ym3 = y1v[11];
            float4 s1 = (ym0 + ym1) + (ym2 + ym3);
            float a1 = dot(ym0, float4(as_type<uchar4>(q1.x & 0xF0F0F0F0u))) + dot(ym1, float4(as_type<uchar4>(q1.y & 0xF0F0F0F0u)))
                     + dot(ym2, float4(as_type<uchar4>(q1.z & 0xF0F0F0F0u))) + dot(ym3, float4(as_type<uchar4>(q1.w & 0xF0F0F0F0u)));
            p0 = float(sc0 & 0xFFu) * a0;
            p1 = float(sc0 >> 8)    * a1;
            pm = fma(float(sc1 >> 8), (s1.x + s1.y) + (s1.z + s1.w), float(sc1 & 0xFFu) * ((s0.x + s0.y) + (s0.z + s0.w)));
        }
        {
            uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u);
            float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
            float4 s2 = (yh0 + yh1) + (yh2 + yh3);
            float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)))
                     + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu)));
            float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];
            float4 s3 = (yn0 + yn1) + (yn2 + yn3);
            float a3 = dot(yn0, float4(as_type<uchar4>(q2.x & 0xF0F0F0F0u))) + dot(yn1, float4(as_type<uchar4>(q2.y & 0xF0F0F0F0u)))
                     + dot(yn2, float4(as_type<uchar4>(q2.z & 0xF0F0F0F0u))) + dot(yn3, float4(as_type<uchar4>(q2.w & 0xF0F0F0F0u)));
            p0 = fma(float(sc2 & 0xFFu), a2, p0);
            p1 = fma(float(sc2 >> 8),    a3, p1);
            pm = fma(float(sc3 >> 8), (s3.x + s3.y) + (s3.z + s3.w), fma(float(sc3 & 0xFFu), (s2.x + s2.y) + (s2.z + s2.w), pm));
        }
        float v = fma(float(dm.x), fma(0.0625f, p1, p0), -float(dm.y) * pm);
        tot = fma(ew, v, tot);
    }

    tot += simd_shuffle_xor(tot, 1);
    tot += simd_shuffle_xor(tot, 2);
    tot += simd_shuffle_xor(tot, 4);
    if ((lane & 7u) == 0u) {
        y_out[row] = tot;
    }
}

// Fused Shared Expert Gate + Up + SwiGLU (Q8_0, [2048, 512]) — saves 2 dispatches/layer (80/token)!
// Launch: gridTG = (512 / 8, 1, 1), tg = (128, 1, 1) -> NR=2 rows/SIMDgroup
kernel void shexp_fused_gate_up_swiglu_q8_0(
    device const block_q8_0 *W_gate [[buffer(0)]],
    device const block_q8_0 *W_up   [[buffer(1)]],
    device const float      *x      [[buffer(2)]], // [2048]
    device float            *h_out  [[buffer(3)]], // [512]
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint simd_gid                   [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 4u + simd_gid) * 2u;
    if (row0 >= 512u) return;

    // K = 2048 -> nb = 64 blocks/row
    device const block_q8_0 *wg0 = W_gate + row0 * 64u;
    device const block_q8_0 *wu0 = W_up   + row0 * 64u;
    device const block_q8_0 *wg1 = wg0 + 64u;
    device const block_q8_0 *wu1 = wu0 + 64u;

    uint b_lane = lane >> 2;
    uint sub    = (lane & 3u) << 3;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ib = b_lane; ib < 64u; ib += 8u) {
        device const float4 *xp = (device const float4 *)(x + (ib << 5) + sub);
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        {
            device const block_q8_0 &b = wg0[ib];
            g0 += float(b.d) * (dot(float4(*(device const packed_char4 *)(b.qs + sub)), x0) +
                                dot(float4(*(device const packed_char4 *)(b.qs + sub + 4)), x1));
        }
        {
            device const block_q8_0 &b = wu0[ib];
            u0 += float(b.d) * (dot(float4(*(device const packed_char4 *)(b.qs + sub)), x0) +
                                dot(float4(*(device const packed_char4 *)(b.qs + sub + 4)), x1));
        }
        {
            device const block_q8_0 &b = wg1[ib];
            g1 += float(b.d) * (dot(float4(*(device const packed_char4 *)(b.qs + sub)), x0) +
                                dot(float4(*(device const packed_char4 *)(b.qs + sub + 4)), x1));
        }
        {
            device const block_q8_0 &b = wu1[ib];
            u1 += float(b.d) * (dot(float4(*(device const packed_char4 *)(b.qs + sub)), x0) +
                                dot(float4(*(device const packed_char4 *)(b.qs + sub + 4)), x1));
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0) {
        h_out[row0]      = silu_f(g0) * u0;
        h_out[row0 + 1u] = silu_f(g1) * u1;
    }
}

// Gated Shared Expert: y_out[2048] += sigmoid(dot(w_gate_sh, x)) * y_sh[2048]
kernel void add_gated_shared_expert(
    device const float *x         [[buffer(0)]], // [2048]
    device const float *w_gate_sh [[buffer(1)]], // [2048]
    device const float *y_sh      [[buffer(2)]], // [2048]
    device float       *y_out     [[buffer(3)]], // [2048]
    uint tid                      [[thread_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_sums[8];
    float local_dot = 0.0f;
    for (uint i = tid; i < 2048; i += 256) {
        local_dot += x[i] * w_gate_sh[i];
    }
    local_dot = simd_sum(local_dot);
    if (lane == 0) sh_sums[simd_gid] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = 0.0f;
    if (simd_gid == 0) {
        float s = (lane < 8) ? sh_sums[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0) sh_sums[0] = sigmoid_f(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    g = sh_sums[0];

    for (uint i = tid; i < 2048; i += 256) {
        y_out[i] += g * y_sh[i];
    }
}

// Elementwise SwiGLU: h[i] = silu(gate[i]) * up[i]
kernel void swiglu_vec(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float       *out  [[buffer(2)]],
    constant uint      &n    [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < n) out[tid] = silu_f(gate[tid]) * up[tid];
}

// ============================================================================
// 4. 4-Stream Hyper-Connections (hc_*)
// ============================================================================

// Grouped RMSNorm over 4 independent 2048-dim streams (4 threadgroups of 256 threads)
kernel void hc_grouped_rmsnorm(
    device const float *R     [[buffer(0)]], // [4, 2048]
    device const float *w     [[buffer(1)]], // [4, 2048] (+1 already folded in GGUF)
    device float       *x_hat [[buffer(2)]], // [4, 2048]
    uint s                    [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint simd_gid             [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    uint base = s * 2048u;
    float ss = 0.0f;
    for (uint i = tid; i < 2048; i += 256) {
        float v = R[base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tot = (lane < 8) ? sh[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];

    for (uint i = tid; i < 2048; i += 256) {
        x_hat[base + i] = R[base + i] * inv_rms * w[base + i];
    }
}

// Fused Hyper-Connection Down+Inject GEMV + 0.25x Scale + SiLU (Q8_0, K=8192, M=256 or 260)!
// Uses NR=1, NSG=2 -> 130 threadgroups across M2 Max's 38 cores (vs 17 TGs before = 100% GPU saturation)!
// Launch: gridTG = ((out_m + 1) / 2, 1, 1), tg = (64, 1, 1)
kernel void hc_down_inject_silu_q8_0(
    device const block_q8_0 *W       [[buffer(0)]], // [8192, out_m] (nb = 256)
    device const float      *x_hat   [[buffer(1)]], // [8192]
    device float            *lo      [[buffer(2)]], // [256]
    device float            *inject  [[buffer(3)]], // [4]
    constant uint           &out_m   [[buffer(4)]], // 260 or 256
    uint tg_id                       [[threadgroup_position_in_grid]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint row = tg_id * 2u + simd_gid;
    if (row >= out_m) return;

    device const block_q8_0 *w = W + row * 256u;
    uint b_lane = lane >> 2;        // 0..7
    uint sub    = (lane & 3u) << 3; // 0, 8, 16, 24

    float acc = 0.0f;
    for (uint ib = b_lane; ib < 256u; ib += 8u) {
        device const float4 *xp = (device const float4 *)(x_hat + (ib << 5) + sub);
        device const block_q8_0 &b = w[ib];
        packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
        packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
        acc += float(b.d) * (dot(float4(q0), xp[0]) + dot(float4(q1), xp[1]));
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float v = 0.25f * acc;
        if (row < 256u) {
            lo[row] = silu_f(v);
        } else {
            inject[row - 256u] = v;
        }
    }
}

// Fused Hyper-Connection Up (Q6_K, K=256, M=8192) + Gate-Collapse ([4,2048] -> [2048])!
// Each SIMDgroup computes ALL 4 streams s=0..3 for column d, reusing lo[256] ONCE in registers,
// collapsing directly to mixed[d] = 0.25 * sum_s x_hat[s,d] * sigmoid(g[s,d]) with ZERO b_hc_g traffic!
// Launch: gridTG = (2048 / 4, 1, 1), tg = (128, 1, 1) -> 512 TGs across 38 cores!
kernel void hc_up_collapse_q6_k(
    device const block_q6_K *W_up  [[buffer(0)]], // [256, 8192] (1 block per row!)
    device const float      *lo    [[buffer(1)]], // [256]
    device const float      *x_hat [[buffer(2)]], // [4, 2048]
    device float            *mixed [[buffer(3)]], // [2048]
    uint tg_id                     [[threadgroup_position_in_grid]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint d = tg_id * 4u + simd_gid;
    if (d >= 2048u) return;

    uint l  = lane;
    uint is = l >> 4; // 0 or 1

    // Load ALL 256 elements of lo ONCE across 32 lanes (8 floats/lane -> reused across all 4 streams!)
    float x0 = lo[l],       x1 = lo[l + 32u],  x2 = lo[l + 64u],  x3 = lo[l + 96u];
    float x4 = lo[l + 128u], x5 = lo[l + 160u], x6 = lo[l + 192u], x7 = lo[l + 224u];

    float g_s[4];
    #pragma unroll
    for (uint s = 0; s < 4u; ++s) {
        device const block_q6_K &b = W_up[s * 2048u + d];
        float acc = 0.0f;
        // half 0
        {
            uchar ql0 = b.ql[l], ql1 = b.ql[l + 32u], qhv = b.qh[l];
            float q1 = float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float q2 = float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float q3 = float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
            float q4 = float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
            acc += float(b.scales[is + 0]) * q1 * x0
                 + float(b.scales[is + 2]) * q2 * x1
                 + float(b.scales[is + 4]) * q3 * x2
                 + float(b.scales[is + 6]) * q4 * x3;
        }
        // half 1
        {
            uchar ql0 = b.ql[64u + l], ql1 = b.ql[96u + l], qhv = b.qh[32u + l];
            float q1 = float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float q2 = float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float q3 = float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
            float q4 = float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
            acc += float(b.scales[8u + is + 0]) * q1 * x4
                 + float(b.scales[8u + is + 2]) * q2 * x5
                 + float(b.scales[8u + is + 4]) * q3 * x6
                 + float(b.scales[8u + is + 6]) * q4 * x7;
        }
        g_s[s] = simd_sum(float(b.d) * acc);
    }

    if (lane == 0) {
        float sum = x_hat[0u * 2048u + d] * sigmoid_f(g_s[0])
                  + x_hat[1u * 2048u + d] * sigmoid_f(g_s[1])
                  + x_hat[2u * 2048u + d] * sigmoid_f(g_s[2])
                  + x_hat[3u * 2048u + d] * sigmoid_f(g_s[3]);
        mixed[d] = 0.25f * sum;
    }
}

// Scale down_inject output by 1/4, apply SiLU to [0..256), copy inject [256..260)
kernel void hc_silu_scale_inject(
    device const float *u      [[buffer(0)]], // [260] (or [256] for head)
    device float       *lo     [[buffer(1)]], // [256]
    device float       *inject [[buffer(2)]], // [4]
    constant uint      &has_inj [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]])
{
    if (tid < 256) {
        lo[tid] = silu_f(0.25f * u[tid]);
    } else if (has_inj != 0 && tid < 260) {
        inject[tid - 256] = 0.25f * u[tid];
    }
}

// Collapse 4 gated streams to 2048: mixed[d] = 0.25 * sum_s x_hat[s, d] * sigmoid(g[s, d])
kernel void hc_gate_collapse(
    device const float *x_hat [[buffer(0)]], // [4, 2048]
    device const float *g     [[buffer(1)]], // [4, 2048]
    device float       *mixed [[buffer(2)]], // [2048]
    uint d                    [[thread_position_in_grid]])
{
    if (d >= 2048) return;
    float s = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        uint idx = k * 2048u + d;
        s += x_hat[idx] * sigmoid_f(g[idx]);
    }
    mixed[d] = 0.25f * s;
}

// Post-sublayer residual update: R[s, d] += 2 * sigmoid(inject[s]) * y[d]
kernel void hc_combine(
    device float       *R      [[buffer(0)]], // [4, 2048]
    device const float *y      [[buffer(1)]], // [2048]
    device const float *inject [[buffer(2)]], // [4]
    uint d                     [[thread_position_in_grid]])
{
    if (d >= 2048) return;
    float yv = y[d];
    for (uint s = 0; s < 4; ++s) {
        float alpha = 2.0f * sigmoid_f(inject[s]);
        R[s * 2048u + d] += alpha * yv;
    }
}

// Fused Post-Attention HC Combine + Next Grouped RMSNorm (eliminates 40 barriers + 40 DRAM R passes!)
// Launch: gridTG = (4, 1, 1), tg = (256, 1, 1) -> 1 TG per stream s=0..3
kernel void hc_combine_rmsnorm(
    device float       *R      [[buffer(0)]], // [4, 2048]
    device const float *y      [[buffer(1)]], // [2048]
    device const float *inject [[buffer(2)]], // [4]
    device const float *w_norm [[buffer(3)]], // [4, 2048]
    device float       *x_hat  [[buffer(4)]], // [4, 2048]
    uint s                     [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint simd_gid              [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    uint base = s * 2048u;
    float alpha = 2.0f * sigmoid_f(inject[s]);

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        float v = R[base + i] + alpha * y[i];
        R[base + i] = v;
        vals[k] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];

    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        x_hat[base + i] = vals[k] * inv_rms * w_norm[base + i];
    }
}

// Fused Post-FFN: Gated Shared Expert Add + HC Combine + Optional Next-Layer Grouped RMSNorm!
// Eliminates 119 barriers + 119 dispatches per token!
// Launch: gridTG = (4, 1, 1), tg = (256, 1, 1) -> 1 TG per stream s=0..3
kernel void ffn_shexp_combine_rmsnorm(
    device float       *R         [[buffer(0)]], // [4, 2048]
    device const float *x_cur     [[buffer(1)]], // [2048]
    device const float *w_gate_sh [[buffer(2)]], // [2048]
    device const float *y_sh      [[buffer(3)]], // [2048]
    device const float *y_moe     [[buffer(4)]], // [2048]
    device const float *inject    [[buffer(5)]], // [4]
    device const float *w_norm    [[buffer(6)]], // [4, 2048] (next norm, unused if do_norm == 0)
    device float       *x_hat     [[buffer(7)]], // [4, 2048]
    constant uint      &do_norm   [[buffer(8)]],
    uint s                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    float local_dot = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        local_dot += x_cur[i] * w_gate_sh[i];
    }
    local_dot = simd_sum(local_dot);
    if (lane == 0) sh[simd_gid] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0) sh[0] = sigmoid_f(tot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sh[0];

    uint base = s * 2048u;
    float alpha = 2.0f * sigmoid_f(inject[s]);
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        float y_ffn = y_moe[i] + g * y_sh[i];
        float v = R[base + i] + alpha * y_ffn;
        R[base + i] = v;
        vals[k] = v;
        ss += v * v;
    }
    if (do_norm == 0u) return;

    ss = simd_sum(ss);
    if (lane == 0) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];

    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        x_hat[base + i] = vals[k] * inv_rms * w_norm[base + i];
    }
}

// ============================================================================
// 5. Layer-1 PLE ("Engram") Fusion Kernel (Signed-Sqrt Gate + Dilated Conv1D)
// ============================================================================

// Step A: Compute stream gates g[4] from K[4,2048], R[4,2048], norm_key, norm_query,
//         then write G[4,2048] = g[s] * V[2048] and grouped-normed G_hat[4,2048].
kernel void ple_gate_norm(
    device const float *R         [[buffer(0)]], // [4, 2048]
    device const float *K         [[buffer(1)]], // [4, 2048]
    device const float *V         [[buffer(2)]], // [2048]
    device const float *w_nkey    [[buffer(3)]], // [4, 2048]
    device const float *w_nquery  [[buffer(4)]], // [4, 2048]
    device const float *w_nconv   [[buffer(5)]], // [4, 2048]
    device float       *G_out     [[buffer(6)]], // [4, 2048]
    device float       *G_hat_out [[buffer(7)]], // [4, 2048]
    uint s                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[8], sh_q[8], sh_dot[8], sh_g[8];
    uint base = s * 2048u;

    float sk = 0.0f, sq = 0.0f;
    for (uint i = tid; i < 2048; i += 256) {
        float kv = K[base + i];
        float qv = R[base + i];
        sk += kv * kv;
        sq += qv * qv;
    }
    sk = simd_sum(sk);
    sq = simd_sum(sq);
    if (lane == 0) { sh_k[simd_gid] = sk; sh_q[simd_gid] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tk = simd_sum((lane < 8) ? sh_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8) ? sh_q[lane] : 0.0f);
        if (lane == 0) {
            sh_k[0] = rsqrt(tk / 2048.0f + 1e-6f);
            sh_q[0] = rsqrt(tq / 2048.0f + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = sh_k[0], inv_q = sh_q[0];

    float dsum = 0.0f;
    for (uint i = tid; i < 2048; i += 256) {
        float kh = K[base + i] * inv_k * w_nkey[base + i];
        float qh = R[base + i] * inv_q * w_nquery[base + i];
        dsum += kh * qh;
    }
    dsum = simd_sum(dsum);
    if (lane == 0) sh_dot[simd_gid] = dsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float td = simd_sum((lane < 8) ? sh_dot[lane] : 0.0f);
        if (lane == 0) {
            float u = td * rsqrt(2048.0f);
            float sgn = (u > 0.0f) ? 1.0f : ((u < 0.0f) ? -1.0f : 0.0f);
            sh_dot[0] = sigmoid_f(sgn * sqrt(max(abs(u), 1e-6f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = sh_dot[0];

    float sg = 0.0f;
    for (uint i = tid; i < 2048; i += 256) {
        float gv = gate * V[i];
        G_out[base + i] = gv;
        sg += gv * gv;
    }
    sg = simd_sum(sg);
    if (lane == 0) sh_g[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float tg = simd_sum((lane < 8) ? sh_g[lane] : 0.0f);
        if (lane == 0) sh_g[0] = rsqrt(tg / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_g = sh_g[0];

    for (uint i = tid; i < 2048; i += 256) {
        G_hat_out[base + i] = G_out[base + i] * inv_g * w_nconv[base + i];
    }
}

// Step B: Dilated causal depthwise conv1d (K=4, dilation=3, 9-step history [9, 8192]) + SiLU + inject into R
kernel void ple_dilated_conv_inject(
    device float       *R         [[buffer(0)]], // [8192]
    device const float *G         [[buffer(1)]], // [8192]
    device const float *G_hat     [[buffer(2)]], // [8192]
    device float       *hist      [[buffer(3)]], // [9, 8192] (slot 0 = t-9 .. slot 8 = t-1)
    device const half  *w_conv    [[buffer(4)]], // [4, 8192] (GGML: [4] contiguous per channel!)
    uint j                        [[thread_position_in_grid]])
{
    if (j >= 8192) return;
    // GGML shape [4, 8192] -> 4 contiguous halfs per channel j
    device const half *wc = w_conv + j * 4u;
    float h0 = hist[0u * 8192u + j]; // t-9
    float h3 = hist[3u * 8192u + j]; // t-6
    float h6 = hist[6u * 8192u + j]; // t-3
    float cur = G_hat[j];            // t

    float conv_v = float(wc[0]) * h0 + float(wc[1]) * h3 + float(wc[2]) * h6 + float(wc[3]) * cur;
    R[j] += G[j] + silu_f(conv_v);

    // Shift 9-step history left by 1
    for (uint k = 0; k < 8; ++k) {
        hist[k * 8192u + j] = hist[(k + 1u) * 8192u + j];
    }
    hist[8u * 8192u + j] = cur;
}

// ============================================================================
// 6. Gated DeltaNet Kernels (30 Layers — Exact Qwen4 Math)
// ============================================================================

// Fused causal depthwise Conv1D (K=4, 8192 channels) + SiLU + L2-norm(Q, K), updating [3, 8192] conv state
// Launch: 64 TGs of 32 threads (1 SIMDgroup per 128-dim head: 0..15=Q, 16..31=K, 32..63=V)
kernel void gdn_conv1d_silu(
    device const float *qkv_in  [[buffer(0)]], // [8192] (first 8192 of qkvz[12288])
    device float       *cstate  [[buffer(1)]], // [3, 8192] (t-3, t-2, t-1)
    device const float *w_conv  [[buffer(2)]], // [8192, 4] (4 contiguous floats per ch)
    device float       *qkv_out [[buffer(3)]], // [8192]
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint h = tg_id * sgs_per_tg + simd_gid;
    if (h >= 64u) return;

    uint base = h * 128u;
    float4 s0  = ((device const float4 *)(cstate + 0u * 8192u + base))[lane];
    float4 s1  = ((device const float4 *)(cstate + 1u * 8192u + base))[lane];
    float4 s2  = ((device const float4 *)(cstate + 2u * 8192u + base))[lane];
    float4 cur = ((device const float4 *)(qkv_in + base))[lane];

    device const float4 *wc = (device const float4 *)(w_conv + (base + lane * 4u) * 4u);
    float4 c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
    float4 w0 = float4(c0.x, c1.x, c2.x, c3.x);
    float4 w1 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 w2 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 w3 = float4(c0.w, c1.w, c2.w, c3.w);

    float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));

    if (h < 32u) {
        float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
        y *= inv;
    }

    ((device float4 *)(qkv_out + base))[lane] = y;
    ((device float4 *)(cstate + 0u * 8192u + base))[lane] = s1;
    ((device float4 *)(cstate + 1u * 8192u + base))[lane] = s2;
    ((device float4 *)(cstate + 2u * 8192u + base))[lane] = cur;
}

// Register-resident Gated DeltaNet decode step (2 dv rows/SIMDgroup for 2x q/k reuse & ILP)
// State S stored as [32, 128, 128] where S[hv, dv, dk] -> row `dv` of head `hv` has 128 contiguous dk floats!
// Launch: gridTG=(32, 32, 1), tg=(64, 1, 1) (2 SIMDgroups/TG x 2 dv rows = 4 dv rows/TG); y=hv (0..31)
kernel void gdn_recurrence_decode(
    device const float *qkv        [[buffer(0)]], // Q[0:2048], K[2048:4096], V[4096:8192]
    device const float *beta_alpha [[buffer(1)]], // beta[0:32], alpha[32:64]
    device const float *ssm_a      [[buffer(2)]], // [32] (already -exp(A_log))
    device const float *dt_bias    [[buffer(3)]], // [32]
    device float       *S          [[buffer(4)]], // [32, 128, 128]
    device float       *o_out      [[buffer(5)]], // [32, 128]
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint dv0 = (tg_id.x * sgs_per_tg + simd_gid) * 2u; // 0..126 step 2
    uint hv  = tg_id.y;                                 // 0..31
    if (dv0 >= 128u || hv >= 32u) return;

    // CRITICAL GGUF INVARIANT: V-heads are tiled -> hk = hv % 16 (NOT hv / 2!)
    uint hk = hv & 15u;
    float beta  = sigmoid_f(beta_alpha[hv]);
    float decay = exp(ssm_a[hv] * softplus_f(beta_alpha[32u + hv] + dt_bias[hv]));
    float4 kv   = ((device const float4 *)(qkv + 2048u + hk * 128u))[lane];
    float4 qv   = ((device const float4 *)(qkv + hk * 128u))[lane];
    const float inv_sqrt_d = rsqrt(128.0f);

    device float *s0_ptr = S + (hv * 128u + dv0) * 128u;
    device float *s1_ptr = s0_ptr + 128u;
    float4 sv0 = ((device const float4 *)s0_ptr)[lane] * decay;
    float4 sv1 = ((device const float4 *)s1_ptr)[lane] * decay;
    float vv0  = qkv[4096u + hv * 128u + dv0];
    float vv1  = qkv[4096u + hv * 128u + dv0 + 1u];

    float pm0 = dot(sv0, kv);
    float pm1 = dot(sv1, kv);
    float m0  = simd_sum(pm0);
    float m1  = simd_sum(pm1);

    sv0 = fma(beta * (vv0 - m0), kv, sv0);
    sv1 = fma(beta * (vv1 - m1), kv, sv1);
    ((device float4 *)s0_ptr)[lane] = sv0;
    ((device float4 *)s1_ptr)[lane] = sv1;

    float po0 = dot(sv0, qv);
    float po1 = dot(sv1, qv);
    float o0  = simd_sum(po0) * inv_sqrt_d;
    float o1  = simd_sum(po1) * inv_sqrt_d;
    if (lane == 0u) {
        *((device float2 *)(o_out + hv * 128u + dv0)) = float2(o0, o1);
    }
}

// Fast manual BF16 <-> FP32 conversion (zero Apple8 software bfloat overhead; IEEE round-to-nearest-even)
inline float4 bf16x4_to_f32(ushort4 u) {
    return as_type<float4>(uint4(u) << 16);
}
inline ushort4 f32x4_to_bf16_rne(float4 v) {
    uint4 u = as_type<uint4>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort4(u >> 16);
}

// BF16-State GDN decode step (30 MiB S instead of 60 MiB -> 2x less state DRAM traffic, exact FP32 register math!)
kernel void gdn_recurrence_decode_bf16(
    device const float *qkv        [[buffer(0)]],
    device const float *beta_alpha [[buffer(1)]],
    device const float *ssm_a      [[buffer(2)]],
    device const float *dt_bias    [[buffer(3)]],
    device ushort      *S          [[buffer(4)]], // [32, 128, 128] BF16
    device float       *o_out      [[buffer(5)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint dv0 = (tg_id.x * sgs_per_tg + simd_gid) * 2u;
    uint hv  = tg_id.y;
    if (dv0 >= 128u || hv >= 32u) return;

    uint hk = hv & 15u;
    float beta  = sigmoid_f(beta_alpha[hv]);
    float decay = exp(ssm_a[hv] * softplus_f(beta_alpha[32u + hv] + dt_bias[hv]));
    float4 kv   = ((device const float4 *)(qkv + 2048u + hk * 128u))[lane];
    float4 qv   = ((device const float4 *)(qkv + hk * 128u))[lane];
    const float inv_sqrt_d = rsqrt(128.0f);

    device ushort *s0_ptr = S + (hv * 128u + dv0) * 128u;
    device ushort *s1_ptr = s0_ptr + 128u;
    float4 sv0 = bf16x4_to_f32(((device const ushort4 *)s0_ptr)[lane]) * decay;
    float4 sv1 = bf16x4_to_f32(((device const ushort4 *)s1_ptr)[lane]) * decay;
    float vv0  = qkv[4096u + hv * 128u + dv0];
    float vv1  = qkv[4096u + hv * 128u + dv0 + 1u];

    float m0  = simd_sum(dot(sv0, kv));
    float m1  = simd_sum(dot(sv1, kv));

    sv0 = fma(beta * (vv0 - m0), kv, sv0);
    sv1 = fma(beta * (vv1 - m1), kv, sv1);
    ((device ushort4 *)s0_ptr)[lane] = f32x4_to_bf16_rne(sv0);
    ((device ushort4 *)s1_ptr)[lane] = f32x4_to_bf16_rne(sv1);

    float o0  = simd_sum(dot(sv0, qv)) * inv_sqrt_d;
    float o1  = simd_sum(dot(sv1, qv)) * inv_sqrt_d;
    if (lane == 0u) {
        *((device float2 *)(o_out + hv * 128u + dv0)) = float2(o0, o1);
    }
}

// Per-head 128-dim RMSNorm (native 1-centered ssm_norm) * SIGMOID(z) [CRITICAL DIFF vs Qwen3.5!]
// Launch: 32 SIMDgroups (8 TGs of 128), 1 SIMDgroup per V-head
kernel void gdn_rmsnorm_sigmoid_gate(
    device const float *o_in     [[buffer(0)]], // [32, 128]
    device const float *qkvz     [[buffer(1)]], // Z starts at offset 8192
    device const float *ssm_norm [[buffer(2)]], // [128]
    device float       *y_out    [[buffer(3)]], // [4096]
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint hv = tg_id * 4 + simd_gid;
    if (hv >= 32) return;
    device const float *oh = o_in + hv * 128u;
    device const float *zh = qkvz + 8192u + hv * 128u;
    device float       *yh = y_out + hv * 128u;

    float4 ov = ((device const float4 *)oh)[lane];
    float ss = simd_sum(dot(ov, ov));
    float inv = rsqrt(ss / 128.0f + 1e-6f);

    float4 wv = ((device const float4 *)ssm_norm)[lane];
    float4 zv = ((device const float4 *)zh)[lane];
    float4 gv = float4(sigmoid_f(zv.x), sigmoid_f(zv.y), sigmoid_f(zv.z), sigmoid_f(zv.w));
    ((device float4 *)yh)[lane] = (ov * inv * wv) * gv;
}

// ============================================================================
// 7. QSA + Lightning Indexer + IMRoPE Kernels (10 Layers)
// ============================================================================

inline void apply_partial_neox_rope_64(thread float *v, uint pos) {
    // Text-only IMRoPE reduces to standard partial NeoX RoPE on dims [0..64), freq_base=1e7
    for (uint p = 0; p < 32; ++p) {
        float freq = fast::exp2(-0.72667177f * float(p));
        float theta = float(pos) * freq;
        float c = cos(theta);
        float s = sin(theta);
        float x0 = v[p];
        float x1 = v[p + 32];
        v[p]      = x0 * c - x1 * s;
        v[p + 32] = x0 * s + x1 * c;
    }
}

// Q/K RMSNorm + IMRoPE(64) + split interleaved Q_full[16,2,256] -> q_rot[16,256], gate[16,256]
// Also writes K_rot[2,256] and V[2,256] into FP16 KV cache at position `pos`!
// Launch: 18 SIMDgroups (5 TGs of 128): 0..15 = Q heads, 16..17 = K/V heads
kernel void qsa_qknorm_rope_kvstore(
    device const float *Q_full   [[buffer(0)]], // [16 * 512] interleaved [q(256), gate(256)]
    device const float *K_raw    [[buffer(1)]], // [2 * 256]
    device const float *V_raw    [[buffer(2)]], // [2 * 256]
    device const float *w_qnorm  [[buffer(3)]], // [256]
    device const float *w_knorm  [[buffer(4)]], // [256]
    device float       *Q_out    [[buffer(5)]], // [16 * 256]
    device float       *G_out    [[buffer(6)]], // [16 * 256]
    device half        *K_cache  [[buffer(7)]], // [max_ctx, 2, 256]
    device half        *V_cache  [[buffer(8)]], // [max_ctx, 2, 256]
    constant uint      &pos      [[buffer(9)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint idx = tg_id * 4 + simd_gid;
    if (idx >= 18) return;

    if (idx < 16) {
        // Q head idx: 256 dims -> 8 floats/lane
        device const float *qh = Q_full + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = Q_out + idx * 256u;
        device float *go = G_out + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256; i += 32) {
            float v = qh[i];
            ss += v * v;
            go[i] = gh[i];
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        // First 64 dims rotated in pairs (lane 0..31 handles pair p = lane -> dims p and p+32)
        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32] * inv * w_qnorm[lane + 32];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]      = x0 * c - x1 * s;
        qo[lane + 32] = x0 * s + x1 * c;

        // Remaining dims 64..255 unrotated
        for (uint i = 64 + lane; i < 256; i += 32) {
            qo[i] = qh[i] * inv * w_qnorm[i];
        }
    } else {
        uint kh_i = idx - 16; // 0 or 1
        device const float *kh = K_raw + kh_i * 256u;
        device const float *vh = V_raw + kh_i * 256u;
        device half *kc = K_cache + (pos * 2u + kh_i) * 256u;
        device half *vc = V_cache + (pos * 2u + kh_i) * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256; i += 32) {
            float v = kh[i];
            ss += v * v;
            vc[i] = half(vh[i]);
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane] * inv * w_knorm[lane];
        float x1 = kh[lane + 32] * inv * w_knorm[lane + 32];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        kc[lane]      = half(x0 * c - x1 * s);
        kc[lane + 32] = half(x0 * s + x1 * c);

        for (uint i = 64 + lane; i < 256; i += 32) {
            kc[i] = half(kh[i] * inv * w_knorm[i]);
        }
    }
}

// Exact Causal GQA Attention + Sigmoid Gate (16 Q heads, 2 KV heads, d=256, scale=1/16)
// Sprint G: 4-SIMDgroup Split-K FlashAttention with coalesced half4 loads + exact FP32 merge!
// Launch: gridTG = (16, 1, 1), tg = (128, 1, 1) (4 SIMDgroups/head)
kernel void qsa_attn_decode_dense(
    device const float *Q_rot   [[buffer(0)]], // [16, 256]
    device const float *G_attn  [[buffer(1)]], // [16, 256]
    device const half  *K_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *V_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device float       *out     [[buffer(4)]], // [16, 256]
    constant uint      &seq_len [[buffer(5)]], // pos + 1
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint hk = h >> 3; // 0 or 1
    device const float4 *qp = (device const float4 *)(Q_rot + h * 256u + lane * 8u);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const float scale = 0.0625f; // 1 / sqrt(256)

    for (uint t = simd_gid; t < seq_len; t += 4u) {
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float dot_p = dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]));
        float score = simd_sum(dot_p) * scale;

        float new_max = max(m_max, score);
        float exp_old = exp(m_max - new_max);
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
// 8. GPU Argmax over Vocab Logits (248,320 -> 1 uint token ID)
// ============================================================================

kernel void argmax_vocab_stage1(
    device const float *logits   [[buffer(0)]],
    device float       *part_val [[buffer(1)]], // [256]
    device uint        *part_idx [[buffer(2)]], // [256]
    constant uint      &vocab    [[buffer(3)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup float sh_s[8];
    threadgroup uint  sh_i[8];

    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    float sec_v  = -INFINITY;
    uint  best_i = 0;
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
    if (lane == 0) { sh_v[simd_gid] = wv; sh_s[simd_gid] = ws; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float v   = (lane < 8) ? sh_v[lane] : -INFINITY;
        float s   = (lane < 8) ? sh_s[lane] : -INFINITY;
        uint  idx = (lane < 8) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv  = simd_max(v);
        uint  fi  = simd_min((v == fv) ? idx : 0xFFFFFFFFu);
        float fs  = simd_max((idx == fi) ? s : v);
        if (lane == 0) {
            part_val[tg_id]        = fv;
            part_val[256u + tg_id] = fs;
            part_idx[tg_id]        = fi;
        }
    }
}

kernel void argmax_vocab_stage2(
    device const float *part_val [[buffer(0)]], // [512]: [0..255]=top1, [256..511]=top2
    device const uint  *part_idx [[buffer(1)]], // [256]
    device uint        *out_tok  [[buffer(2)]], // [2]: [0]=top1_idx, [1]=as_uint(top1 - top2)
    uint tid                     [[thread_position_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup float sh_s[8];
    threadgroup uint  sh_i[8];

    float v  = part_val[tid];
    float s2 = part_val[256u + tid];
    uint  i  = part_idx[tid];
    float wv = simd_max(v);
    uint  wi = simd_min((v == wv) ? i : 0xFFFFFFFFu);
    float ws = simd_max((i == wi) ? s2 : v);
    if (lane == 0) { sh_v[simd_gid] = wv; sh_s[simd_gid] = ws; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float sv = (lane < 8) ? sh_v[lane] : -INFINITY;
        float ss = (lane < 8) ? sh_s[lane] : -INFINITY;
        uint  si = (lane < 8) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(sv);
        uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
        float fs = simd_max((si == fi) ? ss : sv);
        if (lane == 0) {
            out_tok[0] = fi;
            out_tok[1] = as_type<uint>(fv - fs);
        }
    }
}


// ============================================================================
// 9. Batched Multi-Token (B >= 1), Embedded blk.40 Native MTP & QSA Indexer
// ============================================================================

// --- Batched Token Embedding Lookup (Q5_K, [2048, vocab]) -> R[B, 4, 2048] ---
// Launch: gridTG = (8, B, 1), tg = (256, 1, 1)
kernel void embed_q5_k_4stream_batch(
    device const block_q5_K *embd   [[buffer(0)]],
    device float            *R      [[buffer(1)]], // [B, 8192]
    device const uint       *tokens [[buffer(2)]], // [B]
    constant uint           &dim    [[buffer(3)]], // 2048
    uint2 gid                       [[thread_position_in_grid]])
{
    uint tid = gid.x;
    uint bi  = gid.y;
    if (tid >= dim) return;
    uint tok = tokens[bi];
    uint nb_per_row = dim / 256u;
    uint blk_idx = tid / 256u;
    uint in_blk  = tid & 255u;

    device const block_q5_K &b = embd[tok * nb_per_row + blk_idx];
    float d = float(b.d);
    float dmin = float(b.dmin);

    uint pair = in_blk / 64u;
    uint sub  = (in_blk & 63u) / 32u;
    uint l    = in_blk & 31u;
    uint is   = pair * 2u + sub;

    uchar sc, mn;
    get_scale_min_k4_dev(is, b.scales, sc, mn);

    uchar ql_byte = b.qs[pair * 32u + l];
    uchar qh_byte = b.qh[l];
    uint  q_low   = (sub == 0u) ? (ql_byte & 0xFu) : (ql_byte >> 4);
    uint  qh_bit  = (qh_byte >> is) & 1u;
    float val     = (d * float(sc)) * float(q_low + (qh_bit << 4)) - (dmin * float(mn));

    device float *Rb = R + bi * (dim * 4u);
    Rb[tid]           = val;
    Rb[tid + dim]     = val;
    Rb[tid + dim * 2] = val;
    Rb[tid + dim * 3] = val;
}

// --- Batched F32 GEMM (weight read ONCE per 7-token tile!) ---
// Launch: gridTG = ((M + 1) / 2, (B + 6) / 7, 1), tg = (64, 1, 1)
kernel void gemm_f32_batch(
    device const float *W    [[buffer(0)]],
    device const float *X    [[buffer(1)]], // [B, K]
    device float       *Y    [[buffer(2)]], // [B, M]
    constant uint4     &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row = tg_id.x * 2u + simd_gid;
    uint t0  = tg_id.y * 7u;
    if (row >= M || t0 >= B) return;
    uint bc = min(7u, B - t0);

    device const float4 *w4 = (device const float4 *)(W + row * K);
    uint k4 = K >> 2;
    device const float4 *x0 = (device const float4 *)(X + (t0 + 0u) * K);
    device const float4 *x1 = (device const float4 *)(X + min(t0 + 1u, B - 1u) * K);
    device const float4 *x2 = (device const float4 *)(X + min(t0 + 2u, B - 1u) * K);
    device const float4 *x3 = (device const float4 *)(X + min(t0 + 3u, B - 1u) * K);
    device const float4 *x4 = (device const float4 *)(X + min(t0 + 4u, B - 1u) * K);
    device const float4 *x5 = (device const float4 *)(X + min(t0 + 5u, B - 1u) * K);
    device const float4 *x6 = (device const float4 *)(X + min(t0 + 6u, B - 1u) * K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = w4[i];
        a0 += dot(wv, x0[i]);
        if (bc > 1u) a1 += dot(wv, x1[i]);
        if (bc > 2u) a2 += dot(wv, x2[i]);
        if (bc > 3u) a3 += dot(wv, x3[i]);
        if (bc > 4u) a4 += dot(wv, x4[i]);
        if (bc > 5u) a5 += dot(wv, x5[i]);
        if (bc > 6u) a6 += dot(wv, x6[i]);
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (bc > 4u) a4 = simd_sum(a4);
    if (bc > 5u) a5 = simd_sum(a5);
    if (bc > 6u) a6 = simd_sum(a6);
    if (lane == 0u) {
        Y[(t0 + 0u) * M + row] = a0;
        if (bc > 1u) Y[(t0 + 1u) * M + row] = a1;
        if (bc > 2u) Y[(t0 + 2u) * M + row] = a2;
        if (bc > 3u) Y[(t0 + 3u) * M + row] = a3;
        if (bc > 4u) Y[(t0 + 4u) * M + row] = a4;
        if (bc > 5u) Y[(t0 + 5u) * M + row] = a5;
        if (bc > 6u) Y[(t0 + 6u) * M + row] = a6;
    }
}

// --- Batched BF16 GEMM (weight read ONCE per 7-token tile!) ---
// Launch: gridTG = ((M + 3) / 4, (B + 6) / 7, 1), tg = (128, 1, 1)
kernel void gemm_bf16_batch(
    device const ushort *W    [[buffer(0)]],
    device const float  *X    [[buffer(1)]],
    device float        *Y    [[buffer(2)]],
    constant uint4      &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id               [[threadgroup_position_in_grid]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row = tg_id.x * 4u + simd_gid;
    uint t0  = tg_id.y * 7u;
    if (row >= M || t0 >= B) return;
    uint bc = min(7u, B - t0);

    device const ushort4 *w4 = (device const ushort4 *)(W + row * K);
    uint k4 = K >> 2;
    device const float4 *x0 = (device const float4 *)(X + (t0 + 0u) * K);
    device const float4 *x1 = (device const float4 *)(X + min(t0 + 1u, B - 1u) * K);
    device const float4 *x2 = (device const float4 *)(X + min(t0 + 2u, B - 1u) * K);
    device const float4 *x3 = (device const float4 *)(X + min(t0 + 3u, B - 1u) * K);
    device const float4 *x4 = (device const float4 *)(X + min(t0 + 4u, B - 1u) * K);
    device const float4 *x5 = (device const float4 *)(X + min(t0 + 5u, B - 1u) * K);
    device const float4 *x6 = (device const float4 *)(X + min(t0 + 6u, B - 1u) * K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        ushort4 u = w4[i];
        float4 wf = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
        a0 += dot(wf, x0[i]);
        if (bc > 1u) a1 += dot(wf, x1[i]);
        if (bc > 2u) a2 += dot(wf, x2[i]);
        if (bc > 3u) a3 += dot(wf, x3[i]);
        if (bc > 4u) a4 += dot(wf, x4[i]);
        if (bc > 5u) a5 += dot(wf, x5[i]);
        if (bc > 6u) a6 += dot(wf, x6[i]);
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (bc > 4u) a4 = simd_sum(a4);
    if (bc > 5u) a5 = simd_sum(a5);
    if (bc > 6u) a6 = simd_sum(a6);
    if (lane == 0u) {
        Y[(t0 + 0u) * M + row] = a0;
        if (bc > 1u) Y[(t0 + 1u) * M + row] = a1;
        if (bc > 2u) Y[(t0 + 2u) * M + row] = a2;
        if (bc > 3u) Y[(t0 + 3u) * M + row] = a3;
        if (bc > 4u) Y[(t0 + 4u) * M + row] = a4;
        if (bc > 5u) Y[(t0 + 5u) * M + row] = a5;
        if (bc > 6u) Y[(t0 + 6u) * M + row] = a6;
    }
}

// --- Batched Q8_0 GEMM (weight read ONCE per 4-token tile, NR=2, NSG=2 -> 4 rows/TG, zero array spills!) ---
// Launch: gridTG = ((M + 3) / 4, (B + 3) / 4, 1), tg = (64, 1, 1)
kernel void gemm_q8_0_batch(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row0 = (tg_id.x * 2u + simd_gid) * 2u;
    uint t0   = tg_id.y * 4u;
    if (row0 >= M || t0 >= B) return;
    uint bc = min(4u, B - t0);
    uint nb = K >> 5;
    uint r1 = min(row0 + 1u, M - 1u);

    device const block_q8_0 *w0 = W + row0 * nb;
    device const block_q8_0 *w1 = W + r1 * nb;
    uint b_lane = lane >> 2;
    uint sub    = (lane & 3u) << 3;
    uint x0 = (t0 + 0u) * K;
    uint x1 = (t0 + 1u) * K;
    uint x2 = (t0 + 2u) * K;
    uint x3 = (t0 + 3u) * K;

    float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
    float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;

    for (uint ib = b_lane; ib < nb; ib += 8u) {
        uint xoff = (ib << 5) + sub;
        device const block_q8_0 &ba = w0[ib];
        float da = float(ba.d);
        float4 qa0 = float4(*(device const packed_char4 *)(ba.qs + sub)) * da;
        float4 qa1 = float4(*(device const packed_char4 *)(ba.qs + sub + 4)) * da;

        device const block_q8_0 &bb = w1[ib];
        float db = float(bb.d);
        float4 qb0 = float4(*(device const packed_char4 *)(bb.qs + sub)) * db;
        float4 qb1 = float4(*(device const packed_char4 *)(bb.qs + sub + 4)) * db;

        {
            device const float4 *xp = (device const float4 *)(X + x0 + xoff);
            float4 xv0 = xp[0], xv1 = xp[1];
            a00 += dot(qa0, xv0) + dot(qa1, xv1);
            a10 += dot(qb0, xv0) + dot(qb1, xv1);
        }
        if (bc > 1u) {
            device const float4 *xp = (device const float4 *)(X + x1 + xoff);
            float4 xv0 = xp[0], xv1 = xp[1];
            a01 += dot(qa0, xv0) + dot(qa1, xv1);
            a11 += dot(qb0, xv0) + dot(qb1, xv1);
        }
        if (bc > 2u) {
            device const float4 *xp = (device const float4 *)(X + x2 + xoff);
            float4 xv0 = xp[0], xv1 = xp[1];
            a02 += dot(qa0, xv0) + dot(qa1, xv1);
            a12 += dot(qb0, xv0) + dot(qb1, xv1);
        }
        if (bc > 3u) {
            device const float4 *xp = (device const float4 *)(X + x3 + xoff);
            float4 xv0 = xp[0], xv1 = xp[1];
            a03 += dot(qa0, xv0) + dot(qa1, xv1);
            a13 += dot(qb0, xv0) + dot(qb1, xv1);
        }
    }
    a00 = simd_sum(a00); a10 = simd_sum(a10);
    if (bc > 1u) { a01 = simd_sum(a01); a11 = simd_sum(a11); }
    if (bc > 2u) { a02 = simd_sum(a02); a12 = simd_sum(a12); }
    if (bc > 3u) { a03 = simd_sum(a03); a13 = simd_sum(a13); }
    if (lane == 0u) {
        Y[(t0 + 0u) * M + row0] = a00;
        if (row0 + 1u < M) Y[(t0 + 0u) * M + row0 + 1u] = a10;
        if (bc > 1u) {
            Y[(t0 + 1u) * M + row0] = a01;
            if (row0 + 1u < M) Y[(t0 + 1u) * M + row0 + 1u] = a11;
        }
        if (bc > 2u) {
            Y[(t0 + 2u) * M + row0] = a02;
            if (row0 + 1u < M) Y[(t0 + 2u) * M + row0 + 1u] = a12;
        }
        if (bc > 3u) {
            Y[(t0 + 3u) * M + row0] = a03;
            if (row0 + 1u < M) Y[(t0 + 3u) * M + row0 + 1u] = a13;
        }
    }
}

// --- Batched Q4_K GEMM (L1-resident outer-t around exact gemv_q4_k -> 100% bit-exact!) ---
// Launch: gridTG = ((M + 3) / 4, (B + 3) / 4, 1), tg = (64, 1, 1)
kernel void gemm_q4_k_batch(
    device const block_q4_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row0 = (tg_id.x * 2u + simd_gid) * 2u;
    uint t0   = tg_id.y * 4u;
    if (row0 >= M || t0 >= B) return;
    uint bc = min(4u, B - t0);
    uint nb = K >> 8;

    uint ix = lane & 7u, iq = (lane >> 3) & 1u, ir = (lane >> 4) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;

    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q4_K *w0 = W + row0 * nb;
    device const block_q4_K *w1 = W + r1 * nb;

    for (uint t = 0u; t < bc; ++t) {
        float sumf0 = 0.0f, sumf1 = 0.0f;
        device const float *y1 = X + (t0 + t) * K + ix * 256u + y_offset;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float4 *y1v = (device const float4 *)y1;
            float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
            float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
            float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
            float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

            float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
            float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
            float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
            float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

            #define Q4KB_ROW(W_PTR, ACC) { \
                device const block_q4_K &b = W_PTR[ib]; \
                device const ushort *a = (device const ushort *)b.scales + iq; \
                ushort sc0 = a[0] & kmask1, sc1 = a[2] & kmask1; \
                ushort sc2 = (a[4] & kmask2) | ((a[0] & kmask3) >> 2); \
                ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
                uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
                float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu))) \
                         + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu))); \
                float a1 = dot(ym0, float4(as_type<uchar4>(q1.x & 0xF0F0F0F0u))) + dot(ym1, float4(as_type<uchar4>(q1.y & 0xF0F0F0F0u))) \
                         + dot(ym2, float4(as_type<uchar4>(q1.z & 0xF0F0F0F0u))) + dot(ym3, float4(as_type<uchar4>(q1.w & 0xF0F0F0F0u))); \
                uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
                float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu))) \
                         + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu))); \
                float a3 = dot(yn0, float4(as_type<uchar4>(q2.x & 0xF0F0F0F0u))) + dot(yn1, float4(as_type<uchar4>(q2.y & 0xF0F0F0F0u))) \
                         + dot(yn2, float4(as_type<uchar4>(q2.z & 0xF0F0F0F0u))) + dot(yn3, float4(as_type<uchar4>(q2.w & 0xF0F0F0F0u))); \
                float p0 = fma(float(sc2 & 0xFFu), a2, float(sc0 & 0xFFu) * a0); \
                float p1 = fma(float(sc2 >> 8),    a3, float(sc0 >> 8)    * a1); \
                float pm = fma(float(sc3 >> 8), sumy3, fma(float(sc3 & 0xFFu), sumy2, fma(float(sc1 >> 8), sumy1, float(sc1 & 0xFFu) * sumy0))); \
                ACC = fma(float(b.d), fma(0.0625f, p1, p0), fma(-float(b.dmin), pm, ACC)); \
            }
            Q4KB_ROW(w0, sumf0)
            Q4KB_ROW(w1, sumf1)
            #undef Q4KB_ROW
            y1 += 2048u;
        }
        sumf0 = simd_sum(sumf0);
        sumf1 = simd_sum(sumf1);
        if (lane == 0u) {
            Y[(t0 + t) * M + row0] = sumf0;
            if (row0 + 1u < M) Y[(t0 + t) * M + row0 + 1u] = sumf1;
        }
    }
}

// --- Batched Q5_K GEMM (L1-resident outer-t around exact gemv_q5_k -> 100% bit-exact!) ---
// Launch: gridTG = ((M + 3) / 4, (B + 3) / 4, 1), tg = (64, 1, 1)
kernel void gemm_q5_k_batch(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row0 = (tg_id.x * 2u + simd_gid) * 2u;
    uint t0   = tg_id.y * 4u;
    if (row0 >= M || t0 >= B) return;
    uint bc = min(4u, B - t0);
    uint nb = K >> 8;

    uint ix = lane & 7u, iq = (lane >> 3) & 1u, ir = (lane >> 4) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh0 = 2u * iq, sh1 = sh0 + 1u, sh2 = sh0 + 4u, sh3 = sh0 + 5u;

    uint r1 = min(row0 + 1u, M - 1u);
    device const block_q5_K *w0 = W + row0 * nb;
    device const block_q5_K *w1 = W + r1 * nb;

    for (uint t = 0u; t < bc; ++t) {
        float sumf0 = 0.0f, sumf1 = 0.0f;
        device const float *y1 = X + (t0 + t) * K + ix * 256u + y_offset;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float4 *y1v = (device const float4 *)y1;
            float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
            float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
            float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
            float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

            float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
            float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
            float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
            float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

            #define Q5KB_ROW(W_PTR, ACC) { \
                device const block_q5_K &b = W_PTR[ib]; \
                device const ushort *a = (device const ushort *)b.scales + iq; \
                ushort sc0 = a[0] & kmask1, sc1 = a[2] & kmask1; \
                ushort sc2 = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2); \
                ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
                uint4 qh = *(device const uint4 *)(b.qh + l0); \
                uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
                float a0 = dot(yl0, float4(as_type<uchar4>((q1.x & 0x0F0F0F0Fu) | (((qh.x >> sh0) & 0x01010101u) << 4)))) \
                         + dot(yl1, float4(as_type<uchar4>((q1.y & 0x0F0F0F0Fu) | (((qh.y >> sh0) & 0x01010101u) << 4)))) \
                         + dot(yl2, float4(as_type<uchar4>((q1.z & 0x0F0F0F0Fu) | (((qh.z >> sh0) & 0x01010101u) << 4)))) \
                         + dot(yl3, float4(as_type<uchar4>((q1.w & 0x0F0F0F0Fu) | (((qh.w >> sh0) & 0x01010101u) << 4)))); \
                float a1 = dot(ym0, float4(as_type<uchar4>(((q1.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh1) & 0x01010101u) << 4)))) \
                         + dot(ym1, float4(as_type<uchar4>(((q1.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh1) & 0x01010101u) << 4)))) \
                         + dot(ym2, float4(as_type<uchar4>(((q1.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> sh1) & 0x01010101u) << 4)))) \
                         + dot(ym3, float4(as_type<uchar4>(((q1.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> sh1) & 0x01010101u) << 4)))); \
                uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
                float a2 = dot(yh0, float4(as_type<uchar4>((q2.x & 0x0F0F0F0Fu) | (((qh.x >> sh2) & 0x01010101u) << 4)))) \
                         + dot(yh1, float4(as_type<uchar4>((q2.y & 0x0F0F0F0Fu) | (((qh.y >> sh2) & 0x01010101u) << 4)))) \
                         + dot(yh2, float4(as_type<uchar4>((q2.z & 0x0F0F0F0Fu) | (((qh.z >> sh2) & 0x01010101u) << 4)))) \
                         + dot(yh3, float4(as_type<uchar4>((q2.w & 0x0F0F0F0Fu) | (((qh.w >> sh2) & 0x01010101u) << 4)))); \
                float a3 = dot(yn0, float4(as_type<uchar4>(((q2.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh3) & 0x01010101u) << 4)))) \
                         + dot(yn1, float4(as_type<uchar4>(((q2.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh3) & 0x01010101u) << 4)))) \
                         + dot(yn2, float4(as_type<uchar4>(((q2.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> sh3) & 0x01010101u) << 4)))) \
                         + dot(yn3, float4(as_type<uchar4>(((q2.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> sh3) & 0x01010101u) << 4)))); \
                ACC += float(b.d) * (float(sc0 & 0xFFu) * a0 + float(sc0 >> 8) * a1 + float(sc2 & 0xFFu) * a2 + float(sc2 >> 8) * a3) \
                     - float(b.dmin) * (float(sc1 & 0xFFu) * sumy0 + float(sc1 >> 8) * sumy1 + float(sc3 & 0xFFu) * sumy2 + float(sc3 >> 8) * sumy3); \
            }
            Q5KB_ROW(w0, sumf0)
            Q5KB_ROW(w1, sumf1)
            #undef Q5KB_ROW
            y1 += 2048u;
        }
        sumf0 = simd_sum(sumf0);
        sumf1 = simd_sum(sumf1);
        if (lane == 0u) {
            Y[(t0 + t) * M + row0] = sumf0;
            if (row0 + 1u < M) Y[(t0 + t) * M + row0 + 1u] = sumf1;
        }
    }
}

// --- Batched Q6_K GEMM (L1-resident outer-t around 4-blk-in-flight Q6_K -> 240+ GB/s!) ---
// Launch: gridTG = ((M + 7) / 8, (B + 3) / 4, 1), tg = (128, 1, 1)
kernel void gemm_q6_k_batch(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row0 = (tg_id.x * 4u + simd_gid) * 2u;
    uint t0   = tg_id.y * 4u;
    if (row0 >= M || t0 >= B) return;
    uint bc = min(4u, B - t0);
    uint nb = K >> 8;
    uint r1 = min(row0 + 1u, M - 1u);

    device const block_q6_K *w0 = W + row0 * nb;
    device const block_q6_K *w1 = W + r1 * nb;
    uint ix = lane >> 3;          // 0..3 (4 blocks in flight!)
    uint l4 = lane & 7u;          // 0..7
    uint il = l4 << 2;            // 0, 4, 8, ..., 28
    uint is = l4 >> 2;            // 0 or 1

    for (uint t = 0u; t < bc; ++t) {
        float acc0 = 0.0f, acc1 = 0.0f;
        uint xt = (t0 + t) * K + il;
        for (uint ib = ix; ib < nb; ib += 4u) {
            #pragma unroll
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                uint ql_off = half_i * 64u + il;
                uint qh_off = half_i * 32u + il;
                uint sc_off = half_i * 8u + is;
                device const float4 *xp = (device const float4 *)(X + xt + (ib << 8) + (half_i << 7));
                float4 xv0 = xp[0], xv1 = xp[8], xv2 = xp[16], xv3 = xp[24];
                float m32_0 = -32.0f * ((xv0.x + xv0.y) + (xv0.z + xv0.w));
                float m32_1 = -32.0f * ((xv1.x + xv1.y) + (xv1.z + xv1.w));
                float m32_2 = -32.0f * ((xv2.x + xv2.y) + (xv2.z + xv2.w));
                float m32_3 = -32.0f * ((xv3.x + xv3.y) + (xv3.z + xv3.w));

                #define Q6KB_ROW(W_PTR, ACC) { \
                    device const block_q6_K &b = W_PTR[ib]; \
                    uint ql0 = as_type<uint>(*(device const packed_ushort2 *)(b.ql + ql_off)); \
                    uint ql1 = as_type<uint>(*(device const packed_ushort2 *)(b.ql + ql_off + 32u)); \
                    uint qhv = as_type<uint>(*(device const packed_ushort2 *)(b.qh + qh_off)); \
                    float4 q1 = float4(as_type<uchar4>((ql0 & 0x0F0F0F0Fu) | ((qhv << 4) & 0x30303030u))); \
                    float4 q2 = float4(as_type<uchar4>((ql1 & 0x0F0F0F0Fu) | ((qhv << 2) & 0x30303030u))); \
                    float4 q3 = float4(as_type<uchar4>(((ql0 >> 4) & 0x0F0F0F0Fu) | (qhv & 0x30303030u))); \
                    float4 q4 = float4(as_type<uchar4>(((ql1 >> 4) & 0x0F0F0F0Fu) | ((qhv >> 2) & 0x30303030u))); \
                    float d0 = fma(q1.w, xv0.w, fma(q1.z, xv0.z, fma(q1.y, xv0.y, fma(q1.x, xv0.x, m32_0)))); \
                    float d1 = fma(q2.w, xv1.w, fma(q2.z, xv1.z, fma(q2.y, xv1.y, fma(q2.x, xv1.x, m32_1)))); \
                    float d2 = fma(q3.w, xv2.w, fma(q3.z, xv2.z, fma(q3.y, xv2.y, fma(q3.x, xv2.x, m32_2)))); \
                    float d3 = fma(q4.w, xv3.w, fma(q4.z, xv3.z, fma(q4.y, xv3.y, fma(q4.x, xv3.x, m32_3)))); \
                    float s = fma(float(b.scales[sc_off + 6]), d3, \
                              fma(float(b.scales[sc_off + 4]), d2, \
                              fma(float(b.scales[sc_off + 2]), d1, float(b.scales[sc_off + 0]) * d0))); \
                    ACC = fma(float(b.d), s, ACC); \
                }
                Q6KB_ROW(w0, acc0)
                Q6KB_ROW(w1, acc1)
                #undef Q6KB_ROW
            }
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            Y[(t0 + t) * M + row0] = acc0;
            if (row0 + 1u < M) Y[(t0 + t) * M + row0 + 1u] = acc1;
        }
    }
}

// --- Sprint H: Low-register 1x-dequant Q6_K GEMM for B <= 5 (beats outer-t by 22-36%!) ---
// Launch: gridTG = ((M + 3) / 4, (B + 4) / 5, 1), tg = (128, 1, 1)
kernel void gemm_q6_k_b5(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row = tg_id.x * 4u + simd_gid;
    uint t0  = tg_id.y * 5u;
    if (row >= M || t0 >= B) return;
    uint bc = min(5u, B - t0);
    uint nb = K >> 8;

    device const block_q6_K *w0 = W + row * nb;
    uint ix = lane >> 3;          // 0..3 (4 blocks in flight!)
    uint l4 = lane & 7u;          // 0..7
    uint il = l4 << 2;            // 0..28
    uint is = l4 >> 2;            // 0 or 1

    uint xbase = t0 * K + il;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;

    for (uint ib = ix; ib < nb; ib += 4u) {
        device const block_q6_K &b = w0[ib];
        float bd = float(b.d);
        #pragma unroll
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            uint ql_off = half_i * 64u + il;
            uint qh_off = half_i * 32u + il;
            uint sc_off = half_i * 8u + is;
            uint ql0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off)));
            uint ql1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off + 32u)));
            uint qhv = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off)));
            uint blk_x = xbase + (ib << 8) + (half_i << 7);

            {
                float4 w1 = (float4(as_type<uchar4>((ql0 & 0x0F0F0F0Fu) | (((qhv >> 0) & 0x03030303u) << 4))) - 32.0f) * (bd * float(b.scales[sc_off + 0]));
                float4 w2 = (float4(as_type<uchar4>((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4))) - 32.0f) * (bd * float(b.scales[sc_off + 2]));
                { device const float4 *xp = (device const float4 *)(X + blk_x);         a0 += dot(w1, xp[0]) + dot(w2, xp[8]); }
                if (bc > 1u) { device const float4 *xp = (device const float4 *)(X + blk_x + K);     a1 += dot(w1, xp[0]) + dot(w2, xp[8]); }
                if (bc > 2u) { device const float4 *xp = (device const float4 *)(X + blk_x + 2u*K);  a2 += dot(w1, xp[0]) + dot(w2, xp[8]); }
                if (bc > 3u) { device const float4 *xp = (device const float4 *)(X + blk_x + 3u*K);  a3 += dot(w1, xp[0]) + dot(w2, xp[8]); }
                if (bc > 4u) { device const float4 *xp = (device const float4 *)(X + blk_x + 4u*K);  a4 += dot(w1, xp[0]) + dot(w2, xp[8]); }
            }
            {
                float4 w3 = (float4(as_type<uchar4>(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4))) - 32.0f) * (bd * float(b.scales[sc_off + 4]));
                float4 w4 = (float4(as_type<uchar4>(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4))) - 32.0f) * (bd * float(b.scales[sc_off + 6]));
                { device const float4 *xp = (device const float4 *)(X + blk_x);         a0 += dot(w3, xp[16]) + dot(w4, xp[24]); }
                if (bc > 1u) { device const float4 *xp = (device const float4 *)(X + blk_x + K);     a1 += dot(w3, xp[16]) + dot(w4, xp[24]); }
                if (bc > 2u) { device const float4 *xp = (device const float4 *)(X + blk_x + 2u*K);  a2 += dot(w3, xp[16]) + dot(w4, xp[24]); }
                if (bc > 3u) { device const float4 *xp = (device const float4 *)(X + blk_x + 3u*K);  a3 += dot(w3, xp[16]) + dot(w4, xp[24]); }
                if (bc > 4u) { device const float4 *xp = (device const float4 *)(X + blk_x + 4u*K);  a4 += dot(w3, xp[16]) + dot(w4, xp[24]); }
            }
        }
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (bc > 4u) a4 = simd_sum(a4);
    if (lane == 0u) {
        Y[(t0 + 0u) * M + row] = a0;
        if (bc > 1u) Y[(t0 + 1u) * M + row] = a1;
        if (bc > 2u) Y[(t0 + 2u) * M + row] = a2;
        if (bc > 3u) Y[(t0 + 3u) * M + row] = a3;
        if (bc > 4u) Y[(t0 + 4u) * M + row] = a4;
    }
}

// --- Batched Fused HC Down+Inject + SiLU (Q8_0, K=8192, M=256 or 260, B_TILE=8, 2 SGs/row = 16 blks!) ---
// Launch: gridTG = (out_m, (B + 7) / 8, 1), tg = (64, 1, 1)
kernel void hc_down_inject_silu_q8_0_batch(
    device const block_q8_0 *W      [[buffer(0)]],
    device const float      *x_hat  [[buffer(1)]], // [B, 8192]
    device float            *lo     [[buffer(2)]], // [B, 256]
    device float            *inject [[buffer(3)]], // [B, 4]
    constant uint2          &params [[buffer(4)]], // (out_m, B)
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    ushort simd_gid                 [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sh[8];
    uint out_m = params.x, B = params.y;
    uint row = tg_id.x;
    uint t0  = tg_id.y * 8u;
    if (row >= out_m || t0 >= B) return;
    uint bc = min(8u, B - t0);

    device const block_q8_0 *w = W + row * 256u;
    uint b_lane = (simd_gid * 8u) + (lane >> 2); // 0..15 (16 blocks in flight per row!)
    uint sub    = (lane & 3u) << 3;
    uint xb     = t0 * 8192u;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    for (uint ib = b_lane; ib < 256u; ib += 16u) {
        device const block_q8_0 &b = w[ib];
        float d = float(b.d);
        float4 q0 = float4(*(device const packed_char4 *)(b.qs + sub)) * d;
        float4 q1 = float4(*(device const packed_char4 *)(b.qs + sub + 4)) * d;
        uint xoff = xb + (ib << 5) + sub;
        { device const float4 *xp = (device const float4 *)(x_hat + xoff);             a0 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 1u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 8192u);  a1 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 2u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 16384u); a2 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 3u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 24576u); a3 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 4u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 32768u); a4 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 5u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 40960u); a5 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 6u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 49152u); a6 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        if (bc > 7u) { device const float4 *xp = (device const float4 *)(x_hat + xoff + 57344u); a7 += dot(q0, xp[0]) + dot(q1, xp[1]); }
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (bc > 4u) a4 = simd_sum(a4);
    if (bc > 5u) a5 = simd_sum(a5);
    if (bc > 6u) a6 = simd_sum(a6);
    if (bc > 7u) a7 = simd_sum(a7);
    if (simd_gid == 1u && lane == 0u) {
        sh[0] = a0; sh[1] = a1; sh[2] = a2; sh[3] = a3; sh[4] = a4; sh[5] = a5; sh[6] = a6; sh[7] = a7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u && lane == 0u) {
        #define WRITE_HC_DN(IDX, VAL) { float v = 0.25f * ((VAL) + sh[IDX]); if (row < 256u) lo[(t0 + (IDX)) * 256u + row] = silu_f(v); else inject[(t0 + (IDX)) * 4u + (row - 256u)] = v; }
        WRITE_HC_DN(0u, a0)
        if (bc > 1u) WRITE_HC_DN(1u, a1)
        if (bc > 2u) WRITE_HC_DN(2u, a2)
        if (bc > 3u) WRITE_HC_DN(3u, a3)
        if (bc > 4u) WRITE_HC_DN(4u, a4)
        if (bc > 5u) WRITE_HC_DN(5u, a5)
        if (bc > 6u) WRITE_HC_DN(6u, a6)
        if (bc > 7u) WRITE_HC_DN(7u, a7)
        #undef WRITE_HC_DN
    }
}

// --- Batched Fused HC Up (Q6_K) + Gate Collapse (B_TILE=8, scalar accumulators, maxT=1024!) ---
// Launch: gridTG = (2048 / 4, (B + 7) / 8, 1), tg = (128, 1, 1)
kernel void hc_up_collapse_q6_k_batch(
    device const block_q6_K *W_up  [[buffer(0)]],
    device const float      *lo    [[buffer(1)]], // [B, 256]
    device const float      *x_hat [[buffer(2)]], // [B, 8192]
    device float            *mixed [[buffer(3)]], // [B, 2048]
    constant uint           &B     [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint d  = tg_id.x * 4u + simd_gid;
    uint t0 = tg_id.y * 8u;
    if (d >= 2048u || t0 >= B) return;
    uint bc = min(8u, B - t0);

    uint l = lane, is = l >> 4;
    uint lbase = t0 * 256u + l;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        device const block_q6_K &b = W_up[s * 2048u + d];
        float bd = float(b.d);
        uchar ql0a = b.ql[l], ql1a = b.ql[l + 32u], qhva = b.qh[l];
        float wa0 = bd * float(b.scales[is + 0]) * float(int((ql0a & 0xFu) | (((qhva >> 0) & 3u) << 4)) - 32);
        float wa1 = bd * float(b.scales[is + 2]) * float(int((ql1a & 0xFu) | (((qhva >> 2) & 3u) << 4)) - 32);
        float wa2 = bd * float(b.scales[is + 4]) * float(int((ql0a >> 4)   | (((qhva >> 4) & 3u) << 4)) - 32);
        float wa3 = bd * float(b.scales[is + 6]) * float(int((ql1a >> 4)   | (((qhva >> 6) & 3u) << 4)) - 32);

        uchar ql0b = b.ql[64u + l], ql1b = b.ql[96u + l], qhvb = b.qh[32u + l];
        float wb0 = bd * float(b.scales[8u + is + 0]) * float(int((ql0b & 0xFu) | (((qhvb >> 0) & 3u) << 4)) - 32);
        float wb1 = bd * float(b.scales[8u + is + 2]) * float(int((ql1b & 0xFu) | (((qhvb >> 2) & 3u) << 4)) - 32);
        float wb2 = bd * float(b.scales[8u + is + 4]) * float(int((ql0b >> 4)   | (((qhvb >> 4) & 3u) << 4)) - 32);
        float wb3 = bd * float(b.scales[8u + is + 6]) * float(int((ql1b >> 4)   | (((qhvb >> 6) & 3u) << 4)) - 32);

        #define HCUP_STEP(IDX, ACC) { \
            device const float *lt = lo + lbase + (IDX) * 256u; \
            float gs = simd_sum(wa0*lt[0] + wa1*lt[32] + wa2*lt[64] + wa3*lt[96] + wb0*lt[128] + wb1*lt[160] + wb2*lt[192] + wb3*lt[224]); \
            if (lane == 0u) (ACC) += x_hat[(t0 + (IDX)) * 8192u + s * 2048u + d] * sigmoid_f(gs); \
        }
        HCUP_STEP(0u, s0)
        if (bc > 1u) HCUP_STEP(1u, s1)
        if (bc > 2u) HCUP_STEP(2u, s2)
        if (bc > 3u) HCUP_STEP(3u, s3)
        if (bc > 4u) HCUP_STEP(4u, s4)
        if (bc > 5u) HCUP_STEP(5u, s5)
        if (bc > 6u) HCUP_STEP(6u, s6)
        if (bc > 7u) HCUP_STEP(7u, s7)
        #undef HCUP_STEP
    }
    if (lane == 0u) {
        mixed[(t0 + 0u) * 2048u + d] = 0.25f * s0;
        if (bc > 1u) mixed[(t0 + 1u) * 2048u + d] = 0.25f * s1;
        if (bc > 2u) mixed[(t0 + 2u) * 2048u + d] = 0.25f * s2;
        if (bc > 3u) mixed[(t0 + 3u) * 2048u + d] = 0.25f * s3;
        if (bc > 4u) mixed[(t0 + 4u) * 2048u + d] = 0.25f * s4;
        if (bc > 5u) mixed[(t0 + 5u) * 2048u + d] = 0.25f * s5;
        if (bc > 6u) mixed[(t0 + 6u) * 2048u + d] = 0.25f * s6;
        if (bc > 7u) mixed[(t0 + 7u) * 2048u + d] = 0.25f * s7;
    }
}

// Batched fallback HC gate-collapse (used when output_hc_up is Q8_0 / Q5_K instead of Q6_K!)
// Launch: gridTG = (2048 / 256, B, 1), tg = (256, 1, 1)
kernel void hc_gate_collapse_batch(
    device const float *x_hat [[buffer(0)]], // [B, 8192]
    device const float *g     [[buffer(1)]], // [B, 8192]
    device float       *mixed [[buffer(2)]], // [B, 2048]
    uint2 gid                 [[thread_position_in_grid]])
{
    uint d  = gid.x;
    uint bi = gid.y;
    if (d >= 2048u) return;
    uint base = bi * 8192u;
    float s = 0.0f;
    for (uint k = 0; k < 4u; ++k) {
        uint idx = base + k * 2048u + d;
        s += x_hat[idx] * sigmoid_f(g[idx]);
    }
    mixed[bi * 2048u + d] = 0.25f * s;
}

// --- Batched Fused Shared Expert Gate+Up+SwiGLU (Q8_0, [2048, 512], B_TILE=8!) ---
// Launch: gridTG = (512 / 4, (B + 7) / 8, 1), tg = (128, 1, 1) -> 4 rows/TG
kernel void shexp_fused_gate_up_swiglu_q8_0_batch(
    device const block_q8_0 *W_gate [[buffer(0)]],
    device const block_q8_0 *W_up   [[buffer(1)]],
    device const float      *X      [[buffer(2)]], // [B, 2048]
    device float            *H      [[buffer(3)]], // [B, 512]
    constant uint           &B      [[buffer(4)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    ushort simd_gid                 [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint row = tg_id.x * 4u + simd_gid;
    uint t0  = tg_id.y * 8u;
    if (row >= 512u || t0 >= B) return;
    uint bc = min(8u, B - t0);

    device const block_q8_0 *wg = W_gate + row * 64u;
    device const block_q8_0 *wu = W_up   + row * 64u;
    uint b_lane = lane >> 2, sub = (lane & 3u) << 3;
    uint xb = t0 * 2048u;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f, u4 = 0.f, u5 = 0.f, u6 = 0.f, u7 = 0.f;

    for (uint ib = b_lane; ib < 64u; ib += 8u) {
        device const block_q8_0 &bg = wg[ib];
        float dg = float(bg.d);
        float4 qg0 = float4(*(device const packed_char4 *)(bg.qs + sub)) * dg;
        float4 qg1 = float4(*(device const packed_char4 *)(bg.qs + sub + 4)) * dg;

        device const block_q8_0 &bu = wu[ib];
        float du = float(bu.d);
        float4 qu0 = float4(*(device const packed_char4 *)(bu.qs + sub)) * du;
        float4 qu1 = float4(*(device const packed_char4 *)(bu.qs + sub + 4)) * du;

        uint xoff = xb + (ib << 5) + sub;
        #define SHEXP_T(IDX, GA, UA) { \
            device const float4 *xp = (device const float4 *)(X + xoff + (IDX) * 2048u); \
            float4 xv0 = xp[0], xv1 = xp[1]; \
            (GA) += dot(qg0, xv0) + dot(qg1, xv1); \
            (UA) += dot(qu0, xv0) + dot(qu1, xv1); \
        }
        SHEXP_T(0u, g0, u0)
        if (bc > 1u) SHEXP_T(1u, g1, u1)
        if (bc > 2u) SHEXP_T(2u, g2, u2)
        if (bc > 3u) SHEXP_T(3u, g3, u3)
        if (bc > 4u) SHEXP_T(4u, g4, u4)
        if (bc > 5u) SHEXP_T(5u, g5, u5)
        if (bc > 6u) SHEXP_T(6u, g6, u6)
        if (bc > 7u) SHEXP_T(7u, g7, u7)
        #undef SHEXP_T
    }
    #define SHEXP_W(IDX, GA, UA) { float g = simd_sum(GA), u = simd_sum(UA); if (lane == 0u) H[(t0 + (IDX)) * 512u + row] = silu_f(g) * u; }
    SHEXP_W(0u, g0, u0)
    if (bc > 1u) SHEXP_W(1u, g1, u1)
    if (bc > 2u) SHEXP_W(2u, g2, u2)
    if (bc > 3u) SHEXP_W(3u, g3, u3)
    if (bc > 4u) SHEXP_W(4u, g4, u4)
    if (bc > 5u) SHEXP_W(5u, g5, u5)
    if (bc > 6u) SHEXP_W(6u, g6, u6)
    if (bc > 7u) SHEXP_W(7u, g7, u7)
    #undef SHEXP_W
}

// --- Batched Elementwise & Norm Kernels (grid.y = B) ---
kernel void hc_grouped_rmsnorm_batch(
    device const float *R     [[buffer(0)]], // [B, 8192]
    device const float *w     [[buffer(1)]], // [8192]
    device float       *x_hat [[buffer(2)]], // [B, 8192]
    uint2 tg_id               [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint simd_gid             [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    uint s = tg_id.x, bi = tg_id.y;
    uint wbase = s * 2048u;
    uint base  = bi * 8192u + wbase;
    float ss = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        float v = R[base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    for (uint i = tid; i < 2048u; i += 256u) {
        x_hat[base + i] = R[base + i] * inv_rms * w[wbase + i];
    }
}

kernel void hc_combine_rmsnorm_batch(
    device float       *R      [[buffer(0)]], // [B, 8192]
    device const float *y      [[buffer(1)]], // [B, 2048]
    device const float *inject [[buffer(2)]], // [B, 4]
    device const float *w_norm [[buffer(3)]], // [8192]
    device float       *x_hat  [[buffer(4)]], // [B, 8192]
    uint2 tg_id                [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint simd_gid              [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    uint s = tg_id.x, bi = tg_id.y;
    uint wbase = s * 2048u;
    uint base  = bi * 8192u + wbase;
    device const float *yb = y + bi * 2048u;
    float alpha = 2.0f * sigmoid_f(inject[bi * 4u + s]);

    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        float v = R[base + i] + alpha * yb[i];
        R[base + i] = v;
        vals[k] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        x_hat[base + i] = vals[k] * inv_rms * w_norm[wbase + i];
    }
}

kernel void ffn_shexp_combine_rmsnorm_batch(
    device float       *R         [[buffer(0)]], // [B, 8192]
    device const float *x_cur     [[buffer(1)]], // [B, 2048]
    device const float *w_gate_sh [[buffer(2)]], // [2048]
    device const float *y_sh      [[buffer(3)]], // [B, 2048]
    device const float *y_moe     [[buffer(4)]], // [B, 2048]
    device const float *inject    [[buffer(5)]], // [B, 4]
    device const float *w_norm    [[buffer(6)]], // [8192]
    device float       *x_hat     [[buffer(7)]], // [B, 8192]
    constant uint      &do_norm   [[buffer(8)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh[8];
    uint s = tg_id.x, bi = tg_id.y;
    device const float *xb = x_cur + bi * 2048u;
    device const float *ys = y_sh  + bi * 2048u;
    device const float *ym = y_moe + bi * 2048u;

    float local_dot = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        local_dot += xb[i] * w_gate_sh[i];
    }
    local_dot = simd_sum(local_dot);
    if (lane == 0u) sh[simd_gid] = local_dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = sigmoid_f(tot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = sh[0];

    uint wbase = s * 2048u;
    uint base  = bi * 8192u + wbase;
    float alpha = 2.0f * sigmoid_f(inject[bi * 4u + s]);
    float vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        float v = R[base + i] + alpha * (ym[i] + g * ys[i]);
        R[base + i] = v;
        vals[k] = v;
        ss += v * v;
    }
    if (do_norm == 0u) return;

    ss = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint i = k * 256u + tid;
        x_hat[base + i] = vals[k] * inv_rms * w_norm[wbase + i];
    }
}

// --- Batched Layer-1 PLE Gate+Norm & Dilated Conv1D ---
kernel void ple_gate_norm_batch(
    device const float *R         [[buffer(0)]], // [B, 8192]
    device const float *K         [[buffer(1)]], // [B, 8192]
    device const float *V         [[buffer(2)]], // [B, 2048]
    device const float *w_nkey    [[buffer(3)]], // [8192]
    device const float *w_nquery  [[buffer(4)]], // [8192]
    device const float *w_nconv   [[buffer(5)]], // [8192]
    device float       *G_out     [[buffer(6)]], // [B, 8192]
    device float       *G_hat_out [[buffer(7)]], // [B, 8192]
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_k[8], sh_q[8], sh_dot[8], sh_g[8];
    uint s = tg_id.x, bi = tg_id.y;
    uint wbase = s * 2048u;
    uint base  = bi * 8192u + wbase;
    device const float *Vb = V + bi * 2048u;

    float sk = 0.0f, sq = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        float kv = K[base + i], qv = R[base + i];
        sk += kv * kv; sq += qv * qv;
    }
    sk = simd_sum(sk); sq = simd_sum(sq);
    if (lane == 0u) { sh_k[simd_gid] = sk; sh_q[simd_gid] = sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tk = simd_sum((lane < 8u) ? sh_k[lane] : 0.0f);
        float tq = simd_sum((lane < 8u) ? sh_q[lane] : 0.0f);
        if (lane == 0u) { sh_k[0] = rsqrt(tk / 2048.0f + 1e-6f); sh_q[0] = rsqrt(tq / 2048.0f + 1e-6f); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = sh_k[0], inv_q = sh_q[0];

    float dsum = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        dsum += (K[base + i] * inv_k * w_nkey[wbase + i]) * (R[base + i] * inv_q * w_nquery[wbase + i]);
    }
    dsum = simd_sum(dsum);
    if (lane == 0u) sh_dot[simd_gid] = dsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float td = simd_sum((lane < 8u) ? sh_dot[lane] : 0.0f);
        if (lane == 0u) {
            float u = td * rsqrt(2048.0f);
            float sgn = (u > 0.0f) ? 1.0f : ((u < 0.0f) ? -1.0f : 0.0f);
            sh_dot[0] = sigmoid_f(sgn * sqrt(max(abs(u), 1e-6f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate = sh_dot[0];

    float sg = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        float gv = gate * Vb[i];
        G_out[base + i] = gv;
        sg += gv * gv;
    }
    sg = simd_sum(sg);
    if (lane == 0u) sh_g[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tg = simd_sum((lane < 8u) ? sh_g[lane] : 0.0f);
        if (lane == 0u) sh_g[0] = rsqrt(tg / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_g = sh_g[0];
    for (uint i = tid; i < 2048u; i += 256u) {
        G_hat_out[base + i] = G_out[base + i] * inv_g * w_nconv[wbase + i];
    }
}

// Sequential over B tokens per channel j=0..8191, with optional hist_ckpt save or replay-only!
kernel void ple_dilated_conv_inject_batch(
    device float       *R         [[buffer(0)]], // [B, 8192]
    device const float *G         [[buffer(1)]], // [B, 8192]
    device const float *G_hat     [[buffer(2)]], // [B, 8192]
    device float       *hist      [[buffer(3)]], // [9, 8192]
    device const half  *w_conv    [[buffer(4)]], // [4, 8192]
    constant uint2     &params    [[buffer(5)]], // (B, replay_only)
    uint j                        [[thread_position_in_grid]])
{
    if (j >= 8192u) return;
    uint B = params.x, replay_only = params.y;
    device const half *wc = w_conv + j * 4u;
    float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);

    float h[9];
    #pragma unroll
    for (uint k = 0; k < 9u; ++k) h[k] = hist[k * 8192u + j];

    for (uint t = 0; t < B; ++t) {
        float cur = G_hat[t * 8192u + j];
        if (replay_only == 0u) {
            float conv_v = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
            R[t * 8192u + j] += G[t * 8192u + j] + silu_f(conv_v);
        }
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) h[k] = h[k + 1u];
        h[8] = cur;
    }
    #pragma unroll
    for (uint k = 0; k < 9u; ++k) hist[k * 8192u + j] = h[k];
}

// --- Batched Gated DeltaNet Kernels (ReplaySSM Single-S + Fused Conv1D-L2Norm + 8-Row ILP Recurrence!) ---
// Fused Conv1D + SiLU + L2-Norm(Q, K) for small B (B < 16) AND O(1) cstate jump when replay_only != 0!
// Launch: gridTG=(64, 1, 1), tg=(32, 1, 1) (1 SIMDgroup per 128-dim head)
kernel void gdn_conv1d_silu_batch(
    device const float *qkvz    [[buffer(0)]], // [B, 12288] (first 8192 per tok)
    device float       *cstate  [[buffer(1)]], // [3, 8192]
    device const float *w_conv  [[buffer(2)]], // [8192, 4]
    device float       *qkv_out [[buffer(3)]], // [B, 8192]
    constant uint2     &params  [[buffer(4)]], // (B, replay_only)
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint h = tg_id * sgs_per_tg + simd_gid;
    if (h >= 64u) return;

    uint B = params.x, replay_only = params.y;
    uint base = h * 128u;
    float4 s0 = ((device const float4 *)(cstate + 0u * 8192u + base))[lane];
    float4 s1 = ((device const float4 *)(cstate + 1u * 8192u + base))[lane];
    float4 s2 = ((device const float4 *)(cstate + 2u * 8192u + base))[lane];

    if (replay_only != 0u) {
        if (B >= 3u) {
            s0 = ((device const float4 *)(qkvz + (B - 3u) * 12288u + base))[lane];
            s1 = ((device const float4 *)(qkvz + (B - 2u) * 12288u + base))[lane];
            s2 = ((device const float4 *)(qkvz + (B - 1u) * 12288u + base))[lane];
        } else if (B == 2u) {
            s0 = s2;
            s1 = ((device const float4 *)(qkvz + 0u * 12288u + base))[lane];
            s2 = ((device const float4 *)(qkvz + 1u * 12288u + base))[lane];
        } else if (B == 1u) {
            s0 = s1;
            s1 = s2;
            s2 = ((device const float4 *)(qkvz + 0u * 12288u + base))[lane];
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

    for (uint t = 0u; t < B; ++t) {
        float4 cur = ((device const float4 *)(qkvz + t * 12288u + base))[lane];
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));
        if (h < 32u) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= inv;
        }
        ((device float4 *)(qkv_out + t * 8192u + base))[lane] = y;
        s0 = s1; s1 = s2; s2 = cur;
    }

    ((device float4 *)(cstate + 0u * 8192u + base))[lane] = s0;
    ((device float4 *)(cstate + 1u * 8192u + base))[lane] = s1;
    ((device float4 *)(cstate + 2u * 8192u + base))[lane] = s2;
}

// Parallel-over-B Fused Conv1D + SiLU + L2-Norm(Q, K) for large B (B >= 16)!
// Reads cstate read-only; pair with concurrent gdn_conv1d_silu_batch(replay_only=1) alongside recurrence!
// Launch: gridTG=(64, (B + 7) / 8, 1), tg=(32, 1, 1)
kernel void gdn_conv1d_silu_par_batch(
    device const float *qkvz    [[buffer(0)]], // [B, 12288]
    device const float *cstate  [[buffer(1)]], // [3, 8192] (READ-ONLY!)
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

    float4 s0 = (t0 >= 3u) ? ((device const float4 *)(qkvz + (t0 - 3u) * 12288u + base))[lane]
                           : ((device const float4 *)(cstate + t0 * 8192u + base))[lane];
    float4 s1 = (t0 >= 2u) ? ((device const float4 *)(qkvz + (t0 - 2u) * 12288u + base))[lane]
                           : ((device const float4 *)(cstate + (t0 + 1u) * 8192u + base))[lane];
    float4 s2 = (t0 >= 1u) ? ((device const float4 *)(qkvz + (t0 - 1u) * 12288u + base))[lane]
                           : ((device const float4 *)(cstate + 2u * 8192u + base))[lane];

    for (uint t = t0; t < t1; ++t) {
        float4 cur = ((device const float4 *)(qkvz + t * 12288u + base))[lane];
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

// ReplaySSM single-S register-resident GDN batch recurrence (8 dv rows/SIMDgroup, precomputed TG beta/decay)
// MODE: 0 = normal (in-place S update + write o_out)
//       1 = replay_only (in-place S commit after MTP verify; skip o_out!)
//       2 = readonly_state (MTP verify: read S once, write o_out, NEVER write S back to DRAM!)
// Launch: gridTG = (4, 32, 1), tg = (128, 1, 1) (4 SIMDgroups x 8 dv rows = 32 dv rows/TG -> 128 TGs)
template <uint MODE>
inline void gdn_recurrence_batch_impl(
    device const float *qkv,
    device const float *beta_alpha,
    device const float *ssm_a,
    device const float *dt_bias,
    device float       *S,
    device float       *o_out,
    threadgroup float2 *tg_bd,
    uint B,
    uint3 tg_id,
    uint simd_gid,
    uint sgs_per_tg,
    uint lane)
{
    uint hv = tg_id.y;
    if (hv >= 32u) return;

    uint tid     = simd_gid * 32u + lane;
    uint tg_size = sgs_per_tg * 32u;
    uint dv0     = (tg_id.x * sgs_per_tg + simd_gid) * 8u;
    uint hk      = hv & 15u;
    float a_val  = ssm_a[hv];
    float dt_b   = dt_bias[hv];
    const float inv_sqrt_d = rsqrt(128.0f);

    float4 sv[8];
    if (dv0 < 128u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sv[r] = ((device const float4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane];
        }
    }

    for (uint t0 = 0u; t0 < B; t0 += 256u) {
        uint chunk = min(256u, B - t0);
        for (uint ti = tid; ti < chunk; ti += tg_size) {
            device const float *bat = beta_alpha + (t0 + ti) * 64u;
            tg_bd[ti] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (dv0 < 128u) {
            for (uint ti = 0u; ti < chunk; ++ti) {
                uint t = t0 + ti;
                device const float *qkvt = qkv + t * 8192u;
                float2 bd   = tg_bd[ti];
                float beta  = bd.x;
                float decay = bd.y;
                float4 kv   = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];

                float4 v4a = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
                float4 v4b = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
                float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };

                float pm[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    sv[r] *= decay;
                    pm[r] = dot(sv[r], kv);
                }
                float m[8];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    m[r] = simd_sum(pm[r]);
                }
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    sv[r] = fma(beta * (vv[r] - m[r]), kv, sv[r]);
                }

                if (MODE != 1u) {
                    float4 qv = ((device const float4 *)(qkvt + hk * 128u))[lane];
                    float po[8];
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        po[r] = dot(sv[r], qv);
                    }
                    float o[8];
                    #pragma unroll
                    for (uint r = 0u; r < 8u; ++r) {
                        o[r] = simd_sum(po[r]) * inv_sqrt_d;
                    }
                    if (lane == 0u) {
                        device float4 *op = (device float4 *)(o_out + t * 4096u + hv * 128u + dv0);
                        op[0] = float4(o[0], o[1], o[2], o[3]);
                        op[1] = float4(o[4], o[5], o[6], o[7]);
                    }
                }
            }
        }
        if (t0 + 256u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (MODE != 2u && dv0 < 128u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            ((device float4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = sv[r];
        }
    }
}

kernel void gdn_recurrence_batch(
    device const float *qkv        [[buffer(0)]], // [B, 8192]
    device const float *beta_alpha [[buffer(1)]], // [B, 64]
    device const float *ssm_a      [[buffer(2)]], // [32]
    device const float *dt_bias    [[buffer(3)]], // [32]
    device float       *S          [[buffer(4)]], // [32, 128, 128] (read-only if mode==2, in-place otherwise!)
    device float       *o_out      [[buffer(5)]], // [B, 4096]
    constant uint2     &params     [[buffer(6)]], // (B, mode: 0=normal, 1=replay_only, 2=readonly_state)
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float2 tg_bd[256];
    uint mode = params.y;
    if (mode == 0u) {
        gdn_recurrence_batch_impl<0u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, tg_bd, params.x, tg_id, simd_gid, sgs_per_tg, lane);
    } else if (mode == 1u) {
        gdn_recurrence_batch_impl<1u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, tg_bd, params.x, tg_id, simd_gid, sgs_per_tg, lane);
    } else {
        gdn_recurrence_batch_impl<2u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, tg_bd, params.x, tg_id, simd_gid, sgs_per_tg, lane);
    }
}

// BF16-State + Lazy Deferred Tape Folding GDN Batch Recurrence!
// Folds `pend_B` accepted tokens from previous step's tape into BF16 `S` in-place, then continues in the SAME
// FP32 registers through the current `B` tokens (eliminates the entire 30-layer GDN replay CB in `post`!).
template <uint MODE>
inline void gdn_recurrence_batch_bf16_impl(
    device const float *qkv,
    device const float *beta_alpha,
    device const float *ssm_a,
    device const float *dt_bias,
    device ushort      *S,
    device float       *o_out,
    device const float *pend_qkv,
    device const float *pend_ba,
    threadgroup float2 *tg_bd,
    uint B,
    uint pend_B,
    uint3 tg_id,
    uint simd_gid,
    uint sgs_per_tg,
    uint lane)
{
    uint hv = tg_id.y;
    if (hv >= 32u) return;

    uint tid     = simd_gid * 32u + lane;
    uint tg_size = sgs_per_tg * 32u;
    uint dv0     = (tg_id.x * sgs_per_tg + simd_gid) * 8u;
    uint hk      = hv & 15u;
    float a_val  = ssm_a[hv];
    float dt_b   = dt_bias[hv];
    const float inv_sqrt_d = rsqrt(128.0f);

    float4 sv[8];
    if (dv0 < 128u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sv[r] = bf16x4_to_f32(((device const ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane]);
        }
    }

    // Optional lazy fold of previous step's accepted tape (pend_B <= 8) -> commits directly into S!
    if (pend_B > 0u) {
        if (tid < pend_B) {
            device const float *bat = pend_ba + tid * 64u;
            tg_bd[tid] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (dv0 < 128u) {
            for (uint ti = 0u; ti < pend_B; ++ti) {
                device const float *qkvt = pend_qkv + ti * 8192u;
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
                // Commit folded state to BF16 S before speculative verify!
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    ((device ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint t0 = 0u; t0 < B; t0 += 256u) {
        uint chunk = min(256u, B - t0);
        for (uint ti = tid; ti < chunk; ti += tg_size) {
            device const float *bat = beta_alpha + (t0 + ti) * 64u;
            tg_bd[ti] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (dv0 < 128u) {
            for (uint ti = 0u; ti < chunk; ++ti) {
                uint t = t0 + ti;
                device const float *qkvt = qkv + t * 8192u;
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
                        device float4 *op = (device float4 *)(o_out + t * 4096u + hv * 128u + dv0);
                        op[0] = float4(o[0], o[1], o[2], o[3]);
                        op[1] = float4(o[4], o[5], o[6], o[7]);
                    }
                }
            }
        }
        if (t0 + 256u < B) {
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

kernel void gdn_recurrence_batch_bf16(
    device const float *qkv        [[buffer(0)]],
    device const float *beta_alpha [[buffer(1)]],
    device const float *ssm_a      [[buffer(2)]],
    device const float *dt_bias    [[buffer(3)]],
    device ushort      *S          [[buffer(4)]], // [32, 128, 128] BF16
    device float       *o_out      [[buffer(5)]],
    constant uint4     &params     [[buffer(6)]], // (B, mode: 0=normal, 1=replay_only, 2=verify_fold, pend_B, 0)
    device const float *pend_qkv   [[buffer(7)]],
    device const float *pend_ba    [[buffer(8)]],
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg                [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float2 tg_bd[256];
    uint mode = params.y;
    if (mode == 0u) {
        gdn_recurrence_batch_bf16_impl<0u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, pend_qkv, pend_ba, tg_bd, params.x, params.z, tg_id, simd_gid, sgs_per_tg, lane);
    } else if (mode == 1u) {
        gdn_recurrence_batch_bf16_impl<1u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, pend_qkv, pend_ba, tg_bd, params.x, params.z, tg_id, simd_gid, sgs_per_tg, lane);
    } else {
        gdn_recurrence_batch_bf16_impl<2u>(qkv, beta_alpha, ssm_a, dt_bias, S, o_out, pend_qkv, pend_ba, tg_bd, params.x, params.z, tg_id, simd_gid, sgs_per_tg, lane);
    }
}

kernel void gdn_rmsnorm_sigmoid_gate_batch(
    device const float *o_in     [[buffer(0)]], // [B, 4096]
    device const float *qkvz     [[buffer(1)]], // [B, 12288] (Z at +8192)
    device const float *ssm_norm [[buffer(2)]], // [128]
    device float       *y_out    [[buffer(3)]], // [B, 4096]
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint hv = tg_id.x * 4u + simd_gid;
    uint bi = tg_id.y;
    if (hv >= 32u) return;
    device const float *oh = o_in + bi * 4096u + hv * 128u;
    device const float *zh = qkvz + bi * 12288u + 8192u + hv * 128u;
    device float       *yh = y_out + bi * 4096u + hv * 128u;

    float4 ov = ((device const float4 *)oh)[lane];
    float inv = rsqrt(simd_sum(dot(ov, ov)) / 128.0f + 1e-6f);
    float4 wv = ((device const float4 *)ssm_norm)[lane];
    float4 zv = ((device const float4 *)zh)[lane];
    float4 gv = float4(sigmoid_f(zv.x), sigmoid_f(zv.y), sigmoid_f(zv.z), sigmoid_f(zv.w));
    ((device float4 *)yh)[lane] = (ov * inv * wv) * gv;
}

// --- Batched QSA QK-Norm + IMRoPE + KV-Store & Causal Attention ---
kernel void qsa_qknorm_rope_kvstore_batch(
    device const float *Q_full   [[buffer(0)]], // [B, 8192]
    device const float *K_raw    [[buffer(1)]], // [B, 512]
    device const float *V_raw    [[buffer(2)]], // [B, 512]
    device const float *w_qnorm  [[buffer(3)]], // [256]
    device const float *w_knorm  [[buffer(4)]], // [256]
    device float       *Q_out    [[buffer(5)]], // [B, 4096]
    device float       *G_out    [[buffer(6)]], // [B, 4096]
    device half        *K_cache  [[buffer(7)]], // [max_ctx, 2, 256]
    device half        *V_cache  [[buffer(8)]], // [max_ctx, 2, 256]
    constant uint      &pos0     [[buffer(9)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u) return;
    uint pos = pos0 + bi;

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
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) qo[i] = qh[i] * inv * w_qnorm[i];
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + bi * 512u + kh_i * 256u;
        device const float *vh = V_raw + bi * 512u + kh_i * 256u;
        device half *kc = K_cache + (pos * 2u + kh_i) * 256u;
        device half *vc = V_cache + (pos * 2u + kh_i) * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) { float v = kh[i]; ss += v * v; vc[i] = half(vh[i]); }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane] * inv * w_knorm[lane];
        float x1 = kh[lane + 32u] * inv * w_knorm[lane + 32u];
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        kc[lane]       = half(x0 * c - x1 * s);
        kc[lane + 32u] = half(x0 * s + x1 * c);
        for (uint i = 64u + lane; i < 256u; i += 32u) kc[i] = half(kh[i] * inv * w_knorm[i]);
    }
}

// Sprint G: 4-SIMDgroup Split-K FlashAttention with coalesced half4 loads + exact FP32 merge!
// Launch: gridTG = (16, B, 1), tg = (128, 1, 1)
kernel void qsa_attn_batch_causal(
    device const float *Q_rot   [[buffer(0)]], // [B, 4096]
    device const float *G_attn  [[buffer(1)]], // [B, 4096]
    device const half  *K_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *V_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device float       *out     [[buffer(4)]], // [B, 4096]
    constant uint      &pos0    [[buffer(5)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h  = tg_id.x;
    uint bi = tg_id.y;
    uint hk = h >> 3;
    uint seq_len = pos0 + bi + 1u;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_max = -INFINITY, l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint t = simd_gid; t < seq_len; t += 4u) {
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float dot_p = dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]));
        float score = simd_sum(dot_p) * scale;
        float new_max = max(m_max, score);
        float exp_old = exp(m_max - new_max);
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

        float4 fo0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 fo1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

// --- Batched MoE Router, IQ4_XS Gate+Up+SwiGLU & Q4_K Down+Sum ---
// Launch: gridTG = (1, B, 1), tg = (32, 1, 1)
kernel void moe_router_topk8_batch(
    device const float *logits  [[buffer(0)]], // [B, 256]
    device uint        *top_ids [[buffer(1)]], // [B, 8]
    device float       *top_w   [[buffer(2)]], // [B, 8]
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint bi = tg_id.y;
    device const float *lb = logits + bi * 256u;
    float vals[8];
    float local_max = -INFINITY;
    for (uint i = 0; i < 8u; ++i) { float v = lb[lane * 8u + i]; vals[i] = v; local_max = max(local_max, v); }
    float gmax = simd_max(local_max);
    float local_sum = 0.0f;
    for (uint i = 0; i < 8u; ++i) { vals[i] = exp(vals[i] - gmax); local_sum += vals[i]; }
    float inv_sum = 1.0f / simd_sum(local_sum);
    for (uint i = 0; i < 8u; ++i) vals[i] *= inv_sum;

    float chosen_w[8]; uint chosen_id[8]; float sum_w = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float best_v = -1.0f; uint best_i = 0;
        for (uint i = 0; i < 8u; ++i) { if (vals[i] > best_v) { best_v = vals[i]; best_i = lane * 8u + i; } }
        float win_v = simd_max(best_v);
        uint win_id = simd_min((best_v == win_v) ? best_i : 0xFFFFFFFFu);
        if (win_id >= lane * 8u && win_id < lane * 8u + 8u) vals[win_id - lane * 8u] = -2.0f;
        chosen_id[k] = win_id; chosen_w[k] = win_v; sum_w += win_v;
    }
    if (lane == 0u) {
        float denom = max(sum_w, 6.103515625e-5f);
        for (uint k = 0; k < 8u; ++k) {
            top_ids[bi * 8u + k] = chosen_id[k];
            top_w[bi * 8u + k]   = chosen_w[k] / denom;
        }
    }
}

// --- Fused MoE Router GEMV ([2048, 256] F32) + Softmax + Top-8 Selection (B = 1..8) ---
// Single dispatch across 128 TGs (exact gemv_f32 2-rows/TG geometry saturating all 38 M2 Max cores!):
// Pass 1: 128 TGs x 2 SIMDgroups = 256 rows read W_router ONCE across B=1..8 tokens and store
//         logits via L2-coherent atomic_store_explicit + device barrier.
// Pass 2: The last completing TG (atomic counter == n_tg - 1) resets the counter and runs exact
//         softmax + Top-8 selection directly from L2-coherent logits -> ZERO extra dispatch/barrier!
// Launch: gridTG = (N_TG, 1, 1), tg = (256 / N_TG * 32, 1, 1) — e.g. (128, 64), (64, 128), or (32, 256)
kernel void moe_router_gemv_topk8_batch(
    device const float *W       [[buffer(0)]], // [256, 2048] F32
    device const float *X       [[buffer(1)]], // [B, 2048] F32
    device atomic_uint *scratch [[buffer(2)]], // [8 * 256 + 1] u32 (logits[8*256], counter at [8*256])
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
    uint row = tg_id * n_sg + simd_gid; // 0..255
    device const float4 *w4 = (device const float4 *)(W + row * 2048u);
    device const float4 *x0 = (device const float4 *)X;

    if (B == 1u) {
        float a0 = 0.0f;
        for (uint i = lane; i < 512u; i += 32u) {
            a0 += dot(w4[i], x0[i]);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) {
            atomic_store_explicit(&scratch[row], as_type<uint>(a0), memory_order_relaxed);
        }
    } else {
        device const float4 *x1 = (device const float4 *)(X + 1u * 2048u);
        device const float4 *x2 = (device const float4 *)(X + min(2u, B - 1u) * 2048u);
        device const float4 *x3 = (device const float4 *)(X + min(3u, B - 1u) * 2048u);
        device const float4 *x4 = (device const float4 *)(X + min(4u, B - 1u) * 2048u);
        device const float4 *x5 = (device const float4 *)(X + min(5u, B - 1u) * 2048u);
        device const float4 *x6 = (device const float4 *)(X + min(6u, B - 1u) * 2048u);
        device const float4 *x7 = (device const float4 *)(X + min(7u, B - 1u) * 2048u);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint i = lane; i < 512u; i += 32u) {
            float4 wv = w4[i];
            a0 += dot(wv, x0[i]);
            a1 += dot(wv, x1[i]);
            if (B > 2u) a2 += dot(wv, x2[i]);
            if (B > 3u) a3 += dot(wv, x3[i]);
            if (B > 4u) a4 += dot(wv, x4[i]);
            if (B > 5u) a5 += dot(wv, x5[i]);
            if (B > 6u) a6 += dot(wv, x6[i]);
            if (B > 7u) a7 += dot(wv, x7[i]);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (B > 2u) a2 = simd_sum(a2);
        if (B > 3u) a3 = simd_sum(a3);
        if (B > 4u) a4 = simd_sum(a4);
        if (B > 5u) a5 = simd_sum(a5);
        if (B > 6u) a6 = simd_sum(a6);
        if (B > 7u) a7 = simd_sum(a7);

        if (lane == 0u) {
            atomic_store_explicit(&scratch[0u * 256u + row], as_type<uint>(a0), memory_order_relaxed);
            atomic_store_explicit(&scratch[1u * 256u + row], as_type<uint>(a1), memory_order_relaxed);
            if (B > 2u) atomic_store_explicit(&scratch[2u * 256u + row], as_type<uint>(a2), memory_order_relaxed);
            if (B > 3u) atomic_store_explicit(&scratch[3u * 256u + row], as_type<uint>(a3), memory_order_relaxed);
            if (B > 4u) atomic_store_explicit(&scratch[4u * 256u + row], as_type<uint>(a4), memory_order_relaxed);
            if (B > 5u) atomic_store_explicit(&scratch[5u * 256u + row], as_type<uint>(a5), memory_order_relaxed);
            if (B > 6u) atomic_store_explicit(&scratch[6u * 256u + row], as_type<uint>(a6), memory_order_relaxed);
            if (B > 7u) atomic_store_explicit(&scratch[7u * 256u + row], as_type<uint>(a7), memory_order_relaxed);
        }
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

// BF16 variant of fused MoE router GEMV + Softmax + Top-8 (L[6] elem_type == 30)
// Launch: gridTG = (N_TG, 1, 1), tg = (256 / N_TG * 32, 1, 1)
kernel void moe_router_gemv_topk8_bf16_batch(
    device const ushort *W      [[buffer(0)]], // [256, 2048] BF16
    device const float  *X      [[buffer(1)]], // [B, 2048] F32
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
    uint row = tg_id * n_sg + simd_gid;
    device const ushort4 *w4 = (device const ushort4 *)(W + row * 2048u);
    device const float4 *x0 = (device const float4 *)X;

    if (B == 1u) {
        float a0 = 0.0f;
        for (uint i = lane; i < 512u; i += 32u) {
            ushort4 u = w4[i];
            float4 wv = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
            a0 += dot(wv, x0[i]);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) atomic_store_explicit(&scratch[row], as_type<uint>(a0), memory_order_relaxed);
    } else {
        device const float4 *x1 = (device const float4 *)(X + 1u * 2048u);
        device const float4 *x2 = (device const float4 *)(X + min(2u, B - 1u) * 2048u);
        device const float4 *x3 = (device const float4 *)(X + min(3u, B - 1u) * 2048u);
        device const float4 *x4 = (device const float4 *)(X + min(4u, B - 1u) * 2048u);
        device const float4 *x5 = (device const float4 *)(X + min(5u, B - 1u) * 2048u);
        device const float4 *x6 = (device const float4 *)(X + min(6u, B - 1u) * 2048u);
        device const float4 *x7 = (device const float4 *)(X + min(7u, B - 1u) * 2048u);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint i = lane; i < 512u; i += 32u) {
            ushort4 u = w4[i];
            float4 wv = float4(bf16_to_f32(u.x), bf16_to_f32(u.y), bf16_to_f32(u.z), bf16_to_f32(u.w));
            a0 += dot(wv, x0[i]);
            a1 += dot(wv, x1[i]);
            if (B > 2u) a2 += dot(wv, x2[i]);
            if (B > 3u) a3 += dot(wv, x3[i]);
            if (B > 4u) a4 += dot(wv, x4[i]);
            if (B > 5u) a5 += dot(wv, x5[i]);
            if (B > 6u) a6 += dot(wv, x6[i]);
            if (B > 7u) a7 += dot(wv, x7[i]);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (B > 2u) a2 = simd_sum(a2);
        if (B > 3u) a3 = simd_sum(a3);
        if (B > 4u) a4 = simd_sum(a4);
        if (B > 5u) a5 = simd_sum(a5);
        if (B > 6u) a6 = simd_sum(a6);
        if (B > 7u) a7 = simd_sum(a7);
        if (lane == 0u) {
            atomic_store_explicit(&scratch[0u * 256u + row], as_type<uint>(a0), memory_order_relaxed);
            atomic_store_explicit(&scratch[1u * 256u + row], as_type<uint>(a1), memory_order_relaxed);
            if (B > 2u) atomic_store_explicit(&scratch[2u * 256u + row], as_type<uint>(a2), memory_order_relaxed);
            if (B > 3u) atomic_store_explicit(&scratch[3u * 256u + row], as_type<uint>(a3), memory_order_relaxed);
            if (B > 4u) atomic_store_explicit(&scratch[4u * 256u + row], as_type<uint>(a4), memory_order_relaxed);
            if (B > 5u) atomic_store_explicit(&scratch[5u * 256u + row], as_type<uint>(a5), memory_order_relaxed);
            if (B > 6u) atomic_store_explicit(&scratch[6u * 256u + row], as_type<uint>(a6), memory_order_relaxed);
            if (B > 7u) atomic_store_explicit(&scratch[7u * 256u + row], as_type<uint>(a7), memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(&scratch[8u * 256u], 1u, memory_order_relaxed);
        is_last[0] = (prev == n_tg - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;

    if (tid == 0u) atomic_store_explicit(&scratch[8u * 256u], 0u, memory_order_relaxed);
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
        for (uint i = 0u; i < 8u; ++i) { vals[i] = exp(vals[i] - gmax); local_sum += vals[i]; }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        float chosen_w[8]; uint chosen_id[8]; float sum_w = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float best_v = -1.0f; uint best_i = 0u;
            for (uint i = 0u; i < 8u; ++i) { if (vals[i] > best_v) { best_v = vals[i]; best_i = lane * 8u + i; } }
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

// Q8_0 variant of fused MoE router GEMV + Softmax + Top-8 (L[6] elem_type == 8)
// Launch: gridTG = (N_TG, 1, 1), tg = (256 / N_TG * 32, 1, 1)
kernel void moe_router_gemv_topk8_q8_0_batch(
    device const block_q8_0 *W  [[buffer(0)]], // [256, 64] Q8_0 (K=2048)
    device const float      *X  [[buffer(1)]], // [B, 2048] F32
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
    uint row = tg_id * n_sg + simd_gid;
    device const block_q8_0 *w0 = W + row * 64u;
    uint b_lane = lane >> 2;        // 0..7
    uint sub    = (lane & 3u) << 3; // 0, 8, 16, 24

    if (B == 1u) {
        float a0 = 0.0f;
        for (uint ib = b_lane; ib < 64u; ib += 8u) {
            device const block_q8_0 &b = w0[ib];
            device const float4 *xp = (device const float4 *)(X + (ib << 5) + sub);
            packed_char4 q0 = *(device const packed_char4 *)(b.qs + sub);
            packed_char4 q1 = *(device const packed_char4 *)(b.qs + sub + 4);
            a0 += float(b.d) * (dot(float4(q0), xp[0]) + dot(float4(q1), xp[1]));
        }
        a0 = simd_sum(a0);
        if (lane == 0u) atomic_store_explicit(&scratch[row], as_type<uint>(a0), memory_order_relaxed);
    } else {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint ib = b_lane; ib < 64u; ib += 8u) {
            device const block_q8_0 &b = w0[ib];
            float bd = float(b.d);
            float4 q0 = float4(*(device const packed_char4 *)(b.qs + sub)) * bd;
            float4 q1 = float4(*(device const packed_char4 *)(b.qs + sub + 4)) * bd;
            uint xoff = (ib << 5) + sub;
            { device const float4 *xp = (device const float4 *)(X + xoff); a0 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            { device const float4 *xp = (device const float4 *)(X + 2048u + xoff); a1 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 2u) { device const float4 *xp = (device const float4 *)(X + 4096u + xoff); a2 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 3u) { device const float4 *xp = (device const float4 *)(X + 6144u + xoff); a3 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 4u) { device const float4 *xp = (device const float4 *)(X + 8192u + xoff); a4 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 5u) { device const float4 *xp = (device const float4 *)(X + 10240u + xoff); a5 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 6u) { device const float4 *xp = (device const float4 *)(X + 12288u + xoff); a6 += dot(q0, xp[0]) + dot(q1, xp[1]); }
            if (B > 7u) { device const float4 *xp = (device const float4 *)(X + 14336u + xoff); a7 += dot(q0, xp[0]) + dot(q1, xp[1]); }
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1);
        if (B > 2u) a2 = simd_sum(a2);
        if (B > 3u) a3 = simd_sum(a3);
        if (B > 4u) a4 = simd_sum(a4);
        if (B > 5u) a5 = simd_sum(a5);
        if (B > 6u) a6 = simd_sum(a6);
        if (B > 7u) a7 = simd_sum(a7);
        if (lane == 0u) {
            atomic_store_explicit(&scratch[0u * 256u + row], as_type<uint>(a0), memory_order_relaxed);
            atomic_store_explicit(&scratch[1u * 256u + row], as_type<uint>(a1), memory_order_relaxed);
            if (B > 2u) atomic_store_explicit(&scratch[2u * 256u + row], as_type<uint>(a2), memory_order_relaxed);
            if (B > 3u) atomic_store_explicit(&scratch[3u * 256u + row], as_type<uint>(a3), memory_order_relaxed);
            if (B > 4u) atomic_store_explicit(&scratch[4u * 256u + row], as_type<uint>(a4), memory_order_relaxed);
            if (B > 5u) atomic_store_explicit(&scratch[5u * 256u + row], as_type<uint>(a5), memory_order_relaxed);
            if (B > 6u) atomic_store_explicit(&scratch[6u * 256u + row], as_type<uint>(a6), memory_order_relaxed);
            if (B > 7u) atomic_store_explicit(&scratch[7u * 256u + row], as_type<uint>(a7), memory_order_relaxed);
        }
    }

    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last[1];
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(&scratch[8u * 256u], 1u, memory_order_relaxed);
        is_last[0] = (prev == n_tg - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last[0] == 0u) return;

    if (tid == 0u) atomic_store_explicit(&scratch[8u * 256u], 0u, memory_order_relaxed);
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
        for (uint i = 0u; i < 8u; ++i) { vals[i] = exp(vals[i] - gmax); local_sum += vals[i]; }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint i = 0u; i < 8u; ++i) vals[i] *= inv_sum;

        float chosen_w[8]; uint chosen_id[8]; float sum_w = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float best_v = -1.0f; uint best_i = 0u;
            for (uint i = 0u; i < 8u; ++i) { if (vals[i] > best_v) { best_v = vals[i]; best_i = lane * 8u + i; } }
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

// Launch: gridTG = (512 / 4, 8, B), tg = (64, 1, 1)
kernel void moe_fused_gate_up_swiglu_iq4_xs_batch(
    device const block_iq4_xs *W_gate  [[buffer(0)]],
    device const block_iq4_xs *W_up    [[buffer(1)]],
    device const float        *X       [[buffer(2)]], // [B, 2048]
    device const uint         *top_ids [[buffer(3)]], // [B, 8]
    device float              *h_out   [[buffer(4)]], // [B, 8, 512]
    uint3 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    ushort simd_gid                    [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float lut[32];
    if (tid < 32u) lut[tid] = kvalues_iq4nl_f[tid & 15u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tg_id.x * 2u + simd_gid) * 2u;
    uint slot = tg_id.y;
    uint bi   = tg_id.z;
    if (row0 >= 512u || slot >= 8u) return;

    uint eid = top_ids[bi * 8u + slot];
    uint exp_base = eid * 4096u + row0 * 8u;
    device const block_iq4_xs *wg0 = W_gate + exp_base, *wu0 = W_up + exp_base;
    device const block_iq4_xs *wg1 = wg0 + 8u,          *wu1 = wu0 + 8u;
    device const float *xb = X + bi * 2048u;

    uint ix = lane >> 4, it = lane & 15u, sb = it >> 1, il = it & 1u;
    uint sb_sh4 = sb << 2, sb_sh2 = 12u + (sb << 1), q_off = 16u * sb + 8u * il;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ibl = ix; ibl < 8u; ibl += 2u) {
        device const float4 *y4 = (device const float4 *)(xb + ibl * 256u + sb * 32u + il * 8u);
        float4 y0 = y4[0], y1 = y4[4], y2 = y4[1], y3 = y4[5];
        #define IQ4B_DOT(B_REF, ACC) { \
            uint2 hdr = *(device const uint2 *)&(B_REF); \
            uint2 qv  = *(device const uint2 *)((B_REF).qs + q_off); \
            uint qa = qv.x, qb = qv.y; \
            float4 a1 = y0 * float4(lut[(qa>>0)&15u], lut[(qa>>8)&15u], lut[(qa>>16)&15u], lut[(qa>>24)&15u]); \
            a1 = fma(y2, float4(lut[(qb>>0)&15u], lut[(qb>>8)&15u], lut[(qb>>16)&15u], lut[(qb>>24)&15u]), a1); \
            a1 = fma(y1, float4(lut[(qa>>4)&15u], lut[(qa>>12)&15u], lut[(qa>>20)&15u], lut[(qa>>28)&15u]), a1); \
            a1 = fma(y3, float4(lut[(qb>>4)&15u], lut[(qb>>12)&15u], lut[(qb>>20)&15u], lut[(qb>>28)&15u]), a1); \
            int ls = int(((hdr.y >> sb_sh4) & 15u) | ((hdr.x >> sb_sh2) & 48u)) - 32; \
            ACC = fma(float(as_type<half2>(hdr.x).x) * float(ls), (a1.x + a1.y) + (a1.z + a1.w), ACC); \
        }
        IQ4B_DOT(wg0[ibl], g0) IQ4B_DOT(wu0[ibl], u0) IQ4B_DOT(wg1[ibl], g1) IQ4B_DOT(wu1[ibl], u1)
        #undef IQ4B_DOT
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        uint base_out = (bi * 8u + slot) * 512u + row0;
        h_out[base_out]      = silu_f(g0) * u0;
        h_out[base_out + 1u] = silu_f(g1) * u1;
    }
}

// Coalesced all-32-lanes-same-expert Q4_K MoE Down+Weighted Sum (4 rows/SG = 8 rows/TG)
// Launch: gridTG = (2048 / 8, B, 1), tg = (64, 1, 1)
kernel void moe_down_sum_q4_k_batch(
    device const block_q4_K *W_down  [[buffer(0)]],
    device const float      *h_in    [[buffer(1)]], // [B, 8, 512]
    device const uint       *top_ids [[buffer(2)]], // [B, 8]
    device const float      *top_w   [[buffer(3)]], // [B, 8]
    device float            *y_out   [[buffer(4)]], // [B, 2048]
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint r_in_sg = lane >> 3; // 0..3 (4 contiguous rows processed in parallel by the 32 lanes!)
    uint row     = (tg_id.x * 2u + simd_gid) * 4u + r_in_sg;
    uint bi      = tg_id.y;
    if (row >= 2048u) return;

    uint ib = lane & 1u, iq = (lane >> 1) & 1u, ir = (lane >> 2) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh_iq = iq << 4;

    float tot = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        uint eid = top_ids[bi * 8u + slot];
        float ew = top_w[bi * 8u + slot];

        device const float4 *y1v = (device const float4 *)(h_in + (bi * 8u + slot) * 512u + ib * 256u + y_offset);
        float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
        float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
        float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
        float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

        float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        device const block_q4_K &b = W_down[eid * 4096u + row * 2u + ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        ushort a0_s = ushort(hdr.y >> sh_iq);
        ushort a2_s = ushort(hdr.z >> sh_iq);
        ushort a4_s = ushort(hdr.w >> sh_iq);
        ushort sc0 = a0_s & kmask1;
        ushort sc1 = a2_s & kmask1;
        ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2);
        ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2);
        uint4 q1 = *(device const uint4 *)(b.qs + q_offset);
        float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)))
                 + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu)));
        float a1 = dot(ym0, float4(as_type<uchar4>(q1.x & 0xF0F0F0F0u))) + dot(ym1, float4(as_type<uchar4>(q1.y & 0xF0F0F0F0u)))
                 + dot(ym2, float4(as_type<uchar4>(q1.z & 0xF0F0F0F0u))) + dot(ym3, float4(as_type<uchar4>(q1.w & 0xF0F0F0F0u)));
        uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u);
        float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)))
                 + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu)));
        float a3 = dot(yn0, float4(as_type<uchar4>(q2.x & 0xF0F0F0F0u))) + dot(yn1, float4(as_type<uchar4>(q2.y & 0xF0F0F0F0u)))
                 + dot(yn2, float4(as_type<uchar4>(q2.z & 0xF0F0F0F0u))) + dot(yn3, float4(as_type<uchar4>(q2.w & 0xF0F0F0F0u)));
        float p0 = fma(float(sc2 & 0xFFu), a2, float(sc0 & 0xFFu) * a0);
        float p1 = fma(float(sc2 >> 8),    a3, float(sc0 >> 8)    * a1);
        float pm = fma(float(sc3 >> 8), sumy3, fma(float(sc3 & 0xFFu), sumy2, fma(float(sc1 >> 8), sumy1, float(sc1 & 0xFFu) * sumy0)));
        float v = fma(float(dm.x), fma(0.0625f, p1, p0), -float(dm.y) * pm);
        tot = fma(ew, v, tot);
    }
    tot += simd_shuffle_xor(tot, 1);
    tot += simd_shuffle_xor(tot, 2);
    tot += simd_shuffle_xor(tot, 4);
    if ((lane & 7u) == 0u) {
        y_out[bi * 2048u + row] = tot;
    }
}

// --- Batched Argmax over Vocab (grid.y = B) ---
kernel void argmax_vocab_stage1_batch(
    device const float *logits   [[buffer(0)]], // [B, 248320]
    device float       *part_val [[buffer(1)]], // [B, 256]
    device uint        *part_idx [[buffer(2)]], // [B, 256]
    constant uint      &vocab    [[buffer(3)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    uint bi = tg_id.y;
    device const float *lb = logits + bi * vocab;

    uint stride = 256u * 256u;
    float best_v = -INFINITY; uint best_i = 0;
    for (uint i = tg_id.x * 256u + tid; i < vocab; i += stride) {
        float v = lb[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    float wv = simd_max(best_v);
    uint  wi = simd_min((best_v == wv) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float v = (lane < 8u) ? sh_v[lane] : -INFINITY;
        uint  idx = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(v);
        uint  fi = simd_min((v == fv) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) { part_val[bi * 256u + tg_id.x] = fv; part_idx[bi * 256u + tg_id.x] = fi; }
    }
}

kernel void argmax_vocab_stage2_batch(
    device const float *part_val [[buffer(0)]], // [B, 256]
    device const uint  *part_idx [[buffer(1)]], // [B, 256]
    device uint        *out_tok  [[buffer(2)]], // [B]
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    uint bi = tg_id.y;
    float v = part_val[bi * 256u + tid];
    uint  i = part_idx[bi * 256u + tid];
    float wv = simd_max(v);
    uint  wi = simd_min((v == wv) ? i : 0xFFFFFFFFu);
    if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
        uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(sv);
        uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
        if (lane == 0u) out_tok[bi] = fi;
    }
}

// ============================================================================
// 10. Embedded blk.40 Native MTP Kernels (Q5_K Experts + Single 8192-dim hnorm!)
// ============================================================================

// MTP Input Fusion:
//   e_hat = RMSNorm_2048(token_embd[tok], w_enorm)
//   h_hat = RMSNorm_8192(h_in, w_hnorm)  <-- SINGLE 8192-dim RMSNorm (NOT grouped!)
//   eh_cat[s, 0..2048]    = e_hat[0..2048]
//   eh_cat[s, 2048..4096] = h_hat[s, 0..2048]
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
kernel void mtp_embed_hnorm_concat(
    device const block_q5_K *embd    [[buffer(0)]],
    device const float      *h_in    [[buffer(1)]], // [8192]
    device const float      *w_enorm [[buffer(2)]], // [2048]
    device const float      *w_hnorm [[buffer(3)]], // [8192]
    device float            *eh_cat  [[buffer(4)]], // [4, 4096]
    constant uint           &tok     [[buffer(5)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint simd_gid                    [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_e[8], sh_h[8];

    // 1. Dequantize token_embd[tok] (2048 elems -> 8 per thread) and compute e RMS
    float ev[8];
    float se = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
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
    for (uint k = 0; k < 8u; ++k) {
        uint idx = k * 256u + tid;
        float eh = ev[k] * inv_e * w_enorm[idx];
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            eh_cat[s * 4096u + idx]         = eh;
            eh_cat[s * 4096u + 2048u + idx] = h_in[s * 2048u + idx] * inv_h * w_hnorm[s * 2048u + idx];
        }
    }
}

// Batched MTP Input Fusion for blk.40 prefill KV catch-up (B <= 64 in ONE dispatch!)
// Launch: gridTG = (1, B, 1), tg = (256, 1, 1)
kernel void mtp_embed_hnorm_concat_batch(
    device const block_q5_K *embd      [[buffer(0)]],
    device const float      *h_pending [[buffer(1)]], // [8192]
    device const float      *saved_R   [[buffer(2)]], // [B, 8192]
    device const uint       *tokens    [[buffer(3)]], // [B]
    device const float      *w_enorm   [[buffer(4)]], // [2048]
    device const float      *w_hnorm   [[buffer(5)]], // [8192]
    device float            *eh_cat    [[buffer(6)]], // [B * 4, 4096]
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint simd_gid                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_e[8], sh_h[8];
    uint bi  = tg_id.y;
    uint tok = tokens[bi];
    device const float *h_in = (bi == 0u) ? h_pending : (saved_R + (bi - 1u) * 8192u);

    float ev[8];
    float se = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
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

    device float *dst = eh_cat + bi * 16384u; // 4 * 4096
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint idx = k * 256u + tid;
        float eh = ev[k] * inv_e * w_enorm[idx];
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            dst[s * 4096u + idx]         = eh;
            dst[s * 4096u + 2048u + idx] = h_in[s * 2048u + idx] * inv_h * w_hnorm[s * 2048u + idx];
        }
    }
}

// blk.40 MoE Gate+Up+SwiGLU for Q5_K ([2048, 512, 256]) across 8 active experts
// Launch: gridTG = (512 / 2, 8, 1), tg = (64, 1, 1) -> NR=1, NSG=2
kernel void moe_fused_gate_up_swiglu_q5_k(
    device const block_q5_K *W_gate  [[buffer(0)]],
    device const block_q5_K *W_up    [[buffer(1)]],
    device const float      *x       [[buffer(2)]], // [2048]
    device const uint       *top_ids [[buffer(3)]], // [8]
    device float            *h_out   [[buffer(4)]], // [8, 512]
    uint3 tg_id                      [[threadgroup_position_in_grid]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint row  = tg_id.x * 2u + simd_gid;
    uint slot = tg_id.y;
    if (row >= 512u || slot >= 8u) return;

    uint eid = top_ids[slot];
    uint exp_base = eid * 4096u + row * 8u;
    uint ix = lane & 7u, iq = (lane >> 3) & 1u, ir = (lane >> 4) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh0 = 2u * iq, sh1 = sh0 + 1u, sh2 = sh0 + 4u, sh3 = sh0 + 5u;

    device const float4 *y1v = (device const float4 *)(x + ix * 256u + y_offset);
    float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
    float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
    float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
    float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

    float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
    float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
    float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
    float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

    float g_acc = 0.0f, u_acc = 0.0f;
    #define Q5K_MOE_DOT(W_PTR, ACC) { \
        device const block_q5_K &b = (W_PTR)[exp_base + ix]; \
        device const ushort *a = (device const ushort *)b.scales + iq; \
        ushort sc0 = a[0] & kmask1, sc1 = a[2] & kmask1; \
        ushort sc2 = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2); \
        ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
        uint4 qh = *(device const uint4 *)(b.qh + l0); \
        uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
        float a0 = dot(yl0, float4(as_type<uchar4>((q1.x & 0x0F0F0F0Fu) | (((qh.x >> sh0) & 0x01010101u) << 4)))) \
                 + dot(yl1, float4(as_type<uchar4>((q1.y & 0x0F0F0F0Fu) | (((qh.y >> sh0) & 0x01010101u) << 4)))) \
                 + dot(yl2, float4(as_type<uchar4>((q1.z & 0x0F0F0F0Fu) | (((qh.z >> sh0) & 0x01010101u) << 4)))) \
                 + dot(yl3, float4(as_type<uchar4>((q1.w & 0x0F0F0F0Fu) | (((qh.w >> sh0) & 0x01010101u) << 4)))); \
        float a1 = dot(ym0, float4(as_type<uchar4>(((q1.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh1) & 0x01010101u) << 4)))) \
                 + dot(ym1, float4(as_type<uchar4>(((q1.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh1) & 0x01010101u) << 4)))) \
                 + dot(ym2, float4(as_type<uchar4>(((q1.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> sh1) & 0x01010101u) << 4)))) \
                 + dot(ym3, float4(as_type<uchar4>(((q1.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> sh1) & 0x01010101u) << 4)))); \
        uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
        float a2 = dot(yh0, float4(as_type<uchar4>((q2.x & 0x0F0F0F0Fu) | (((qh.x >> sh2) & 0x01010101u) << 4)))) \
                 + dot(yh1, float4(as_type<uchar4>((q2.y & 0x0F0F0F0Fu) | (((qh.y >> sh2) & 0x01010101u) << 4)))) \
                 + dot(yh2, float4(as_type<uchar4>((q2.z & 0x0F0F0F0Fu) | (((qh.z >> sh2) & 0x01010101u) << 4)))) \
                 + dot(yh3, float4(as_type<uchar4>((q2.w & 0x0F0F0F0Fu) | (((qh.w >> sh2) & 0x01010101u) << 4)))); \
        float a3 = dot(yn0, float4(as_type<uchar4>(((q2.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh3) & 0x01010101u) << 4)))) \
                 + dot(yn1, float4(as_type<uchar4>(((q2.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh3) & 0x01010101u) << 4)))) \
                 + dot(yn2, float4(as_type<uchar4>(((q2.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> sh3) & 0x01010101u) << 4)))) \
                 + dot(yn3, float4(as_type<uchar4>(((q2.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> sh3) & 0x01010101u) << 4)))); \
        ACC = float(b.d) * (float(sc0 & 0xFFu) * a0 + float(sc0 >> 8) * a1 + float(sc2 & 0xFFu) * a2 + float(sc2 >> 8) * a3) \
            - float(b.dmin) * (float(sc1 & 0xFFu) * sumy0 + float(sc1 >> 8) * sumy1 + float(sc3 & 0xFFu) * sumy2 + float(sc3 >> 8) * sumy3); \
    }
    Q5K_MOE_DOT(W_gate, g_acc)
    Q5K_MOE_DOT(W_up,   u_acc)
    #undef Q5K_MOE_DOT

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0u) h_out[slot * 512u + row] = silu_f(g_acc) * u_acc;
}

// Coalesced blk.40 MoE Down+Weighted Sum for Q5_K ([512, 2048, 256]) across 8 active experts
// Launch: gridTG = (2048 / 8, 1, 1), tg = (64, 1, 1) -> 4 rows/SG = 8 rows/TG (all 32 lanes same expert!)
kernel void moe_down_sum_q5_k(
    device const block_q5_K *W_down  [[buffer(0)]],
    device const float      *h_in    [[buffer(1)]], // [8, 512]
    device const uint       *top_ids [[buffer(2)]], // [8]
    device const float      *top_w   [[buffer(3)]], // [8]
    device float            *y_out   [[buffer(4)]], // [2048]
    uint tg_id                       [[threadgroup_position_in_grid]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    constexpr ushort kmask1 = 0x3f3fu, kmask2 = 0x0f0fu, kmask3 = 0xc0c0u;
    uint r_in_sg = lane >> 3; // 0..3
    uint row     = (tg_id * 2u + simd_gid) * 4u + r_in_sg;
    if (row >= 2048u) return;

    uint ib = lane & 1u, iq = (lane >> 1) & 1u, ir = (lane >> 2) & 1u;
    uint l0 = 16u * ir, q_offset = 32u * iq + l0, y_offset = 64u * iq + l0;
    uint sh_iq = iq << 4, qh_sh = iq << 1;

    float tot = 0.0f;
    for (uint slot = 0u; slot < 8u; ++slot) {
        uint eid = top_ids[slot];
        float ew = top_w[slot];
        device const float4 *y1v = (device const float4 *)(h_in + slot * 512u + ib * 256u + y_offset);
        float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
        float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
        float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
        float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

        float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        device const block_q5_K &b = W_down[eid * 4096u + row * 2u + ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        ushort a0_s = ushort(hdr.y >> sh_iq);
        ushort a2_s = ushort(hdr.z >> sh_iq);
        ushort a4_s = ushort(hdr.w >> sh_iq);
        ushort sc0 = a0_s & kmask1, sc1 = a2_s & kmask1;
        ushort sc2 = (a4_s & kmask2) | ((a0_s & kmask3) >> 2);
        ushort sc3 = ((a4_s >> 4) & kmask2) | ((a2_s & kmask3) >> 2);
        uint4 qh = (*(device const uint4 *)(b.qh + l0)) >> qh_sh;
        uint4 q1 = *(device const uint4 *)(b.qs + q_offset);
        uint4 q1l = (q1 & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
        uint4 q1h = ((q1 >> 4) & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
        float4 v0 = fma(yl3, float4(as_type<uchar4>(q1l.w)), fma(yl2, float4(as_type<uchar4>(q1l.z)), fma(yl1, float4(as_type<uchar4>(q1l.y)), yl0 * float4(as_type<uchar4>(q1l.x)))));
        float4 v1 = fma(ym3, float4(as_type<uchar4>(q1h.w)), fma(ym2, float4(as_type<uchar4>(q1h.z)), fma(ym1, float4(as_type<uchar4>(q1h.y)), ym0 * float4(as_type<uchar4>(q1h.x)))));
        uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u);
        uint4 q2l = (q2 & 0x0F0F0F0Fu) | (qh & 0x10101010u);
        uint4 q2h = ((q2 >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
        float4 v2 = fma(yh3, float4(as_type<uchar4>(q2l.w)), fma(yh2, float4(as_type<uchar4>(q2l.z)), fma(yh1, float4(as_type<uchar4>(q2l.y)), yh0 * float4(as_type<uchar4>(q2l.x)))));
        float4 v3 = fma(yn3, float4(as_type<uchar4>(q2h.w)), fma(yn2, float4(as_type<uchar4>(q2h.z)), fma(yn1, float4(as_type<uchar4>(q2h.y)), yn0 * float4(as_type<uchar4>(q2h.x)))));
        float4 pv = fma(v3, float(sc2 >> 8), fma(v2, float(sc2 & 0xFFu), fma(v1, float(sc0 >> 8), v0 * float(sc0 & 0xFFu))));
        float pm  = fma(float(sc3 >> 8), sumy3, fma(float(sc3 & 0xFFu), sumy2, fma(float(sc1 >> 8), sumy1, float(sc1 & 0xFFu) * sumy0)));
        float v = fma(float(dm.x), (pv.x + pv.y) + (pv.z + pv.w), -float(dm.y) * pm);
        tot = fma(ew, v, tot);
    }
    tot += simd_shuffle_xor(tot, 1);
    tot += simd_shuffle_xor(tot, 2);
    tot += simd_shuffle_xor(tot, 4);
    if ((lane & 7u) == 0u) y_out[row] = tot;
}

// ============================================================================
// 11. QSA Lightning Indexer (>2051 Context Sparse Attention, Exact Qwen4 Math)
// ============================================================================

// Group 0 rotates four indexer Q heads. Only batches wrapping the raw K
// ring need group 1 to scatter K. Pooling runs in a separate dispatch.
kernel void qsa_indexer_qk_pool_batch(
    device const float *Q_idx_raw  [[buffer(0)]], // [B, 512] (4 heads x 128)
    device const float *K_idx_raw  [[buffer(1)]], // [B, 128]
    device const float *w_qnorm    [[buffer(2)]], // [128]
    device const float *w_knorm    [[buffer(3)]], // [128]
    device float       *Q_idx_rot  [[buffer(4)]], // [B, 512]
    device float       *K_raw_buf  [[buffer(5)]], // [max_ctx, 128]
    device half        *K_pool_buf [[buffer(6)]], // [max_ctx/4, 128] FP16
    constant uint      &pos0       [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    uint pos = pos0 + bi;
    if (idx >= 5u) return;

    if (idx < 4u) {
        device const float *qh = Q_idx_raw + bi * 512u + idx * 128u;
        device float       *qo = Q_idx_rot + bi * 512u + idx * 128u;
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
    } else {
        // Store raw un-normed un-rotated K_idx at pos (2048-slot ring buffer; only current block is read!)
        device const float *kr = K_idx_raw + bi * 128u;
        device float       *kd = K_raw_buf + (pos & 2047u) * 128u;
        for (uint i = lane; i < 128u; i += 32u) kd[i] = kr[i];
    }
}

// Pool complete 4-token blocks covering [pos0 .. pos0+B-1] -> Mean -> RMSNorm -> IMRoPE(4*b) -> FP16
// Launch: gridTG = (n_blocks_to_pool, 1, 1), tg = (32, 1, 1)
kernel void qsa_indexer_pool_blocks(
    device const float *K_raw_buf  [[buffer(0)]], // [max_ctx, 128]
    device const float *w_knorm    [[buffer(1)]], // [128]
    device half        *K_pool_buf [[buffer(2)]], // [max_ctx/4, 128] FP16
    constant uint      &b0         [[buffer(3)]], // first complete block index
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint b = b0 + tg_id;
    uint p = b * 4u;
    uint pr = p & 2047u;
    float m0 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane]       + K_raw_buf[(pr+1u)*128u + lane]       + K_raw_buf[(pr+2u)*128u + lane]       + K_raw_buf[(pr+3u)*128u + lane]);
    float m1 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 32u] + K_raw_buf[(pr+1u)*128u + lane + 32u] + K_raw_buf[(pr+2u)*128u + lane + 32u] + K_raw_buf[(pr+3u)*128u + lane + 32u]);
    float m2 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 64u] + K_raw_buf[(pr+1u)*128u + lane + 64u] + K_raw_buf[(pr+2u)*128u + lane + 64u] + K_raw_buf[(pr+3u)*128u + lane + 64u]);
    float m3 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 96u] + K_raw_buf[(pr+1u)*128u + lane + 96u] + K_raw_buf[(pr+2u)*128u + lane + 96u] + K_raw_buf[(pr+3u)*128u + lane + 96u]);

    float inv = rsqrt(simd_sum(m0*m0 + m1*m1 + m2*m2 + m3*m3) / 128.0f + 1e-6f);
    float x0 = m0 * inv * w_knorm[lane];
    float x1 = m1 * inv * w_knorm[lane + 32u];
    float freq = fast::exp2(-0.72667177f * float(lane));
    float theta = float(p) * freq;
    float c = cos(theta), s = sin(theta);

    device half *kp = K_pool_buf + b * 128u;
    kp[lane]       = half(x0 * c - x1 * s);
    kp[lane + 32u] = half(x0 * s + x1 * c);
    kp[lane + 64u] = half(m2 * inv * w_knorm[lane + 64u]);
    kp[lane + 96u] = half(m3 * inv * w_knorm[lane + 96u]);
}

// Compute causal block scores S(pos, b) for b = 0..n_vis-1 using FP16 half4 K_pool (B=1..2 & fallback).
// Each SIMDgroup caches all 4 Q heads in float4 registers once and streams 2 consecutive K_pool blocks.
// Launch: gridTG = ((n_vis_max + 7) / 8, B, 1), tg = (128, 1, 1)
kernel void qsa_indexer_score_blocks(
    device const float *Q_idx_rot  [[buffer(0)]], // [B, 512]
    device const half  *K_pool_buf [[buffer(1)]], // [max_ctx/4, 128] FP16
    device float       *scores     [[buffer(2)]], // [B, max_blocks]
    constant uint4     &params     [[buffer(3)]], // (pos0, max_blocks, B, 0)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint b0 = tg_id.x * 8u + simd_gid * 2u;
    uint bi = tg_id.y;
    uint max_b = params.y;
    if (b0 >= max_b || (params.z != 0u && bi >= params.z)) return;

    uint n_vis = (params.x + bi + 1u) >> 2;
    device const float *qb = Q_idx_rot + bi * 512u;
    float4 q0 = ((device const float4 *)(qb +   0u))[lane];
    float4 q1 = ((device const float4 *)(qb + 128u))[lane];
    float4 q2 = ((device const float4 *)(qb + 256u))[lane];
    float4 q3 = ((device const float4 *)(qb + 384u))[lane];
    const float kScale = rsqrt(128.0f);
    device float *sb = scores + bi * max_b;

    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        uint b = b0 + j;
        if (b >= max_b) break;
        if (b >= n_vis) {
            if (lane == 0u) sb[b] = -INFINITY;
            continue;
        }
        float4 kv = float4(((device const half4 *)(K_pool_buf + b * 128u))[lane]);
        float total = max(0.0f, simd_sum(dot(q0, kv)))
                    + max(0.0f, simd_sum(dot(q1, kv)))
                    + max(0.0f, simd_sum(dot(q2, kv)))
                    + max(0.0f, simd_sum(dot(q3, kv)));
        if (lane == 0u) sb[b] = total * kScale;
    }
}

// Query-tiled simdgroup_matrix MMA block scorer for B >= 3 (MTP verify B=7 & prefill B=256).
// Reads K_pool ONCE per 8 query tokens across 64 blocks/TG (8 SIMDgroups x 8 blocks) using 8 KiB
// union threadgroup memory (shQ aliased with shOut) and FP32 simdgroup_float8x8 accumulators.
// Requires (max_b & 7) == 0 so 8-row simdgroup_load on K_pool_buf is always in-bounds.
// Launch: gridTG = ((n_vis_max + 63) / 64, (B + 7) / 8, 1), tg = (256, 1, 1)
kernel void qsa_indexer_score_blocks_mma(
    device const float *Q_idx_rot  [[buffer(0)]], // [B, 512]
    device const half  *K_pool_buf [[buffer(1)]], // [max_ctx/4, 128] FP16
    device float       *scores     [[buffer(2)]], // [B, max_blocks]
    constant uint4     &params     [[buffer(3)]], // (pos0, max_blocks, B, 0)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup union {
        half  shQ[4][8][128];   // 8 KiB
        float shOut[8][4][64];  // 8 KiB (reuses shQ storage after k-loop)
    } smem;

    uint max_b = params.y;
    uint B = params.z;
    uint bi0 = tg_id.y * 8u;
    uint nq = min(8u, B - bi0);

    for (uint idx = tid; idx < 8u * 4u * 32u; idx += 256u) {
        uint qi = idx >> 7;
        uint h  = (idx >> 5) & 3u;
        uint l  = idx & 31u;
        half4 v = (qi < nq)
            ? half4(((device const float4 *)(Q_idx_rot + (bi0 + qi) * 512u + h * 128u))[l])
            : half4(0.0h);
        ((threadgroup half4 *)(&smem.shQ[h][qi][0]))[l] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = tg_id.x * 64u + simd_gid * 8u;
    uint n_vis_hi = (params.x + bi0 + nq) >> 2;
    bool active = (b0 < max_b) && (b0 < n_vis_hi);

    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc2 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc3 = simdgroup_float8x8(0.0f);

    if (active) {
        device const half *kb = K_pool_buf + b0 * 128u;
        #pragma unroll
        for (uint k = 0u; k < 128u; k += 8u) {
            simdgroup_half8x8 matK;
            simdgroup_load(matK, kb + k, 128, ulong2(0, 0), true);
            simdgroup_half8x8 matQ;
            simdgroup_load(matQ, &smem.shQ[0][0][k], 128);
            simdgroup_multiply_accumulate(acc0, matQ, matK, acc0);
            simdgroup_load(matQ, &smem.shQ[1][0][k], 128);
            simdgroup_multiply_accumulate(acc1, matQ, matK, acc1);
            simdgroup_load(matQ, &smem.shQ[2][0][k], 128);
            simdgroup_multiply_accumulate(acc2, matQ, matK, acc2);
            simdgroup_load(matQ, &smem.shQ[3][0][k], 128);
            simdgroup_multiply_accumulate(acc3, matQ, matK, acc3);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b0 >= max_b) return;
    if (!active) {
        uint bend = min(b0 + 8u, max_b);
        if (lane < (bend - b0)) {
            uint b = b0 + lane;
            for (uint qi = 0u; qi < nq; ++qi) scores[(bi0 + qi) * max_b + b] = -INFINITY;
        }
        return;
    }

    simdgroup_store(acc0, &smem.shOut[simd_gid][0][0], 8);
    simdgroup_store(acc1, &smem.shOut[simd_gid][1][0], 8);
    simdgroup_store(acc2, &smem.shOut[simd_gid][2][0], 8);
    simdgroup_store(acc3, &smem.shOut[simd_gid][3][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float s0 = max(0.0f, smem.shOut[simd_gid][0][lane])
             + max(0.0f, smem.shOut[simd_gid][1][lane])
             + max(0.0f, smem.shOut[simd_gid][2][lane])
             + max(0.0f, smem.shOut[simd_gid][3][lane]);
    float s1 = max(0.0f, smem.shOut[simd_gid][0][lane + 32u])
             + max(0.0f, smem.shOut[simd_gid][1][lane + 32u])
             + max(0.0f, smem.shOut[simd_gid][2][lane + 32u])
             + max(0.0f, smem.shOut[simd_gid][3][lane + 32u]);

    const float kScale = rsqrt(128.0f);
    uint bj = lane & 7u;
    uint b  = b0 + bj;
    if (b < max_b) {
        uint qi0 = lane >> 3;
        if (qi0 < nq) {
            uint bi = bi0 + qi0;
            uint n_vis = (params.x + bi + 1u) >> 2;
            scores[bi * max_b + b] = (b < n_vis) ? (s0 * kScale) : -INFINITY;
        }
        uint qi1 = (lane + 32u) >> 3;
        if (qi1 < nq) {
            uint bi = bi0 + qi1;
            uint n_vis = (params.x + bi + 1u) >> 2;
            scores[bi * max_b + b] = (b < n_vis) ? (s1 * kScale) : -INFINITY;
        }
    }
}

// Sparse QSA Attention over selected KV positions `sel_pos[bi, 0..sel_len[bi]-1]` (up to 2051 entries!)
// Sprint G: 4-SIMDgroup Split-K FlashAttention with coalesced half4 loads + exact FP32 merge!
// Launch: gridTG = (16, B, 1), tg = (128, 1, 1)
kernel void qsa_attn_sparse_batch(
    device const float *Q_rot   [[buffer(0)]], // [B, 4096]
    device const float *G_attn  [[buffer(1)]], // [B, 4096]
    device const half  *K_cache [[buffer(2)]], // [max_ctx, 2, 256]
    device const half  *V_cache [[buffer(3)]], // [max_ctx, 2, 256]
    device const uint  *sel_pos [[buffer(4)]], // [B, 2056]
    device const uint  *sel_len [[buffer(5)]], // [B]
    device float       *out     [[buffer(6)]], // [B, 4096]
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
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
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        device const half4 *kt = (device const half4 *)(K_cache + kv_off);
        device const half4 *vt = (device const half4 *)(V_cache + kv_off);
        float dot_p = dot(q0, float4(kt[0])) + dot(q1, float4(kt[1]));
        float score = simd_sum(dot_p) * scale;
        float new_max = max(m_max, score);
        float exp_old = exp(m_max - new_max);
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

        float4 fo0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 fo1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

// ============================================================================
// 12. Sprint E: Exact FP32 simdgroup_float8x8 Tiled Prefill GEMMs (B >= 8)
//     & GPU Expert-Grouped MoE Prefill (reads each active expert ONCE for all B<=64 tokens!)
// ============================================================================

#define SG32_STRIDE 36u // 36 floats = 144 bytes -> 16-byte aligned, zero bank conflicts, exact FP32!

#define SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11) { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint kk = 0u; kk < 32u; kk += 8u) { \
        simdgroup_float8x8 A0, A1, B0, B1; \
        simdgroup_load(A0, (smX) + ((sg_t) + 0u) * SG32_STRIDE + kk, SG32_STRIDE); \
        simdgroup_load(A1, (smX) + ((sg_t) + 8u) * SG32_STRIDE + kk, SG32_STRIDE); \
        simdgroup_load(B0, (smW) + ((sg_r) + 0u) * SG32_STRIDE + kk, SG32_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_load(B1, (smW) + ((sg_r) + 8u) * SG32_STRIDE + kk, SG32_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_multiply_accumulate(C00, A0, B0, C00); \
        simdgroup_multiply_accumulate(C01, A0, B1, C01); \
        simdgroup_multiply_accumulate(C10, A1, B0, C10); \
        simdgroup_multiply_accumulate(C11, A1, B1, C11); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
}

#define SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11) { \
    simdgroup_store(C00, (smX) + ((sg_t) + 0u) * SG32_STRIDE + ((sg_r) + 0u), SG32_STRIDE); \
    simdgroup_store(C01, (smX) + ((sg_t) + 0u) * SG32_STRIDE + ((sg_r) + 8u), SG32_STRIDE); \
    simdgroup_store(C10, (smX) + ((sg_t) + 8u) * SG32_STRIDE + ((sg_r) + 0u), SG32_STRIDE); \
    simdgroup_store(C11, (smX) + ((sg_t) + 8u) * SG32_STRIDE + ((sg_r) + 8u), SG32_STRIDE); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint wt = (tid) >> 2; \
    uint wr = ((tid) & 3u) << 3; \
    if ((t0) + wt < (B)) { \
        device float *ydst = (Y) + ((t0) + wt) * (M) + (r0) + wr; \
        threadgroup const float *ysrc = (smX) + wt * SG32_STRIDE + wr; \
        if ((r0) + wr + 8u <= (M)) { \
            *(device float4 *)(ydst)      = *(threadgroup const float4 *)(ysrc); \
            *(device float4 *)(ydst + 4u) = *(threadgroup const float4 *)(ysrc + 4u); \
        } else { \
            for (uint i = 0u; i < 8u; ++i) { \
                if ((r0) + wr + i < (M)) ydst[i] = ysrc[i]; \
            } \
        } \
    } \
}

#define SG32_LOAD_X(smX, X, K, B, t0, k_off, tid) { \
    uint xt = (tid) >> 2; \
    uint xs = ((tid) & 3u) << 3; \
    if ((t0) + xt < (B)) { \
        device const float4 *xp = (device const float4 *)((X) + ((t0) + xt) * (K) + (k_off) + xs); \
        *(threadgroup float4 *)((smX) + xt * SG32_STRIDE + xs)      = xp[0]; \
        *(threadgroup float4 *)((smX) + xt * SG32_STRIDE + xs + 4u) = xp[1]; \
    } else { \
        *(threadgroup float4 *)((smX) + xt * SG32_STRIDE + xs)      = float4(0.0f); \
        *(threadgroup float4 *)((smX) + xt * SG32_STRIDE + xs + 4u) = float4(0.0f); \
    } \
}

// --- F32 simdgroup_float8x8 Prefill GEMM ---
kernel void gemm_f32_sg32(
    device const float *W    [[buffer(0)]],
    device const float *X    [[buffer(1)]],
    device float       *Y    [[buffer(2)]],
    constant uint4     &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[32u * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 32u;
    if (r0 >= M || t0 >= B) return;

    uint sg_r = (simd_gid >> 1) * 16u, sg_t = (simd_gid & 1u) * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, sub = (tid & 3u) << 3;
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (r0 + r < M) {
            device const float4 *wp = (device const float4 *)(W + (r0 + r) * K + k0 + sub);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = wp[0];
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = wp[1];
        } else {
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = float4(0.0f);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = float4(0.0f);
        }
        SG32_LOAD_X(smX, X, K, B, t0, k0, tid)
        SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11)
    }
    SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11)
}

// --- Q8_0 simdgroup_float8x8 Prefill GEMM ---
kernel void gemm_q8_0_sg32(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[32u * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 32u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    uint sg_r = (simd_gid >> 1) * 16u, sg_t = (simd_gid & 1u) * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, sub = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        if (r0 + r < M) {
            device const block_q8_0 &b = W[(r0 + r) * nb + ib];
            float d = float(b.d);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = float4(*(device const packed_char4 *)(b.qs + sub))      * d;
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = float4(*(device const packed_char4 *)(b.qs + sub + 4u)) * d;
        } else {
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = float4(0.0f);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = float4(0.0f);
        }
        SG32_LOAD_X(smX, X, K, B, t0, ib << 5, tid)
        SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11)
    }
    SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11)
}

// --- Q4_K simdgroup_float8x8 Prefill GEMM ---
kernel void gemm_q4_k_sg32(
    device const block_q4_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[32u * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 32u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 1) * 16u, sg_t = (simd_gid & 1u) * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    bool valid_r = (r0 + r < M);
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q4_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd = valid_r ? float(b.d) : 0.0f;
        float bdm = valid_r ? float(b.dmin) : 0.0f;
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uchar sc, mn;
                get_scale_min_k4_dev(sub, b.scales, sc, mn);
                float ds = bd * float(sc), dm = bdm * float(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint q0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint q1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(as_type<uchar4>(q0)) * ds - dm;
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(as_type<uchar4>(q1)) * ds - dm;
            } else {
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(0.0f);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(0.0f);
            }
            SG32_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11)
        }
    }
    SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11)
}

// --- Q5_K simdgroup_float8x8 Prefill GEMM ---
kernel void gemm_q5_k_sg32(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[32u * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 32u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 1) * 16u, sg_t = (simd_gid & 1u) * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    bool valid_r = (r0 + r < M);
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd = valid_r ? float(b.d) : 0.0f;
        float bdm = valid_r ? float(b.dmin) : 0.0f;
        uint h0 = valid_r ? ((device const uint *)(b.qh + l8))[0] : 0u;
        uint h1 = valid_r ? ((device const uint *)(b.qh + l8))[1] : 0u;
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uchar sc, mn;
                get_scale_min_k4_dev(sub, b.scales, sc, mn);
                float ds = bd * float(sc), dm = bdm * float(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint ql0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint ql1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                uint q0 = ql0 | (((h0 >> sub) & 0x01010101u) << 4);
                uint q1 = ql1 | (((h1 >> sub) & 0x01010101u) << 4);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(as_type<uchar4>(q0)) * ds - dm;
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(as_type<uchar4>(q1)) * ds - dm;
            } else {
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(0.0f);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(0.0f);
            }
            SG32_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11)
        }
    }
    SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11)
}

// --- Q6_K simdgroup_float8x8 Prefill GEMM ---
kernel void gemm_q6_k_sg32(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[32u * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 32u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 1) * 16u, sg_t = (simd_gid & 1u) * 16u;
    simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3, is = l8 >> 4;
    bool valid_r = (r0 + r < M);
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd = valid_r ? float(b.d) : 0.0f;
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uint half_i = sub >> 2, q_idx = sub & 3u;
                uint ql_off = half_i * 64u + (q_idx & 1u) * 32u + l8;
                uint qh_off = half_i * 32u + l8;
                uint ql_sh  = (q_idx >= 2u) ? 4u : 0u;
                uint qh_sh  = q_idx * 2u;
                float ds = bd * float(b.scales[half_i * 8u + q_idx * 2u + is]);

                uint ql0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off)));
                uint ql1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off + 4u)));
                uint qh0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off)));
                uint qh1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off + 4u)));

                uint w0 = ((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
                uint w1 = ((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = (float4(as_type<uchar4>(w0)) - 32.0f) * ds;
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = (float4(as_type<uchar4>(w1)) - 32.0f) * ds;
            } else {
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(0.0f);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(0.0f);
            }
            SG32_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG32_MMA_STEP(smX, smW, sg_t, sg_r, C00, C01, C10, C11)
        }
    }
    SG32_STORE_OUT(smX, Y, M, B, r0, t0, sg_t, sg_r, tid, C00, C01, C10, C11)
}

// --- GPU Expert-Grouped MoE (compacts active experts -> ZERO wasted TGs for B=2..64!) ---
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1) -> 1 thread per expert e=0..255 (~5 us!)
kernel void moe_group_tokens_by_expert(
    device const uint *top_ids     [[buffer(0)]], // [B * 8]
    device uint       *exp_pairs   [[buffer(1)]], // [256, 64]
    device uint       *exp_cnt     [[buffer(2)]], // [256]
    device uint       *active_exps [[buffer(3)]], // [256] compacted active expert IDs
    device uint       *active_cnt  [[buffer(4)]], // [1] number of active experts
    constant uint     &n_pairs     [[buffer(5)]], // B * 8
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_act;
    if (tid == 0u) atomic_store_explicit(&tg_act, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u;
    uint base = tid * 64u;
    for (uint p = 0u; p < n_pairs; ++p) {
        if (top_ids[p] == tid) {
            exp_pairs[base + c] = p;
            c++;
        }
    }
    exp_cnt[tid] = c;
    if (c > 0u) {
        uint slot = atomic_fetch_add_explicit(&tg_act, 1u, memory_order_relaxed);
        active_exps[slot] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) active_cnt[0] = atomic_load_explicit(&tg_act, memory_order_relaxed);
}

// 1x-Dequant Expert-Grouped IQ4_XS Gate+Up+SwiGLU: unpacks each block ONCE per 4 tokens sharing eid!
// Launch: gridTG = (512 / 2, min(256, B * 8), 1), tg = (64, 1, 1) -> NR=1, NSG=2 (2 rows/TG, maxT=1024!)
kernel void moe_fused_gate_up_swiglu_iq4_xs_grouped(
    device const block_iq4_xs *W_gate      [[buffer(0)]],
    device const block_iq4_xs *W_up        [[buffer(1)]],
    device const float        *X           [[buffer(2)]], // [B, 2048]
    device const uint         *exp_pairs   [[buffer(3)]], // [256, 64]
    device const uint         *exp_cnt     [[buffer(4)]], // [256]
    device const uint         *active_exps [[buffer(5)]], // [256]
    device const uint         *active_cnt  [[buffer(6)]], // [1]
    device float              *h_out       [[buffer(7)]], // [B * 8, 512]
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    ushort simd_gid                        [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup float lut[32];
    threadgroup uint  pairs[64];
    if (tid < 32u) lut[tid] = kvalues_iq4nl_f[tid & 15u];
    if (tid < cnt) pairs[tid] = exp_pairs[eid * 64u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id.x * 2u + simd_gid;
    if (row >= 512u) return;

    uint exp_base = eid * 4096u + row * 8u;
    device const block_iq4_xs *wg = W_gate + exp_base;
    device const block_iq4_xs *wu = W_up   + exp_base;
    uint ix = lane >> 4, it = lane & 15u, sb = it >> 1, il = it & 1u;

    for (uint t0 = 0u; t0 < cnt; t0 += 4u) {
        uint bc = min(4u, cnt - t0);
        uint p0 = pairs[t0 + 0u];
        uint p1 = (bc > 1u) ? pairs[t0 + 1u] : p0;
        uint p2 = (bc > 2u) ? pairs[t0 + 2u] : p0;
        uint p3 = (bc > 3u) ? pairs[t0 + 3u] : p0;
        device const float *xb0 = X + (p0 >> 3) * 2048u;
        device const float *xb1 = X + (p1 >> 3) * 2048u;
        device const float *xb2 = X + (p2 >> 3) * 2048u;
        device const float *xb3 = X + (p3 >> 3) * 2048u;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (uint ibl = ix; ibl < 8u; ibl += 2u) {
            uint xoff = ibl * 256u + sb * 32u + il * 8u;
            #define IQ4G4_DOT(B_REF, A0, A1, A2, A3) { \
                device const uint *q4 = (device const uint *)((B_REF).qs + 16u * sb + 8u * il); \
                uint qa = q4[0], qb = q4[1]; \
                int ls = int((((B_REF).scales_l[sb >> 1] >> (4u * (sb & 1u))) & 15u) | ((((B_REF).scales_h >> (2u * sb)) & 3u) << 4)) - 32; \
                float sc = float((B_REF).d) * float(ls); \
                float4 wa0 = float4(lut[(qa>>0)&15u], lut[(qa>>8)&15u], lut[(qa>>16)&15u], lut[(qa>>24)&15u]) * sc; \
                float4 wa1 = float4(lut[(qa>>4)&15u], lut[(qa>>12)&15u], lut[(qa>>20)&15u], lut[(qa>>28)&15u]) * sc; \
                float4 wb0 = float4(lut[(qb>>0)&15u], lut[(qb>>8)&15u], lut[(qb>>16)&15u], lut[(qb>>24)&15u]) * sc; \
                float4 wb1 = float4(lut[(qb>>4)&15u], lut[(qb>>12)&15u], lut[(qb>>20)&15u], lut[(qb>>28)&15u]) * sc; \
                { device const float4 *y4 = (device const float4 *)(xb0 + xoff); A0 += dot(wa0, y4[0]) + dot(wa1, y4[4]) + dot(wb0, y4[1]) + dot(wb1, y4[5]); } \
                if (bc > 1u) { device const float4 *y4 = (device const float4 *)(xb1 + xoff); A1 += dot(wa0, y4[0]) + dot(wa1, y4[4]) + dot(wb0, y4[1]) + dot(wb1, y4[5]); } \
                if (bc > 2u) { device const float4 *y4 = (device const float4 *)(xb2 + xoff); A2 += dot(wa0, y4[0]) + dot(wa1, y4[4]) + dot(wb0, y4[1]) + dot(wb1, y4[5]); } \
                if (bc > 3u) { device const float4 *y4 = (device const float4 *)(xb3 + xoff); A3 += dot(wa0, y4[0]) + dot(wa1, y4[4]) + dot(wb0, y4[1]) + dot(wb1, y4[5]); } \
            }
            IQ4G4_DOT(wg[ibl], g0, g1, g2, g3)
            IQ4G4_DOT(wu[ibl], u0, u1, u2, u3)
            #undef IQ4G4_DOT
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (bc > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
        if (bc > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); }
        if (bc > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); }
        if (lane == 0u) {
            h_out[p0 * 512u + row] = silu_f(g0) * u0;
            if (bc > 1u) h_out[p1 * 512u + row] = silu_f(g1) * u1;
            if (bc > 2u) h_out[p2 * 512u + row] = silu_f(g2) * u2;
            if (bc > 3u) h_out[p3 * 512u + row] = silu_f(g3) * u3;
        }
    }
}

kernel void zero_f32_buf(
    device float  *buf [[buffer(0)]],
    constant uint &n   [[buffer(1)]],
    uint gid           [[thread_position_in_grid]])
{
    if (gid < n) buf[gid] = 0.0f;
}

// Expert-Grouped Q4_K Down-Proj: compacted active_exps, dequantizes 512-dim row into 4 float4 regs ONCE!
// Launch: gridTG = (2048 / 4, min(256, B * 8), 1), tg = (128, 1, 1)
kernel void moe_down_sum_q4_k_grouped(
    device const block_q4_K *W_down      [[buffer(0)]],
    device const float      *h_in        [[buffer(1)]], // [B * 8, 512]
    device const uint       *exp_pairs   [[buffer(2)]], // [256, 64]
    device const uint       *exp_cnt     [[buffer(3)]], // [256]
    device const uint       *active_exps [[buffer(4)]], // [256]
    device const uint       *active_cnt  [[buffer(5)]], // [1]
    device const float      *top_w       [[buffer(6)]], // [B * 8]
    device atomic_float     *y_out       [[buffer(7)]], // [B, 2048]
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup uint  pairs[64];
    threadgroup float pws[64];
    if (tid < cnt) {
        uint p = exp_pairs[eid * 64u + tid];
        pairs[tid] = p;
        pws[tid]   = top_w[p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id.x * 4u + simd_gid;
    if (row >= 2048u) return;

    uint ib   = (lane >> 4) & 1u;  // 0..1 (both blocks of K=512 in parallel!)
    uint pair = (lane >> 2) & 3u;  // 0..3 (4 pairs of 64 elems)
    uint l8   = (lane & 3u) << 3;  // 0, 8, 16, 24

    device const block_q4_K &b = W_down[eid * 4096u + row * 2u + ib];
    uchar sc0, mn0, sc1, mn1;
    get_scale_min_k4_dev(2u * pair,      b.scales, sc0, mn0);
    get_scale_min_k4_dev(2u * pair + 1u, b.scales, sc1, mn1);
    float d0 = float(b.d) * float(sc0), m0 = float(b.dmin) * float(mn0);
    float d1 = float(b.d) * float(sc1), m1 = float(b.dmin) * float(mn1);
    device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
    uint q0 = qp[0], q1 = qp[1];

    float4 w_lo0 = float4(as_type<uchar4>(q0 & 0x0F0F0F0Fu)) * d0 - m0;
    float4 w_lo1 = float4(as_type<uchar4>(q1 & 0x0F0F0F0Fu)) * d0 - m0;
    float4 w_hi0 = float4(as_type<uchar4>((q0 >> 4) & 0x0F0F0F0Fu)) * d1 - m1;
    float4 w_hi1 = float4(as_type<uchar4>((q1 >> 4) & 0x0F0F0F0Fu)) * d1 - m1;
    uint x_rel = (ib << 8) + (pair << 6) + l8;

    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pidx = pairs[ti];
        device const float4 *xp = (device const float4 *)(h_in + pidx * 512u + x_rel);
        float acc = dot(w_lo0, xp[0]) + dot(w_lo1, xp[1]) + dot(w_hi0, xp[8]) + dot(w_hi1, xp[9]);
        float s = simd_sum(acc);
        if (lane == 0u) {
            uint bi = pidx >> 3;
            atomic_fetch_add_explicit(&y_out[bi * 2048u + row], pws[ti] * s, memory_order_relaxed);
        }
    }
}

// ============================================================================
// 13. Sprint F: Q4_0 SoA Shortlist Draft LM Head for blk.40 (~0.30 ms vs 1.50 ms!)
//     Repacks 82,048 rows (0..81919 + 128 special tokens 248040..248167) on GPU in ~0.7 ms!
// ============================================================================

// Launch: gridTG = (82048, 1, 1), tg = (64, 1, 1) -> 1 thread per 32-elem Q4_0 block (K=2048)
kernel void repack_q6k_to_q4_0_shortlist(
    device const block_q6_K *W_q6k [[buffer(0)]], // [248320, 8]
    device uint4            *out_qs[[buffer(1)]], // [82048, 64]
    device half             *out_sc[[buffer(2)]], // [82048, 64]
    constant uint4          &cfg   [[buffer(3)]], // (n_base=81920, spec_base=248040, n_total=82048, 0)
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint row = tg_id;
    uint b32 = tid; // 0..63
    if (row >= cfg.z || b32 >= 64u) return;

    uint src_row = (row < cfg.x) ? row : (cfg.y + (row - cfg.x));
    uint q6_ib   = b32 >> 3;
    uint sub     = b32 & 7u;
    uint half_i  = sub >> 2;
    uint q_idx   = sub & 3u;

    device const block_q6_K &b = W_q6k[src_row * 8u + q6_ib];
    float bd = float(b.d);
    float s0 = bd * float(b.scales[half_i * 8u + q_idx * 2u + 0u]);
    float s1 = bd * float(b.scales[half_i * 8u + q_idx * 2u + 1u]);
    device const uchar *ql_p = b.ql + half_i * 64u + (q_idx & 1u) * 32u;
    device const uchar *qh_p = b.qh + half_i * 32u;
    uint qh_sh = q_idx * 2u;

    float v[32];
    float amax = 0.0f;
    for (uint l = 0u; l < 32u; ++l) {
        uchar ql = ql_p[l];
        uchar qh = qh_p[l];
        uint q4 = (q_idx >= 2u) ? (ql >> 4) : (ql & 0xFu);
        uint q2 = (qh >> qh_sh) & 3u;
        float val = ((l < 16u) ? s0 : s1) * float(int(q4 | (q2 << 4)) - 32);
        v[l] = val;
        amax = max(amax, abs(val));
    }

    float d = amax / 7.5f;
    half dh = half(d);
    float d_actual = float(dh);
    float inv_d = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
    uint words[4];
    for (uint w = 0u; w < 4u; ++w) {
        uint packed = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            uint l = w * 4u + j;
            uint qlo = (d_actual > 0.0f) ? uint(clamp(int(floor(v[l]       * inv_d + 8.0f)), 0, 15)) : 0u;
            uint qhi = (d_actual > 0.0f) ? uint(clamp(int(floor(v[l + 16u] * inv_d + 8.0f)), 0, 15)) : 0u;
            packed |= (qlo | (qhi << 4)) << (j * 8u);
        }
        words[w] = packed;
    }
    out_qs[row * 64u + b32] = uint4(words[0], words[1], words[2], words[3]);
    out_sc[row * 64u + b32] = dh;
}

// Q4_0 SoA GEMV (mid-riser 7.5, NR=4 rows/SIMDgroup, NSG=4 -> 16 rows/TG, 100% coalesced 32-bit loads, maxT=1024!)
// Supports both full-vocab (n_base=M) and shortlist slice directly inside the 248K buffer (n_base=81920, spec_base=248040).
// Launch: gridTG = ((M + 15) / 16, 1, 1), tg = (128, 1, 1)
kernel void gemv_q4_0_soa(
    device const uint4 *W_qs [[buffer(0)]], // [M_buf, K/32]
    device const half  *W_sc [[buffer(1)]], // [M_buf, K/32]
    device const float *x    [[buffer(2)]], // [K]
    device float       *y    [[buffer(3)]], // [M]
    constant uint4     &dims [[buffer(4)]], // (K, M, n_base, spec_base)
    uint tg_id               [[threadgroup_position_in_grid]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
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

    uint b_lane = lane >> 2; // 0..7 (8 blocks in flight!)
    uint sub    = lane & 3u; // 0..3 (4 lo + 4 hi per lane)

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ib = b_lane; ib < nb; ib += 8u) {
        device const float4 *xp = (device const float4 *)(x + (ib << 5));
        float4 xlo = xp[sub];
        float4 xhi = xp[sub + 4u];
        float sx = ((xlo.x + xlo.y) + (xlo.z + xlo.w)) + ((xhi.x + xhi.y) + (xhi.z + xhi.w));
        float neg75_sx = -7.5f * sx;
        uint qidx = (ib << 2) + sub;

        #define Q40_ROW(QP, SP, ACC) { \
            uint qv = (QP)[qidx]; \
            float dp = dot(float4(as_type<uchar4>(qv & 0x0F0F0F0Fu)), xlo) \
                     + dot(float4(as_type<uchar4>((qv >> 4) & 0x0F0F0F0Fu)), xhi); \
            ACC = fma(float((SP)[ib]), dp + neg75_sx, ACC); \
        }
        Q40_ROW(q0, s0, acc0)
        Q40_ROW(q1, s1, acc1)
        Q40_ROW(q2, s2, acc2)
        Q40_ROW(q3, s3, acc3)
        #undef Q40_ROW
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
// 14. Sprint F: Small-Batch Verify simdgroup_float8x8 GEMMs (BM=32, BN=8, BK=32)
//     Exact FP32 1x weight dequant for ALL B=2..8 tokens (1 MMA tile/SG, maxT=1024!)
// ============================================================================

#define SGH_STRIDE 40u

#define SG8_LOAD_X(smX, X, K, B, t0, k_off, tid) { \
    uint xt = (tid) >> 4; \
    uint xs = ((tid) & 15u) << 1; \
    if ((t0) + xt < (B)) { \
        *(threadgroup float2 *)((smX) + xt * SG32_STRIDE + xs) = *(device const float2 *)((X) + ((t0) + xt) * (K) + (k_off) + xs); \
    } else { \
        *(threadgroup float2 *)((smX) + xt * SG32_STRIDE + xs) = float2(0.0f); \
    } \
}

#define SG8_MMA_STEP(smX, smW, sg_r, C) { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint kk = 0u; kk < 32u; kk += 8u) { \
        simdgroup_float8x8 A, Bm; \
        simdgroup_load(A,  (smX) + kk, SG32_STRIDE); \
        simdgroup_load(Bm, (smW) + (sg_r) * SG32_STRIDE + kk, SG32_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_multiply_accumulate(C, A, Bm, C); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
}

#define SG8_STORE_OUT(smX, Y, M, B, r0, t0, sg_r, tid, C) { \
    simdgroup_store(C, (smX) + (sg_r), SG32_STRIDE); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint wt = (tid) >> 4; \
    uint wr = ((tid) & 15u) << 1; \
    if ((t0) + wt < (B)) { \
        if ((r0) + wr + 1u < (M)) { \
            *(device float2 *)((Y) + ((t0) + wt) * (M) + (r0) + wr) = *(threadgroup const float2 *)((smX) + wt * SG32_STRIDE + wr); \
        } else if ((r0) + wr < (M)) { \
            (Y)[((t0) + wt) * (M) + (r0) + wr] = (smX)[wt * SG32_STRIDE + wr]; \
        } \
    } \
}

// Launch: gridTG = ((M + 31) / 32, (B + 7) / 8, 1), tg = (128, 1, 1)
kernel void gemm_q5_k_sg8(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[8u  * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = simd_gid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    bool valid_r = (r0 + r < M);
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd  = valid_r ? float(b.d)    : 0.0f;
        float bdm = valid_r ? float(b.dmin) : 0.0f;
        uint h0 = valid_r ? ((device const uint *)(b.qh + l8))[0] : 0u;
        uint h1 = valid_r ? ((device const uint *)(b.qh + l8))[1] : 0u;
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uchar sc, mn;
                get_scale_min_k4_dev(sub, b.scales, sc, mn);
                float ds = bd * float(sc), dm = bdm * float(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint ql0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint ql1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                uint q0 = ql0 | (((h0 >> sub) & 0x01010101u) << 4);
                uint q1 = ql1 | (((h1 >> sub) & 0x01010101u) << 4);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(as_type<uchar4>(q0)) * ds - dm;
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(as_type<uchar4>(q1)) * ds - dm;
            } else {
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(0.0f);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(0.0f);
            }
            SG8_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG8_MMA_STEP(smX, smW, sg_r, C)
        }
    }
    SG8_STORE_OUT(smX, Y, M, B, r0, t0, sg_r, tid, C)
}

kernel void gemm_q6_k_sg8(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[8u  * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = simd_gid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3, is = l8 >> 4;
    bool valid_r = (r0 + r < M);
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd = valid_r ? float(b.d) : 0.0f;
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uint half_i = sub >> 2, q_idx = sub & 3u;
                uint ql_off = half_i * 64u + (q_idx & 1u) * 32u + l8;
                uint qh_off = half_i * 32u + l8;
                uint ql_sh  = (q_idx >= 2u) ? 4u : 0u;
                uint qh_sh  = q_idx * 2u;
                float ds = bd * float(b.scales[half_i * 8u + q_idx * 2u + is]);
                uint ql0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off)));
                uint ql1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off + 4u)));
                uint qh0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off)));
                uint qh1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off + 4u)));
                uint w0 = ((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
                uint w1 = ((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = (float4(as_type<uchar4>(w0)) - 32.0f) * ds;
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = (float4(as_type<uchar4>(w1)) - 32.0f) * ds;
            } else {
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8)      = float4(0.0f);
                *(threadgroup float4 *)(smW + r * SG32_STRIDE + l8 + 4u) = float4(0.0f);
            }
            SG8_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG8_MMA_STEP(smX, smW, sg_r, C)
        }
    }
    SG8_STORE_OUT(smX, Y, M, B, r0, t0, sg_r, tid, C)
}

kernel void gemm_q8_0_sg8(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float smW[32u * SG32_STRIDE];
    threadgroup float smX[8u  * SG32_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    uint sg_r = simd_gid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, sub = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        if (r0 + r < M) {
            device const block_q8_0 &b = W[(r0 + r) * nb + ib];
            float d = float(b.d);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = float4(*(device const packed_char4 *)(b.qs + sub))      * d;
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = float4(*(device const packed_char4 *)(b.qs + sub + 4u)) * d;
        } else {
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub)      = float4(0.0f);
            *(threadgroup float4 *)(smW + r * SG32_STRIDE + sub + 4u) = float4(0.0f);
        }
        SG8_LOAD_X(smX, X, K, B, t0, ib << 5, tid)
        SG8_MMA_STEP(smX, smW, sg_r, C)
    }
    SG8_STORE_OUT(smX, Y, M, B, r0, t0, sg_r, tid, C)
}

// Batched HC SiLU + Scale + Inject split (used after gemm_q8_0_sg32 for B >= 8!)
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void hc_silu_scale_inject_batch(
    device const float *u      [[buffer(0)]], // [B, out_m]
    device float       *lo     [[buffer(1)]], // [B, 256]
    device float       *inject [[buffer(2)]], // [B, 4]
    constant uint      &out_m  [[buffer(3)]], // 256 or 260
    uint2 gid                  [[thread_position_in_grid]])
{
    uint row = gid.x;
    uint bi  = gid.y;
    if (row >= out_m) return;
    float v = 0.25f * u[bi * out_m + row];
    if (row < 256u) lo[bi * 256u + row] = silu_f(v);
    else inject[bi * 4u + (row - 256u)] = v;
}

// ============================================================================
// 15. Sprint I + J: BM=64, BN=64 Prefill simdgroup_half8x8 (FP32 accum) GEMMs
//     & Half8x8 Zero-Atomic Grouped MoE Prefill (B=64..256!)
// ============================================================================

#define SG64_STRIDE 36u

#define SG64H_LOAD_X(smX, X, K, B, t0, k_off, xt, xs) { \
    if ((t0) + (xt) < (B)) { \
        device const float4 *xp = (device const float4 *)((X) + ((t0) + (xt)) * (K) + (k_off) + (xs)); \
        *(threadgroup half4 *)((smX) + (xt) * SGH_STRIDE + (xs))      = half4(xp[0]); \
        *(threadgroup half4 *)((smX) + (xt) * SGH_STRIDE + (xs) + 4u) = half4(xp[1]); \
    } else { \
        *(threadgroup half4 *)((smX) + (xt) * SGH_STRIDE + (xs))      = half4(0.0h); \
        *(threadgroup half4 *)((smX) + (xt) * SGH_STRIDE + (xs) + 4u) = half4(0.0h); \
    } \
}

#define SG64H_MMA_STEP(smX, smW, sg_t, sg_r, C) { \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    for (uint kk = 0u; kk < 32u; kk += 8u) { \
        simdgroup_half8x8 A0, A1, B0, B1, B2, B3; \
        simdgroup_load(A0, (smX) + ((sg_t) +  0u) * SGH_STRIDE + kk, SGH_STRIDE); \
        simdgroup_load(A1, (smX) + ((sg_t) +  8u) * SGH_STRIDE + kk, SGH_STRIDE); \
        simdgroup_load(B0, (smW) + ((sg_r) +  0u) * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_load(B1, (smW) + ((sg_r) +  8u) * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_load(B2, (smW) + ((sg_r) + 16u) * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_load(B3, (smW) + ((sg_r) + 24u) * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true); \
        simdgroup_multiply_accumulate((C)[0][0], A0, B0, (C)[0][0]); \
        simdgroup_multiply_accumulate((C)[0][1], A0, B1, (C)[0][1]); \
        simdgroup_multiply_accumulate((C)[0][2], A0, B2, (C)[0][2]); \
        simdgroup_multiply_accumulate((C)[0][3], A0, B3, (C)[0][3]); \
        simdgroup_multiply_accumulate((C)[1][0], A1, B0, (C)[1][0]); \
        simdgroup_multiply_accumulate((C)[1][1], A1, B1, (C)[1][1]); \
        simdgroup_multiply_accumulate((C)[1][2], A1, B2, (C)[1][2]); \
        simdgroup_multiply_accumulate((C)[1][3], A1, B3, (C)[1][3]); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
}

#define SG64H_STORE_OUT(sm_pool, Y, M, B, r0, t0, sg_t, simd_gid, xt, xs, C) { \
    for (uint half_r = 0u; half_r < 2u; ++half_r) { \
        if (((simd_gid) >> 2) == half_r) { \
            simdgroup_store((C)[0][0], (sm_pool) + ((sg_t) + 0u) * SG64_STRIDE +  0u, SG64_STRIDE); \
            simdgroup_store((C)[0][1], (sm_pool) + ((sg_t) + 0u) * SG64_STRIDE +  8u, SG64_STRIDE); \
            simdgroup_store((C)[0][2], (sm_pool) + ((sg_t) + 0u) * SG64_STRIDE + 16u, SG64_STRIDE); \
            simdgroup_store((C)[0][3], (sm_pool) + ((sg_t) + 0u) * SG64_STRIDE + 24u, SG64_STRIDE); \
            simdgroup_store((C)[1][0], (sm_pool) + ((sg_t) + 8u) * SG64_STRIDE +  0u, SG64_STRIDE); \
            simdgroup_store((C)[1][1], (sm_pool) + ((sg_t) + 8u) * SG64_STRIDE +  8u, SG64_STRIDE); \
            simdgroup_store((C)[1][2], (sm_pool) + ((sg_t) + 8u) * SG64_STRIDE + 16u, SG64_STRIDE); \
            simdgroup_store((C)[1][3], (sm_pool) + ((sg_t) + 8u) * SG64_STRIDE + 24u, SG64_STRIDE); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if ((t0) + (xt) < (B)) { \
            uint rr = (r0) + half_r * 32u + (xs); \
            device float *ydst = (Y) + ((t0) + (xt)) * (M) + rr; \
            threadgroup const float *ysrc = (sm_pool) + (xt) * SG64_STRIDE + (xs); \
            if (rr + 8u <= (M)) { \
                *(device float4 *)(ydst)      = *(threadgroup const float4 *)(ysrc); \
                *(device float4 *)(ydst + 4u) = *(threadgroup const float4 *)(ysrc + 4u); \
            } else { \
                for (uint i = 0u; i < 8u; ++i) { \
                    if (rr + i < (M)) ydst[i] = ysrc[i]; \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
}

// Launch: gridTG = ((M + 63) / 64, (B + 63) / 64, 1), tg = (256, 1, 1)
kernel void gemm_q5_k_sg64(
    device const block_q5_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_pool[64u * SGH_STRIDE]; // 10,240 B -> 3 TGs/core on Apple M2 Max!
    threadgroup half *smW = (threadgroup half *)sm_pool;
    threadgroup half *smX = smW + 64u * SGH_STRIDE;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 64u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 2) * 32u;
    uint sg_t = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    bool valid_r = (r0 + r < M);
    uint r_clamped = min(r0 + r, M - 1u);
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q5_K &b = W[r_clamped * nb + ib];
        uint4 hdr = valid_r ? *(device const uint4 *)&b : uint4(0u);
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);
        uint h0 = valid_r ? ((device const uint *)(b.qh + l8))[0] : 0u;
        uint h1 = valid_r ? ((device const uint *)(b.qh + l8))[1] : 0u;
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uint sh = (sub & 3u) * 8u;
                uint sc = (((sub < 4u) ? sc03 : sc47) >> sh) & 63u;
                uint mn = (((sub < 4u) ? mn03 : mn47) >> sh) & 63u;
                half ds = dm.x * half(sc), ndm = -dm.y * half(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint ql0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint ql1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                uint q0 = ql0 | (((h0 >> sub) & 0x01010101u) << 4);
                uint q1 = ql1 | (((h1 >> sub) & 0x01010101u) << 4);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = fma(half4(as_type<uchar4>(q0)), ds, ndm);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = fma(half4(as_type<uchar4>(q1)), ds, ndm);
            } else {
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(0.0h);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(0.0h);
            }
            SG64H_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), xt, xs)
            SG64H_MMA_STEP(smX, smW, sg_t, sg_r, C)
        }
    }
    SG64H_STORE_OUT(sm_pool, Y, M, B, r0, t0, sg_t, simd_gid, xt, xs, C)
}

kernel void gemm_q6_k_sg64(
    device const block_q6_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_pool[64u * SGH_STRIDE];
    threadgroup half *smW = (threadgroup half *)sm_pool;
    threadgroup half *smX = smW + 64u * SGH_STRIDE;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 64u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 2) * 32u;
    uint sg_t = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3, is = l8 >> 4;
    bool valid_r = (r0 + r < M);
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        half bd = valid_r ? b.d : half(0.0h);
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uint half_i = sub >> 2, q_idx = sub & 3u;
                uint ql_off = half_i * 64u + (q_idx & 1u) * 32u + l8;
                uint qh_off = half_i * 32u + l8;
                uint ql_sh  = (q_idx >= 2u) ? 4u : 0u;
                uint qh_sh  = q_idx * 2u;
                half ds = bd * half(b.scales[half_i * 8u + q_idx * 2u + is]);
                uint ql0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off)));
                uint ql1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.ql + ql_off + 4u)));
                uint qh0 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off)));
                uint qh1 = as_type<uint>(uchar4(*(device const packed_uchar4 *)(b.qh + qh_off + 4u)));
                uint w0  = ((ql0 >> ql_sh) & 0x0F0F0F0Fu) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
                uint w1  = ((ql1 >> ql_sh) & 0x0F0F0F0Fu) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = (half4(as_type<uchar4>(w0)) - half4(32.0h)) * ds;
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = (half4(as_type<uchar4>(w1)) - half4(32.0h)) * ds;
            } else {
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(0.0h);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(0.0h);
            }
            SG64H_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), xt, xs)
            SG64H_MMA_STEP(smX, smW, sg_t, sg_r, C)
        }
    }
    SG64H_STORE_OUT(sm_pool, Y, M, B, r0, t0, sg_t, simd_gid, xt, xs, C)
}

kernel void gemm_q8_0_sg64(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_pool[64u * SGH_STRIDE];
    threadgroup half *smW = (threadgroup half *)sm_pool;
    threadgroup half *smX = smW + 64u * SGH_STRIDE;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 64u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    uint sg_r = (simd_gid >> 2) * 32u;
    uint sg_t = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        if (r0 + r < M) {
            device const block_q8_0 &b = W[(r0 + r) * nb + ib];
            half d = b.d;
            *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(*(device const packed_char4 *)(b.qs + l8))      * d;
            *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(*(device const packed_char4 *)(b.qs + l8 + 4u)) * d;
        } else {
            *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(0.0h);
            *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(0.0h);
        }
        SG64H_LOAD_X(smX, X, K, B, t0, ib << 5, xt, xs)
        SG64H_MMA_STEP(smX, smW, sg_t, sg_r, C)
    }
    SG64H_STORE_OUT(sm_pool, Y, M, B, r0, t0, sg_t, simd_gid, xt, xs, C)
}

kernel void gemm_q4_k_sg64(
    device const block_q4_K *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sm_pool[64u * SGH_STRIDE];
    threadgroup half *smW = (threadgroup half *)sm_pool;
    threadgroup half *smX = smW + 64u * SGH_STRIDE;
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 64u, t0 = tg_id.y * 64u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 8;

    uint sg_r = (simd_gid >> 2) * 32u;
    uint sg_t = (simd_gid & 3u) * 16u;
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    bool valid_r = (r0 + r < M);
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q4_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        half bd  = valid_r ? b.d    : half(0.0h);
        half bdm = valid_r ? b.dmin : half(0.0h);
        for (uint sub = 0u; sub < 8u; ++sub) {
            if (valid_r) {
                uchar sc, mn;
                get_scale_min_k4_dev(sub, b.scales, sc, mn);
                half ds = bd * half(sc), dm = bdm * half(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint q0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint q1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(as_type<uchar4>(q0)) * ds - dm;
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(as_type<uchar4>(q1)) * ds - dm;
            } else {
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(0.0h);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(0.0h);
            }
            SG64H_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), xt, xs)
            SG64H_MMA_STEP(smX, smW, sg_t, sg_r, C)
        }
    }
    SG64H_STORE_OUT(sm_pool, Y, M, B, r0, t0, sg_t, simd_gid, xt, xs, C)
}

// --- Zero-Atomic Grouped MoE Prefill (B = 64..512+, Splash half2[256] pair-table + BN=16/32!) ---
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
kernel void moe_group_b256(
    device const uint *top_ids     [[buffer(0)]], // [B * 8]
    device uint       *exp_pairs   [[buffer(1)]], // [256, stride]
    device uint       *exp_cnt     [[buffer(2)]], // [256]
    device uint       *active_exps [[buffer(3)]], // [256]
    device uint       *active_cnt  [[buffer(4)]], // [1]
    constant uint2    &cfg         [[buffer(5)]], // (n_pairs, stride)
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_act;
    if (tid == 0u) atomic_store_explicit(&tg_act, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = 0u, n_pairs = cfg.x, stride = cfg.y;
    uint base = tid * stride;
    for (uint p = 0u; p < n_pairs; ++p) {
        if (top_ids[p] == tid) {
            exp_pairs[base + c] = p;
            c++;
        }
    }
    exp_cnt[tid] = c;
    if (c > 0u) {
        uint slot = atomic_fetch_add_explicit(&tg_act, 1u, memory_order_relaxed);
        active_exps[slot] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) active_cnt[0] = atomic_load_explicit(&tg_act, memory_order_relaxed);
}

// Launch: gridTG = (512 / 32 = 16, 256, 1), tg = (128, 1, 1) -> BN=16 + Splash half2[256] pair-table (1.68x faster at B=512!)
kernel void moe_gate_up_iq4_xs_sg8_grouped(
    device const block_iq4_xs *W_gate      [[buffer(0)]],
    device const block_iq4_xs *W_up        [[buffer(1)]],
    device const float        *X           [[buffer(2)]], // [B, 2048]
    device const uint         *exp_pairs   [[buffer(3)]], // [256, p_stride]
    device const uint         *exp_cnt     [[buffer(4)]], // [256]
    device const uint         *active_exps [[buffer(5)]], // [256]
    device const uint         *active_cnt  [[buffer(6)]], // [1]
    device float              *h_out       [[buffer(7)]], // [B * 8, 512]
    constant uint             &p_stride    [[buffer(8)]],
    uint2 tg_id                            [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    ushort simd_gid                        [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup half2 pair_lut[256];             // 1024 B: entry b -> (iq4nl[b&15], iq4nl[b>>4])
    threadgroup float sm_pool[32u * SGH_STRIDE]; // 5120 B: smWg[32*40] + smWu[32*40] (aliased as outG/outU[16*36])
    threadgroup half  smX[16u * SGH_STRIDE];     // 1280 B -> 7.42 KB total (4 TGs/core!)
    threadgroup half *smWg = (threadgroup half *)sm_pool;
    threadgroup half *smWu = smWg + 32u * SGH_STRIDE;

    for (uint i = tid; i < 256u; i += 128u) {
        pair_lut[i] = half2(half(kvalues_iq4nl_f[i & 15u]), half(kvalues_iq4nl_f[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    device const uint *ep = exp_pairs + eid * p_stride;
    uint r0 = tg_id.x * 32u;
    uint sg_r = simd_gid * 8u;
    uint r  = tid >> 2;
    uint q4 = tid & 3u;
    uint exp_base = eid * 4096u + (r0 + r) * 8u;
    device const block_iq4_xs *wg = W_gate + exp_base;
    device const block_iq4_xs *wu = W_up   + exp_base;
    uint xt = tid >> 3;        // 0..15
    uint xs = (tid & 7u) << 2; // 0,4,...,28 (float4!)

    for (uint t0 = 0u; t0 < cnt; t0 += 16u) {
        uint bc = min(16u, cnt - t0);
        uint tok_bi = (xt < bc) ? (ep[t0 + xt] >> 3) : 0u;
        simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ibl = 0u; ibl < 8u; ++ibl) {
            device const block_iq4_xs &bg = wg[ibl];
            device const block_iq4_xs &bu = wu[ibl];
            half dg = bg.d, du = bu.d;
            uint sh_g = bg.scales_h, sh_u = bu.scales_h;
            uint sl_g = *(device const uint *)bg.scales_l;
            uint sl_u = *(device const uint *)bu.scales_l;

            #pragma unroll
            for (uint sb = 0u; sb < 8u; ++sb) {
                {
                    int ls = int(((sl_g >> (4u * sb)) & 15u) | (((sh_g >> (2u * sb)) & 3u) << 4)) - 32;
                    half sc = dg * half(ls);
                    uint qv = ((device const uint *)(bg.qs + 16u * sb))[q4];
                    ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                    ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                    half2 p0 = *(threadgroup const half2 *)(plut_b + ev.x);
                    half2 p1 = *(threadgroup const half2 *)(plut_b + od.x);
                    half2 p2 = *(threadgroup const half2 *)(plut_b + ev.y);
                    half2 p3 = *(threadgroup const half2 *)(plut_b + od.y);
                    *(threadgroup half4 *)(smWg + r * SGH_STRIDE + q4 * 4u)       = half4(p0.x, p1.x, p2.x, p3.x) * sc;
                    *(threadgroup half4 *)(smWg + r * SGH_STRIDE + 16u + q4 * 4u) = half4(p0.y, p1.y, p2.y, p3.y) * sc;
                }
                {
                    int ls = int(((sl_u >> (4u * sb)) & 15u) | (((sh_u >> (2u * sb)) & 3u) << 4)) - 32;
                    half sc = du * half(ls);
                    uint qv = ((device const uint *)(bu.qs + 16u * sb))[q4];
                    ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                    ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                    half2 p0 = *(threadgroup const half2 *)(plut_b + ev.x);
                    half2 p1 = *(threadgroup const half2 *)(plut_b + od.x);
                    half2 p2 = *(threadgroup const half2 *)(plut_b + ev.y);
                    half2 p3 = *(threadgroup const half2 *)(plut_b + od.y);
                    *(threadgroup half4 *)(smWu + r * SGH_STRIDE + q4 * 4u)       = half4(p0.x, p1.x, p2.x, p3.x) * sc;
                    *(threadgroup half4 *)(smWu + r * SGH_STRIDE + 16u + q4 * 4u) = half4(p0.y, p1.y, p2.y, p3.y) * sc;
                }
                uint k_off = (ibl << 8) + (sb << 5);
                if (xt < bc) {
                    *(threadgroup half4 *)(smX + xt * SGH_STRIDE + xs) = half4(*(device const float4 *)(X + tok_bi * 2048u + k_off + xs));
                } else {
                    *(threadgroup half4 *)(smX + xt * SGH_STRIDE + xs) = half4(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 A0, Bg, Bu;
                    simdgroup_load(A0, smX  + kk, SGH_STRIDE);
                    simdgroup_load(Bg, smWg + sg_r * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true);
                    simdgroup_load(Bu, smWu + sg_r * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(Cg0, A0, Bg, Cg0);
                    simdgroup_multiply_accumulate(Cu0, A0, Bu, Cu0);
                    if (bc > 8u) {
                        simdgroup_half8x8 A1;
                        simdgroup_load(A1, smX + 8u * SGH_STRIDE + kk, SGH_STRIDE);
                        simdgroup_multiply_accumulate(Cg1, A1, Bg, Cg1);
                        simdgroup_multiply_accumulate(Cu1, A1, Bu, Cu1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float *outG = sm_pool;
        threadgroup float *outU = sm_pool + 16u * SG64_STRIDE;
        simdgroup_store(Cg0, outG + sg_r, SG64_STRIDE);
        simdgroup_store(Cu0, outU + sg_r, SG64_STRIDE);
        if (bc > 8u) {
            simdgroup_store(Cg1, outG + 8u * SG64_STRIDE + sg_r, SG64_STRIDE);
            simdgroup_store(Cu1, outU + 8u * SG64_STRIDE + sg_r, SG64_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (xt < bc) {
            uint pidx = ep[t0 + xt];
            float4 gv = *(threadgroup const float4 *)(outG + xt * SG64_STRIDE + xs);
            float4 uv = *(threadgroup const float4 *)(outU + xt * SG64_STRIDE + xs);
            *(device float4 *)(h_out + pidx * 512u + r0 + xs) = float4(
                silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Launch: gridTG = (2048 / 32 = 64, 256, 1), tg = (128, 1, 1) -> BN=16 for B=96..255
kernel void moe_down_q4_k_sg16_h16_grouped(
    device const block_q4_K *W_down      [[buffer(0)]],
    device const float      *h_in        [[buffer(1)]], // [B * 8, 512]
    device const uint       *exp_pairs   [[buffer(2)]], // [256, p_stride]
    device const uint       *exp_cnt     [[buffer(3)]], // [256]
    device const uint       *active_exps [[buffer(4)]], // [256]
    device const uint       *active_cnt  [[buffer(5)]], // [1]
    device float            *h_down      [[buffer(6)]], // [B * 8, 2048]
    constant uint           &p_stride    [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup float sm_pool[32u * SG64_STRIDE];
    threadgroup half *smW = (threadgroup half *)sm_pool;
    threadgroup half *smX = smW + 32u * SGH_STRIDE;

    device const uint *ep = exp_pairs + eid * p_stride;
    uint r0 = tg_id.x * 32u, sg_r = simd_gid * 8u;
    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    uint xt = tid >> 3, xs = (tid & 7u) << 2;
    device const block_q4_K *wb = W_down + eid * 4096u + (r0 + r) * 2u;

    for (uint t0 = 0u; t0 < cnt; t0 += 16u) {
        uint bc = min(16u, cnt - t0);
        uint pidx = (xt < bc) ? ep[t0 + xt] : 0u;
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ib = 0u; ib < 2u; ++ib) {
            device const block_q4_K &b = wb[ib];
            half bd = b.d, bdm = b.dmin;
            for (uint sub = 0u; sub < 8u; ++sub) {
                uchar sc, mn;
                get_scale_min_k4_dev(sub, b.scales, sc, mn);
                half ds = bd * half(sc), dm = bdm * half(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint q0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint q1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = half4(as_type<uchar4>(q0)) * ds - dm;
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = half4(as_type<uchar4>(q1)) * ds - dm;
                uint k_off = (ib << 8) + (sub << 5);
                if (xt < bc) *(threadgroup half4 *)(smX + xt * SGH_STRIDE + xs) = half4(*(device const float4 *)(h_in + pidx * 512u + k_off + xs));
                else *(threadgroup half4 *)(smX + xt * SGH_STRIDE + xs) = half4(0.0h);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 A0, Bm;
                    simdgroup_load(A0, smX + kk, SGH_STRIDE);
                    simdgroup_load(Bm, smW + sg_r * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(C0, A0, Bm, C0);
                    if (bc > 8u) {
                        simdgroup_half8x8 A1;
                        simdgroup_load(A1, smX + 8u * SGH_STRIDE + kk, SGH_STRIDE);
                        simdgroup_multiply_accumulate(C1, A1, Bm, C1);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(C0, sm_pool + sg_r, SG64_STRIDE);
        if (bc > 8u) simdgroup_store(C1, sm_pool + 8u * SG64_STRIDE + sg_r, SG64_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (xt < bc) {
            *(device float4 *)(h_down + pidx * 2048u + r0 + xs) = *(threadgroup const float4 *)(sm_pool + xt * SG64_STRIDE + xs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Launch: gridTG = (2048 / 32 = 64, 256, 1), tg = (128, 1, 1) -> BN=32 + uint4 header unpack for B>=256 (1.47x faster!)
kernel void moe_down_q4_k_sg32_u4_grouped(
    device const block_q4_K *W_down      [[buffer(0)]],
    device const float      *h_in        [[buffer(1)]], // [B * 8, 512]
    device const uint       *exp_pairs   [[buffer(2)]], // [256, p_stride]
    device const uint       *exp_cnt     [[buffer(3)]], // [256]
    device const uint       *active_exps [[buffer(4)]], // [256]
    device const uint       *active_cnt  [[buffer(5)]], // [1]
    device float            *h_down      [[buffer(6)]], // [B * 8, 2048]
    constant uint           &p_stride    [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];

    threadgroup float sm_pool[32u * SG64_STRIDE]; // 4608 B
    threadgroup half  smX_buf[32u * SGH_STRIDE];  // 2560 B -> 7.16 KB total (4 TGs/core!)
    threadgroup half *smW = (threadgroup half *)sm_pool;

    device const uint *ep = exp_pairs + eid * p_stride;
    uint r0 = tg_id.x * 32u, sg_r = simd_gid * 8u;
    uint r = tid >> 2, l8 = (tid & 3u) << 3;
    uint xt = tid >> 2, xs = (tid & 3u) << 3;
    device const block_q4_K *wb = W_down + eid * 4096u + (r0 + r) * 2u;

    for (uint t0 = 0u; t0 < cnt; t0 += 32u) {
        uint bc = min(32u, cnt - t0);
        uint pidx = (xt < bc) ? ep[t0 + xt] : 0u;
        simdgroup_float8x8 C[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) C[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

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
                uint sc = (((sub < 4u) ? sc03 : sc47) >> sh) & 63u;
                uint mn = (((sub < 4u) ? mn03 : mn47) >> sh) & 63u;
                half ds = dm.x * half(sc), neg_dm = -dm.y * half(mn);
                uint pair = sub >> 1, hi = sub & 1u;
                device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
                uint q0 = hi ? ((qp[0] >> 4) & 0x0F0F0F0Fu) : (qp[0] & 0x0F0F0F0Fu);
                uint q1 = hi ? ((qp[1] >> 4) & 0x0F0F0F0Fu) : (qp[1] & 0x0F0F0F0Fu);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8)      = fma(half4(as_type<uchar4>(q0)), ds, neg_dm);
                *(threadgroup half4 *)(smW + r * SGH_STRIDE + l8 + 4u) = fma(half4(as_type<uchar4>(q1)), ds, neg_dm);
                uint k_off = (ib << 8) + (sub << 5);
                if (xt < bc) {
                    device const float4 *hp = (device const float4 *)(h_in + pidx * 512u + k_off + xs);
                    *(threadgroup half4 *)(smX_buf + xt * SGH_STRIDE + xs)      = half4(hp[0]);
                    *(threadgroup half4 *)(smX_buf + xt * SGH_STRIDE + xs + 4u) = half4(hp[1]);
                } else {
                    *(threadgroup half4 *)(smX_buf + xt * SGH_STRIDE + xs)      = half4(0.0h);
                    *(threadgroup half4 *)(smX_buf + xt * SGH_STRIDE + xs + 4u) = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 Bm;
                    simdgroup_load(Bm, smW + sg_r * SGH_STRIDE + kk, SGH_STRIDE, ulong2(0u, 0u), true);
                    { simdgroup_half8x8 A0; simdgroup_load(A0, smX_buf + kk, SGH_STRIDE); simdgroup_multiply_accumulate(C[0], A0, Bm, C[0]); }
                    if (bc > 8u)  { simdgroup_half8x8 A1; simdgroup_load(A1, smX_buf +  8u * SGH_STRIDE + kk, SGH_STRIDE); simdgroup_multiply_accumulate(C[1], A1, Bm, C[1]); }
                    if (bc > 16u) { simdgroup_half8x8 A2; simdgroup_load(A2, smX_buf + 16u * SGH_STRIDE + kk, SGH_STRIDE); simdgroup_multiply_accumulate(C[2], A2, Bm, C[2]); }
                    if (bc > 24u) { simdgroup_half8x8 A3; simdgroup_load(A3, smX_buf + 24u * SGH_STRIDE + kk, SGH_STRIDE); simdgroup_multiply_accumulate(C[3], A3, Bm, C[3]); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(C[0], sm_pool + sg_r, SG64_STRIDE);
        if (bc > 8u)  simdgroup_store(C[1], sm_pool +  8u * SG64_STRIDE + sg_r, SG64_STRIDE);
        if (bc > 16u) simdgroup_store(C[2], sm_pool + 16u * SG64_STRIDE + sg_r, SG64_STRIDE);
        if (bc > 24u) simdgroup_store(C[3], sm_pool + 24u * SG64_STRIDE + sg_r, SG64_STRIDE);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (xt < bc) {
            device float4 *dst = (device float4 *)(h_down + pidx * 2048u + r0 + xs);
            dst[0] = *(threadgroup const float4 *)(sm_pool + xt * SG64_STRIDE + xs);
            dst[1] = *(threadgroup const float4 *)(sm_pool + xt * SG64_STRIDE + xs + 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Launch: gridTG = (2048 / 4 = 512, 256, 1), tg = (128, 1, 1) -> maxT=1024!
kernel void moe_down_q4_k_noatomic_grouped(
    device const block_q4_K *W_down      [[buffer(0)]],
    device const float      *h_in        [[buffer(1)]], // [B * 8, 512]
    device const uint       *exp_pairs   [[buffer(2)]], // [256, p_stride]
    device const uint       *exp_cnt     [[buffer(3)]], // [256]
    device const uint       *active_exps [[buffer(4)]], // [256]
    device const uint       *active_cnt  [[buffer(5)]], // [1]
    device float            *h_down      [[buffer(6)]], // [B * 8, 2048]
    constant uint           &p_stride    [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    if (tg_id.y >= active_cnt[0]) return;
    uint eid = active_exps[tg_id.y];
    uint cnt = exp_cnt[eid];
    device const uint *ep = exp_pairs + eid * p_stride;

    uint row = tg_id.x * 4u + simd_gid;
    if (row >= 2048u) return;

    uint ib   = (lane >> 4) & 1u;
    uint pair = (lane >> 2) & 3u;
    uint l8   = (lane & 3u) << 3;

    device const block_q4_K &b = W_down[eid * 4096u + row * 2u + ib];
    uchar sc0, mn0, sc1, mn1;
    get_scale_min_k4_dev(2u * pair,      b.scales, sc0, mn0);
    get_scale_min_k4_dev(2u * pair + 1u, b.scales, sc1, mn1);
    float d0 = float(b.d) * float(sc0), m0 = float(b.dmin) * float(mn0);
    float d1 = float(b.d) * float(sc1), m1 = float(b.dmin) * float(mn1);
    device const uint *qp = (device const uint *)(b.qs + pair * 32u + l8);
    uint q0 = qp[0], q1 = qp[1];

    float4 w_lo0 = float4(as_type<uchar4>(q0 & 0x0F0F0F0Fu)) * d0 - m0;
    float4 w_lo1 = float4(as_type<uchar4>(q1 & 0x0F0F0F0Fu)) * d0 - m0;
    float4 w_hi0 = float4(as_type<uchar4>((q0 >> 4) & 0x0F0F0F0Fu)) * d1 - m1;
    float4 w_hi1 = float4(as_type<uchar4>((q1 >> 4) & 0x0F0F0F0Fu)) * d1 - m1;
    uint x_rel = (ib << 8) + (pair << 6) + l8;

    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pidx = ep[ti];
        device const float4 *xp = (device const float4 *)(h_in + pidx * 512u + x_rel);
        float acc = dot(w_lo0, xp[0]) + dot(w_lo1, xp[1]) + dot(w_hi0, xp[8]) + dot(w_hi1, xp[9]);
        float s = simd_sum(acc);
        if (lane == 0u) h_down[pidx * 2048u + row] = s;
    }
}

// Launch: gridTG = (2048 / 256 = 8, B, 1), tg = (256, 1, 1)
kernel void moe_reduce_top8_batch(
    device const float *h_down [[buffer(0)]], // [B * 8, 2048]
    device const float *top_w  [[buffer(1)]], // [B, 8]
    device float       *y_out  [[buffer(2)]], // [B, 2048]
    uint2 gid                  [[thread_position_in_grid]])
{
    uint d  = gid.x;
    uint bi = gid.y;
    if (d >= 2048u) return;
    device const float *tw = top_w + bi * 8u;
    uint base = bi * 8u;
    float acc = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        acc += tw[s] * h_down[(base + s) * 2048u + d];
    }
    y_out[bi * 2048u + d] = acc;
}

// ============================================================================
// 17. Sprint L: GPU-Resident QSA Top-512 Selection & GQA-8 Shared-KV FlashAttention
//     Eliminates 10-16 GPU->CPU pipeline drains/step & cuts KV cache reads 8x!
// ============================================================================

inline uint float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Exact 4-pass 8-bit radix Top-512 selector (supports n_vis <= 8192 -> 32768 ctx).
// Early-exits when the cut bin finishes at an exact boundary (next_rem == cnt, skipping remaining
// passes + tie-breaking prefix sum), uses float4 final bitmask loads and uint4 position stores.
// Emits sel_pos[bi, 0..sel_len[bi]-1] in strictly ascending order + unconditional tail!
// Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
kernel void qsa_indexer_topk512_select(
    device const float *scores  [[buffer(0)]],
    device uint        *sel_pos [[buffer(1)]],
    device uint        *sel_len [[buffer(2)]],
    constant uint4     &params  [[buffer(3)]], // (pos0, max_b, 0, 0)
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    uint bi = tg_id;
    uint pos = params.x + bi;
    uint max_b = params.y;
    uint n_vis = (pos + 1u) >> 2;
    device uint *dst = sel_pos + bi * 2056u;
    if (n_vis <= 512u) {
        for (uint p = tid; p <= pos; p += 256u) dst[p] = p;
        if (tid == 0u) sel_len[bi] = pos + 1u;
        return;
    }

    device const float *sb = scores + bi * max_b;
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = 512u; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        uint pval = sh_prefix_val;
        uint rem  = sh_remaining;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint b = tid; b < n_vis; b += 256u) {
                uint k = float_to_ordered_u32(sb[b]);
                atomic_fetch_add_explicit(&hist[k >> 24], 1u, memory_order_relaxed);
            }
        } else {
            for (uint b = tid; b < n_vis; b += 256u) {
                uint k = float_to_ordered_u32(sb[b]);
                if ((k & mask) == pval) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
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

    uint k512 = sh_prefix_val;
    bool exact_b = (sh_exact_boundary != 0u);
    bool aligned4 = (((bi * max_b) & 3u) == 0u);
    uint n_words = (n_vis + 31u) >> 5;
    uint mask_gt = 0u, mask_eq = 0u;
    if (tid < n_words) {
        uint b0 = tid << 5;
        uint n_loc = min(32u, n_vis - b0);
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
    uint out_b = (f_inc - f_cnt) + sg_tot[sg];

    uint m = final_mask;
    while (m != 0u) {
        uint bit = ctz(m);
        m &= m - 1u;
        uint p0 = ((tid << 5) + bit) * 4u;
        ((device uint4 *)(dst + out_b * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
        out_b++;
    }

    uint tail_start = n_vis * 4u;
    uint tail_len = (pos + 1u) - tail_start;
    if (tid < tail_len) dst[2048u + tid] = tail_start + tid;
    if (tid == 0u) sel_len[bi] = 2048u + tail_len;
}

// All eight query heads in a threadgroup share the K/V tile. Keep both loops
// fixed-size so Metal can unroll them and keep scores in registers. Mask the
// last partial tile before both max and sum, including non-aligned split ends.
struct QsaPartial {
    float4 lo, hi;
    float max_log2, sum;
};

template <bool Sparse>
inline QsaPartial qsa_gqa8_partial(
    device const float4 *qp, device const half *K_cache, device const half *V_cache,
    device const uint *sp, uint begin, uint end, uint hk, uint sg, uint lane,
    threadgroup half4 (&shK)[8][64], threadgroup half4 (&shV)[8][64])
{
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    half4 q0 = half4(qp[0] * kScaleLog2E), q1 = half4(qp[1] * kScaleLog2E);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    uint l2 = lane * 2u;

    for (uint base = begin; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        if (sg < cnt) {
            uint t = Sparse ? sp[base + sg] : base + sg;
            uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
            device const half4 *kt = (device const half4 *)(K_cache + kv_off);
            device const half4 *vt = (device const half4 *)(V_cache + kv_off);
            shK[sg][l2]      = kt[0];
            shK[sg][l2 + 1u] = kt[1];
            shV[sg][l2]      = vt[0];
            shV[sg][l2 + 1u] = vt[1];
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
            // Weights are nonnegative. Make each addition depend on the last
            // sum so fast math cannot reassociate the unrolled denominator.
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

inline void qsa_gqa8_store(QsaPartial p, device const float *G_attn, device float *out, uint head_off) {
    float inv_l = (p.sum > 0.0f) ? (1.0f / p.sum) : 0.0f;
    device const float4 *gp = (device const float4 *)(G_attn + head_off);
    float4 g0 = gp[0], g1 = gp[1];
    device float4 *op = (device float4 *)(out + head_off);
    op[0] = (p.lo * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    op[1] = (p.hi * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

// GQA-8 Shared-KV Sparse FlashAttention-2 (8-token block exp2 softmax, 1 TG = all 8 Q heads of KV head hk!)
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_batch(
    device const float *Q_rot   [[buffer(0)]],
    device const float *G_attn  [[buffer(1)]],
    device const half  *K_cache [[buffer(2)]],
    device const half  *V_cache [[buffer(3)]],
    device const uint  *sel_pos [[buffer(4)]],
    device const uint  *sel_len [[buffer(5)]],
    device float       *out     [[buffer(6)]],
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
    QsaPartial p = qsa_gqa8_partial<true>(
        qp, K_cache, V_cache, sp, 0u, n_sel, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Split-K GQA-8 Shared-KV Sparse FlashAttention-2 for small B
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_splitk(
    device const float *Q_rot   [[buffer(0)]],
    device const half  *K_cache [[buffer(1)]],
    device const half  *V_cache [[buffer(2)]],
    device const uint  *sel_pos [[buffer(3)]],
    device const uint  *sel_len [[buffer(4)]],
    device float       *part_o  [[buffer(5)]], // [B, n_splits, 16, 256]
    device float2      *part_ml [[buffer(6)]], // [B, n_splits, 16] (m in log2 space!)
    constant uint      &n_splits[[buffer(7)]],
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
    QsaPartial p = qsa_gqa8_partial<true>(
        qp, K_cache, V_cache, sp, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// GQA-8 Shared-KV Dense Causal FlashAttention-2 (pos0 + B <= 2051)
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_batch(
    device const float *Q_rot   [[buffer(0)]],
    device const float *G_attn  [[buffer(1)]],
    device const half  *K_cache [[buffer(2)]],
    device const half  *V_cache [[buffer(3)]],
    device float       *out     [[buffer(4)]],
    constant uint      &pos0    [[buffer(5)]],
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
    QsaPartial p = qsa_gqa8_partial<false>(
        qp, K_cache, V_cache, nullptr, 0u, seq_len, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Split-K GQA-8 Shared-KV Dense Causal FlashAttention-2 for small B (seq_len >= 256)
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_splitk(
    device const float *Q_rot   [[buffer(0)]],
    device const half  *K_cache [[buffer(1)]],
    device const half  *V_cache [[buffer(2)]],
    device float       *part_o  [[buffer(3)]], // [B, n_splits, 16, 256]
    device float2      *part_ml [[buffer(4)]], // [B, n_splits, 16] (m in log2 space!)
    constant uint2     &params  [[buffer(5)]], // (pos0, n_splits)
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
    QsaPartial p = qsa_gqa8_partial<false>(
        qp, K_cache, V_cache, nullptr, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// Merge Split-K partial outputs (m in log2 space!) + apply G_attn sigmoid gate
// Launch: gridTG = (16, B, 1), tg = (32, 1, 1)
kernel void qsa_attn_splitk_reduce(
    device const float  *part_o  [[buffer(0)]],
    device const float2 *part_ml [[buffer(1)]],
    device const float  *G_attn  [[buffer(2)]],
    device float        *out     [[buffer(3)]],
    constant uint       &n_splits[[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x, bi = tg_id.y;
    float m_tot = -INFINITY;
    for (uint s = 0u; s < n_splits; ++s) {
        float2 ml = part_ml[(bi * n_splits + s) * 16u + h];
        if (ml.y > 0.0f) m_tot = max(m_tot, ml.x);
    }
    float l_tot = 0.0f;
    float4 fo0 = float4(0.0f), fo1 = float4(0.0f);
    for (uint s = 0u; s < n_splits; ++s) {
        uint slot = (bi * n_splits + s) * 16u + h;
        float2 ml = part_ml[slot];
        if (ml.y > 0.0f) {
            float w = fast::exp2(ml.x - m_tot);
            l_tot += ml.y * w;
            device const float4 *po = (device const float4 *)(part_o + slot * 256u + lane * 8u);
            fo0 = fma(float4(w), po[0], fo0);
            fo1 = fma(float4(w), po[1], fo1);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *gp = (device const float4 *)(G_attn + head_off);
    float4 g0 = gp[0], g1 = gp[1];
    device float4 *op = (device float4 *)(out + head_off);
    op[0] = (fo0 * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    op[1] = (fo1 * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

// ============================================================================
// 17. Sprint M: Q8_0 Quantized QSA KV Cache (Aligned Separate Scale Arrays)
//     K_q / V_q: int8_t[max_ctx, 2, 256], K_sc / V_sc: half[max_ctx, 2, 8]
//     272 B vs 512 B per 256-dim KV head (-330 MiB at 32K ctx, ~1.88x less BW!)
// ============================================================================

// Block-32 symmetric Q8_0 quantization across 1 SIMDgroup (32 lanes = 1 block of 32 dims).
inline void qsa_quant_store_q8_blk32(
    float val, device char *q_dst, device half *sc_dst, uint blk, uint lane)
{
    float amax = simd_max(fabs(val));
    half hsc = half(amax * (1.0f / 127.0f));
    float fsc = float(hsc);
    float inv_sc = (fsc > 0.0f) ? (1.0f / fsc) : 0.0f;
    int q = int(rint(clamp(val * inv_sc, -127.0f, 127.0f)));
    q_dst[blk * 32u + lane] = char(q);
    if (lane == 0u) sc_dst[blk] = hsc;
}

// Single-token Q/K RMSNorm + IMRoPE(64) + fused block-32 Q8_0 KV store.
// Launch: 18 SIMDgroups (5 TGs of 128): 0..15 = Q heads, 16..17 = K/V heads
kernel void qsa_qknorm_rope_kvstore_q8(
    device const float *Q_full   [[buffer(0)]],  // [16 * 512]
    device const float *K_raw    [[buffer(1)]],  // [2 * 256]
    device const float *V_raw    [[buffer(2)]],  // [2 * 256]
    device const float *w_qnorm  [[buffer(3)]],  // [256]
    device const float *w_knorm  [[buffer(4)]],  // [256]
    device float       *Q_out    [[buffer(5)]],  // [16 * 256]
    device float       *G_out    [[buffer(6)]],  // [16 * 256]
    device char        *K_q      [[buffer(7)]],  // [max_ctx, 2, 256]
    device char        *V_q      [[buffer(8)]],  // [max_ctx, 2, 256]
    device half        *K_sc     [[buffer(9)]],  // [max_ctx, 2, 8]
    device half        *V_sc     [[buffer(10)]], // [max_ctx, 2, 8]
    constant uint      &pos      [[buffer(11)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint idx = tg_id * 4u + simd_gid;
    if (idx >= 18u) return;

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

// Batched Q/K RMSNorm + IMRoPE(64) + fused block-32 Q8_0 KV store.
// Launch: gridTG = (5, B, 1), tg = (128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_batch_q8(
    device const float *Q_full   [[buffer(0)]],  // [B, 8192]
    device const float *K_raw    [[buffer(1)]],  // [B, 512]
    device const float *V_raw    [[buffer(2)]],  // [B, 512]
    device const float *w_qnorm  [[buffer(3)]],  // [256]
    device const float *w_knorm  [[buffer(4)]],  // [256]
    device float       *Q_out    [[buffer(5)]],  // [B, 4096]
    device float       *G_out    [[buffer(6)]],  // [B, 4096]
    device char        *K_q      [[buffer(7)]],  // [max_ctx, 2, 256]
    device char        *V_q      [[buffer(8)]],  // [max_ctx, 2, 256]
    device half        *K_sc     [[buffer(9)]],  // [max_ctx, 2, 8]
    device half        *V_sc     [[buffer(10)]], // [max_ctx, 2, 8]
    constant uint      &pos0     [[buffer(11)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u) return;
    uint pos = pos0 + bi;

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
        float theta = float(pos) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        for (uint i = 64u + lane; i < 256u; i += 32u) qo[i] = qh[i] * inv * w_qnorm[i];
    } else {
        uint kh_i = idx - 16u;
        device const float *kh = K_raw + bi * 512u + kh_i * 256u;
        device const float *vh = V_raw + bi * 512u + kh_i * 256u;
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

// Per-head 4-SIMDgroup Q8_0 dense decode attention (seq_len < 256 or reference path).
// Launch: gridTG = (16, 1, 1), tg = (128, 1, 1)
kernel void qsa_attn_decode_dense_q8(
    device const float *Q_rot   [[buffer(0)]], // [16, 256]
    device const float *G_attn  [[buffer(1)]], // [16, 256]
    device const char  *K_q     [[buffer(2)]], // [max_ctx, 2, 256]
    device const char  *V_q     [[buffer(3)]], // [max_ctx, 2, 256]
    device const half  *K_sc    [[buffer(4)]], // [max_ctx, 2, 8]
    device const half  *V_sc    [[buffer(5)]], // [max_ctx, 2, 8]
    device float       *out     [[buffer(6)]], // [16, 256]
    constant uint      &seq_len [[buffer(7)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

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

// Per-head 4-SIMDgroup Q8_0 batched causal attention.
// Launch: gridTG = (16, B, 1), tg = (128, 1, 1)
kernel void qsa_attn_batch_causal_q8(
    device const float *Q_rot   [[buffer(0)]], // [B, 4096]
    device const float *G_attn  [[buffer(1)]], // [B, 4096]
    device const char  *K_q     [[buffer(2)]], // [max_ctx, 2, 256]
    device const char  *V_q     [[buffer(3)]], // [max_ctx, 2, 256]
    device const half  *K_sc    [[buffer(4)]], // [max_ctx, 2, 8]
    device const half  *V_sc    [[buffer(5)]], // [max_ctx, 2, 8]
    device float       *out     [[buffer(6)]], // [B, 4096]
    constant uint      &pos0    [[buffer(7)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h   = tg_id.x;
    uint bi  = tg_id.y;
    uint hk  = h >> 3;
    uint blk = lane >> 2;
    uint seq_len  = pos0 + bi + 1u;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    float m_max = -INFINITY, l_sum = 0.0f;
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

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

// Per-head 4-SIMDgroup Q8_0 sparse attention (CPU fallback / reference path).
// Launch: gridTG = (16, B, 1), tg = (128, 1, 1)
kernel void qsa_attn_sparse_batch_q8(
    device const float *Q_rot   [[buffer(0)]], // [B, 4096]
    device const float *G_attn  [[buffer(1)]], // [B, 4096]
    device const char  *K_q     [[buffer(2)]], // [max_ctx, 2, 256]
    device const char  *V_q     [[buffer(3)]], // [max_ctx, 2, 256]
    device const half  *K_sc    [[buffer(4)]], // [max_ctx, 2, 8]
    device const half  *V_sc    [[buffer(5)]], // [max_ctx, 2, 8]
    device const uint  *sel_pos [[buffer(6)]], // [B, 2056]
    device const uint  *sel_len [[buffer(7)]], // [B]
    device float       *out     [[buffer(8)]], // [B, 4096]
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint simd_gid               [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h   = tg_id.x;
    uint bi  = tg_id.y;
    uint hk  = h >> 3;
    uint blk = lane >> 2;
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

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = fo0 * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        op[1] = fo1 * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    }
}

// GQA-8 Shared-KV Q8_0 partial attention (all 8 Q heads share 8-token K/V tile!).
// Loads compact Q8_0 (272 B/head, 1.88x less DRAM/SLC BW) and dequantizes ONCE per token
// into threadgroup half4 so the 8x unrolled inner loop uses Apple Silicon's free F16->F32 FMA!
template <bool Sparse>
inline QsaPartial qsa_gqa8_partial_q8(
    device const float4 *qp,
    device const char *K_q, device const half *K_sc,
    device const char *V_q, device const half *V_sc,
    device const uint *sp, uint begin, uint end, uint hk, uint sg, uint lane,
    threadgroup half4 (&shK)[8][64], threadgroup half4 (&shV)[8][64])
{
    constexpr float kScaleLog2E = 0.0625f * 1.4426950408889634f;
    float4 q0 = qp[0] * kScaleLog2E, q1 = qp[1] * kScaleLog2E;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    uint l2 = lane * 2u;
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
            float s = simd_sum(dot(q0, float4(shK[k][l2])) + dot(q1, float4(shK[k][l2 + 1u])));
            if (k >= cnt) s = -INFINITY;
            sc[k] = s;
            tile_max = max(tile_max, s);
        }
        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        l_sum *= exp_old;
        o0 *= exp_old;
        o1 *= exp_old;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float w = k < cnt ? fast::exp2(sc[k] - tile_max) : 0.0f;
            l_sum = max(l_sum, l_sum + w);
            o0 = fma(float4(w), float4(shV[k][l2]),      o0);
            o1 = fma(float4(w), float4(shV[k][l2 + 1u]), o1);
        }
        m_max = tile_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return {o0, o1, m_max, l_sum};
}

// GQA-8 Shared-KV Q8_0 Sparse FlashAttention-2
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_batch_q8(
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
    QsaPartial p = qsa_gqa8_partial_q8<true>(
        qp, K_q, K_sc, V_q, V_sc, sp, 0u, n_sel, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Split-K GQA-8 Shared-KV Q8_0 Sparse FlashAttention-2
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_sparse_gqa8_splitk_q8(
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
    QsaPartial p = qsa_gqa8_partial_q8<true>(
        qp, K_q, K_sc, V_q, V_sc, sp, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// GQA-8 Shared-KV Q8_0 Dense Causal FlashAttention-2
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_batch_q8(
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
    QsaPartial p = qsa_gqa8_partial_q8<false>(
        qp, K_q, K_sc, V_q, V_sc, nullptr, 0u, seq_len, hk, sg, lane, shK, shV);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// Split-K GQA-8 Shared-KV Q8_0 Dense Causal FlashAttention-2
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_causal_gqa8_splitk_q8(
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
    QsaPartial p = qsa_gqa8_partial_q8<false>(
        qp, K_q, K_sc, V_q, V_sc, nullptr, s_lo, s_hi, hk, sg, lane, shK, shV);
    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// ============================================================================
// 18. Sprint M: Certified Two-Stage Exact 248K LM Head
//     Group-32 Mid-Riser Q4_0 SoA Sketch + Cauchy-Schwarz Pruning (100% Lossless Greedy Argmax!)
//     - Reuses rows [0..81919] + [248040..248167] directly for blk.40 drafting (-94.5 MiB saved!)
//     - 100% GPU-resident via MTLDispatchThreadgroupsIndirectArguments (ZERO CPU<->GPU sync!)
// ============================================================================

#define CERT_SGH64_STRIDE 72u

// Unified exact Q6_K single-row dot product (1 SIMDgroup = 32 lanes) shared across
// cert_lm_lb_top4_exact, cert_lm_q6k_survivors, and cert_lm_q6k_fallback for 0-ULP consistency.
inline float q6k_exact_dot_sg(
    device const block_q6_K *W_row,
    device const float      *x,
    uint nb,
    ushort lane)
{
    uint l  = lane;
    uint is = l >> 4;
    float acc = 0.0f;
    for (uint ib = 0u; ib < nb; ++ib) {
        device const block_q6_K &b = W_row[ib];
        float bd = float(b.d);
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            device const float *xp = x + (ib << 8) + (half_i << 7) + l;
            float xv0 = xp[0], xv1 = xp[32], xv2 = xp[64], xv3 = xp[96];
            uint ql_off = half_i * 64u + l;
            uint qh_off = half_i * 32u + l;
            uint sc_off = half_i * 8u + is;
            uchar ql0 = b.ql[ql_off];
            uchar ql1 = b.ql[ql_off + 32u];
            uchar qhv = b.qh[qh_off];
            float q1 = float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float q2 = float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float q3 = float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32);
            float q4 = float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32);
            float s = float(b.scales[sc_off + 0]) * q1 * xv0
                    + float(b.scales[sc_off + 2]) * q2 * xv1
                    + float(b.scales[sc_off + 4]) * q3 * xv2
                    + float(b.scales[sc_off + 6]) * q4 * xv3;
            acc += bd * s;
        }
    }
    return simd_sum(acc);
}

// One-time startup GPU repack: full 248,320 Q6_K rows -> mid-riser Q4_0 SoA (2-iter LS) + certified error norm e_i
// Launch: gridTG = (M, 1, 1), tg = (64, 1, 1)
kernel void repack_q6k_to_q4_0_full(
    device const block_q6_K *W_q6k   [[buffer(0)]], // [M, 8]
    device uint4            *out_qs  [[buffer(1)]], // [M, 64]
    device half             *out_sc  [[buffer(2)]], // [M, 64]
    device float            *out_err [[buffer(3)]], // [M] certified ||w_i - w_hat_i||_2 + FP16/FP32 margin
    constant uint4          &cfg     [[buffer(4)]], // (M, 0, 0, 0)
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint row = tg_id;
    uint b32 = tid;
    if (row >= cfg.x || b32 >= 64u) return;

    uint q6_ib  = b32 >> 3;
    uint sub    = b32 & 7u;
    uint half_i = sub >> 2;
    uint q_idx  = sub & 3u;

    device const block_q6_K &b = W_q6k[row * 8u + q6_ib];
    float bd = float(b.d);
    float s0 = bd * float(b.scales[half_i * 8u + q_idx * 2u + 0u]);
    float s1 = bd * float(b.scales[half_i * 8u + q_idx * 2u + 1u]);
    device const uchar *ql_p = b.ql + half_i * 64u + (q_idx & 1u) * 32u;
    device const uchar *qh_p = b.qh + half_i * 32u;
    uint qh_sh = q_idx * 2u;

    float v[32];
    float amax = 0.0f;
    float w_sq = 0.0f;
    for (uint l = 0u; l < 32u; ++l) {
        uchar ql = ql_p[l];
        uchar qh = qh_p[l];
        uint q4 = (q_idx >= 2u) ? (ql >> 4) : (ql & 0xFu);
        uint q2 = (qh >> qh_sh) & 3u;
        float val = ((l < 16u) ? s0 : s1) * float(int(q4 | (q2 << 4)) - 32);
        v[l] = val;
        amax = max(amax, abs(val));
        w_sq += val * val;
    }

    // Mid-riser Q4_0 {-7.5 .. +7.5} with 2-iteration L2-optimal scale refinement
    float d = amax / 7.5f;
    if (d > 1e-12f) {
        for (uint iter = 0u; iter < 2u; ++iter) {
            float inv_d = 1.0f / d;
            float num = 0.0f, den = 0.0f;
            for (uint l = 0u; l < 32u; ++l) {
                int qi = clamp(int(floor(v[l] * inv_d + 8.0f)), 0, 15);
                float qf = float(qi) - 7.5f;
                num += v[l] * qf;
                den += qf * qf;
            }
            if (den > 0.0f) d = max(num / den, 1e-12f);
        }
    }

    half dh = half(d);
    float d_actual = float(dh);
    float inv_da = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;

    float err_sq = 0.0f;
    uint words[4];
    for (uint w = 0u; w < 4u; ++w) {
        uint packed = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            uint l = w * 4u + j;
            int qlo = (d_actual > 0.0f) ? clamp(int(floor(v[l]       * inv_da + 8.0f)), 0, 15) : 0;
            int qhi = (d_actual > 0.0f) ? clamp(int(floor(v[l + 16u] * inv_da + 8.0f)), 0, 15) : 0;
            float wh0 = float(dh * (half(qlo) - 7.5h));
            float wh1 = float(dh * (half(qhi) - 7.5h));
            float e0 = v[l]       - wh0;
            float e1 = v[l + 16u] - wh1;
            err_sq += e0 * e0 + e1 * e1;
            packed |= (uint(qlo) | (uint(qhi) << 4)) << (j * 8u);
        }
        words[w] = packed;
    }
    out_qs[row * 64u + b32] = uint4(words[0], words[1], words[2], words[3]);
    out_sc[row * 64u + b32] = dh;

    float sg_e = simd_sum(err_sq);
    float sg_w = simd_sum(w_sq);
    threadgroup float sh_e[2];
    threadgroup float sh_w[2];
    if (lane == 0u) { sh_e[simd_gid] = sg_e; sh_w[simd_gid] = sg_w; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_e = sqrt(sh_e[0] + sh_e[1]);
        float tot_w = sqrt(sh_w[0] + sh_w[1]);
        // Certified upper bound covering both FP32 (B=1..3) and half8x8 MMA (B=4..7) rounding!
        out_err[row] = tot_e * 1.0005f + tot_w * 1.5e-3f + 1e-6f;
    }
}

// Fast register-resident Q4_0 SoA GEMM for B = 2..3 (NR=4 rows/SG = 16 rows/TG, 100% coalesced, 0 barriers!)
// Launch: gridTG = ((M + 15) / 16, 1, 1), tg = (128, 1, 1)
kernel void gemm_q4_0_soa_b3(
    device const uint4 *W_qs [[buffer(0)]],
    device const half  *W_sc [[buffer(1)]],
    device const float *X    [[buffer(2)]],
    device float       *Y    [[buffer(3)]],
    constant uint4     &dims [[buffer(4)]], // (K, M, B, 0)
    uint tg_id               [[threadgroup_position_in_grid]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    uint K = dims.x, M = dims.y, B = dims.z;
    uint row0 = (tg_id * 4u + simd_gid) * 4u;
    if (row0 >= M) return;
    uint nb = K >> 5;
    uint r1 = min(row0 + 1u, M - 1u);
    uint r2 = min(row0 + 2u, M - 1u);
    uint r3 = min(row0 + 3u, M - 1u);

    device const uint *q0 = (device const uint *)(W_qs + row0 * nb);
    device const uint *q1 = (device const uint *)(W_qs + r1 * nb);
    device const uint *q2 = (device const uint *)(W_qs + r2 * nb);
    device const uint *q3 = (device const uint *)(W_qs + r3 * nb);
    device const half *s0 = W_sc + row0 * nb;
    device const half *s1 = W_sc + r1 * nb;
    device const half *s2 = W_sc + r2 * nb;
    device const half *s3 = W_sc + r3 * nb;

    uint b_lane = lane >> 2;
    uint sub    = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    for (uint ib = b_lane; ib < nb; ib += 8u) {
        uint qidx = (ib << 2) + sub;
        uint qv0 = q0[qidx], qv1 = q1[qidx], qv2 = q2[qidx], qv3 = q3[qidx];
        float sc0 = float(s0[ib]), sc1 = float(s1[ib]), sc2 = float(s2[ib]), sc3 = float(s3[ib]);
        float4 u0l = float4(as_type<uchar4>(qv0 & 0x0F0F0F0Fu)), u0h = float4(as_type<uchar4>((qv0 >> 4) & 0x0F0F0F0Fu));
        float4 u1l = float4(as_type<uchar4>(qv1 & 0x0F0F0F0Fu)), u1h = float4(as_type<uchar4>((qv1 >> 4) & 0x0F0F0F0Fu));
        float4 u2l = float4(as_type<uchar4>(qv2 & 0x0F0F0F0Fu)), u2h = float4(as_type<uchar4>((qv2 >> 4) & 0x0F0F0F0Fu));
        float4 u3l = float4(as_type<uchar4>(qv3 & 0x0F0F0F0Fu)), u3h = float4(as_type<uchar4>((qv3 >> 4) & 0x0F0F0F0Fu));

        #define Q40_B3_TOK(TIDX, A0, A1, A2, A3) { \
            device const float4 *xp = (device const float4 *)(X + (TIDX) * K + (ib << 5)); \
            float4 xl = xp[sub], xh = xp[sub + 4u]; \
            float sx = 7.5f * (((xl.x + xl.y) + (xl.z + xl.w)) + ((xh.x + xh.y) + (xh.z + xh.w))); \
            A0 += sc0 * (dot(u0l, xl) + dot(u0h, xh) - sx); \
            A1 += sc1 * (dot(u1l, xl) + dot(u1h, xh) - sx); \
            A2 += sc2 * (dot(u2l, xl) + dot(u2h, xh) - sx); \
            A3 += sc3 * (dot(u3l, xl) + dot(u3h, xh) - sx); \
        }
        Q40_B3_TOK(0u, a0, a1, a2, a3)
        if (B > 1u) Q40_B3_TOK(1u, b0, b1, b2, b3)
        if (B > 2u) Q40_B3_TOK(2u, c0, c1, c2, c3)
        #undef Q40_B3_TOK
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (B > 1u) { b0 = simd_sum(b0); b1 = simd_sum(b1); b2 = simd_sum(b2); b3 = simd_sum(b3); }
    if (B > 2u) { c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3); }
    if (lane == 0u) {
        Y[0u * M + row0] = a0;
        if (row0 + 1u < M) Y[0u * M + row0 + 1u] = a1;
        if (row0 + 2u < M) Y[0u * M + row0 + 2u] = a2;
        if (row0 + 3u < M) Y[0u * M + row0 + 3u] = a3;
        if (B > 1u) {
            Y[1u * M + row0] = b0;
            if (row0 + 1u < M) Y[1u * M + row0 + 1u] = b1;
            if (row0 + 2u < M) Y[1u * M + row0 + 2u] = b2;
            if (row0 + 3u < M) Y[1u * M + row0 + 3u] = b3;
        }
        if (B > 2u) {
            Y[2u * M + row0] = c0;
            if (row0 + 1u < M) Y[2u * M + row0 + 1u] = c1;
            if (row0 + 2u < M) Y[2u * M + row0 + 2u] = c2;
            if (row0 + 3u < M) Y[2u * M + row0 + 3u] = c3;
        }
    }
}

// Fast half8x8 MMA -> FP32 accum Q4_0 SoA GEMM for B = 4..7 (BM=32, BN=8, BK=64, 5.76 KB TG SRAM, maxT=1024!)
// Launch: gridTG = ((M + 31) / 32, (B + 7) / 8, 1), tg = (128, 1, 1)
kernel void gemm_q4_0_soa_sg8(
    device const uint4 *W_qs [[buffer(0)]],
    device const half  *W_sc [[buffer(1)]],
    device const float *X    [[buffer(2)]],
    device float       *Y    [[buffer(3)]],
    constant uint4     &dims [[buffer(4)]], // (K, M, B, 0)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]])
{
    threadgroup half smW[32u * CERT_SGH64_STRIDE]; // 4608 B
    threadgroup half smX[8u  * CERT_SGH64_STRIDE]; // 1152 B -> 5.76 KB total (alias smOut over smW!)

    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 32u, t0 = tg_id.y * 8u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;
    uint sg_r = simd_gid * 8u;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = tid >> 2;
    uint sub = tid & 3u;
    bool valid_r = (r0 + r < M);
    uint r_clamped = min(r0 + r, M - 1u);
    device const uint *qp = (device const uint *)(W_qs + r_clamped * nb);
    device const half *sp = W_sc + r_clamped * nb;

    uint xt = tid >> 4;
    uint xs = (tid & 15u) << 2;

    for (uint ib = 0u; ib < nb; ib += 2u) {
        if (valid_r) {
            uint qv0 = qp[(ib << 2) + sub];
            half sc0 = sp[ib];
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + (sub << 2))        = (half4(as_type<uchar4>(qv0 & 0x0F0F0F0Fu)) - half4(7.5h)) * sc0;
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 16u + (sub << 2))  = (half4(as_type<uchar4>((qv0 >> 4) & 0x0F0F0F0Fu)) - half4(7.5h)) * sc0;

            uint qv1 = qp[((ib + 1u) << 2) + sub];
            half sc1 = sp[ib + 1u];
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 32u + (sub << 2))  = (half4(as_type<uchar4>(qv1 & 0x0F0F0F0Fu)) - half4(7.5h)) * sc1;
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 48u + (sub << 2))  = (half4(as_type<uchar4>((qv1 >> 4) & 0x0F0F0F0Fu)) - half4(7.5h)) * sc1;
        } else {
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + (sub << 2))        = half4(0.0h);
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 16u + (sub << 2))  = half4(0.0h);
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 32u + (sub << 2))  = half4(0.0h);
            *(threadgroup half4 *)(smW + r * CERT_SGH64_STRIDE + 48u + (sub << 2))  = half4(0.0h);
        }
        if (t0 + xt < B) {
            *(threadgroup half4 *)(smX + xt * CERT_SGH64_STRIDE + xs) = half4(*(device const float4 *)(X + (t0 + xt) * K + (ib << 5) + xs));
        } else {
            *(threadgroup half4 *)(smX + xt * CERT_SGH64_STRIDE + xs) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 A, Bm;
            simdgroup_load(A,  smX + kk, CERT_SGH64_STRIDE);
            simdgroup_load(Bm, smW + sg_r * CERT_SGH64_STRIDE + kk, CERT_SGH64_STRIDE, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(C, A, Bm, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *smOut = (threadgroup float *)smW;
    SG8_STORE_OUT(smOut, Y, M, B, r0, t0, sg_r, tid, C)
}

// Compute x_norm[t] = ||x_t||_2 and reset surv_count[t] (forces exact Q6_K fallback if ||x|| risks FP16 overflow!)
// Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
kernel void cert_lm_xnorm_reset(
    device const float *X          [[buffer(0)]],
    device float       *x_norm     [[buffer(1)]],
    device uint        *surv_count [[buffer(2)]],
    constant uint2     &cfg        [[buffer(3)]], // (K, surv_cap)
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint t = tg_id;
    uint K = cfg.x, cap = cfg.y;
    device const float4 *xp = (device const float4 *)(X + t * K);
    uint n4 = K >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = xp[i];
        ss += dot(v, v);
    }
    float sg = simd_sum(ss);
    threadgroup float sh[8];
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float val = (lane < 8u) ? sh[lane] : 0.0f;
        float tot = simd_sum(val);
        if (lane == 0u) {
            if (isnan(tot) || isinf(tot) || tot > 9.0e8f) {
                x_norm[t] = INFINITY;
                surv_count[t] = cap + 1u;
            } else {
                x_norm[t] = sqrt(tot);
                surv_count[t] = 0u;
            }
        }
    }
}

// Stage 1b: Reduce 256 sketch block winners -> Top-4 candidates -> Exact Q6_K dot on all 4 -> Certified Lower Bound L_t!
// Launch: gridTG = (1, B, 1), tg = (256, 1, 1)
kernel void cert_lm_lb_top4_exact(
    device const float      *part_val [[buffer(0)]], // [B, 256]
    device const uint       *part_idx [[buffer(1)]], // [B, 256]
    device const block_q6_K *W_q6k    [[buffer(2)]], // [M, K/256]
    device const float      *X        [[buffer(3)]], // [B, K]
    device float            *lb_val   [[buffer(4)]], // [B]
    device uint             *lb_idx   [[buffer(5)]], // [B]
    constant uint           &K        [[buffer(6)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    ushort simd_gid                   [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup uint  cands[4];
    threadgroup float exact_v[4];

    uint bi = tg_id.y;
    float my_v = part_val[bi * 256u + tid];
    uint  my_i = part_idx[bi * 256u + tid];

    for (uint c = 0u; c < 4u; ++c) {
        float wv = simd_max(my_v);
        uint  wi = simd_min((my_v == wv) ? my_i : 0xFFFFFFFFu);
        if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
            uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
            float fv = simd_max(sv);
            uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
            if (lane == 0u) cands[c] = (fi == 0xFFFFFFFFu) ? 0u : fi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_i == cands[c]) my_v = -INFINITY;
    }

    uint nb = K >> 8;
    if (simd_gid < 4u) {
        uint row = cands[simd_gid];
        float ev = q6k_exact_dot_sg(W_q6k + row * nb, X + bi * K, nb, lane);
        if (lane == 0u) exact_v[simd_gid] = ev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = exact_v[0];
        uint  bi_idx = cands[0];
        for (uint c = 1u; c < 4u; ++c) {
            if (exact_v[c] > bv || (exact_v[c] == bv && cands[c] < bi_idx)) {
                bv = exact_v[c];
                bi_idx = cands[c];
            }
        }
        lb_val[bi] = bv;
        lb_idx[bi] = bi_idx;
    }
}

// Stage 1c: Collect all certified survivors where y_hat[t, i] + e_i * x_norm[t] >= L_t
// Launch: gridTG = (256, B, 1), tg = (256, 1, 1)
kernel void cert_lm_collect_survivors(
    device const float     *y_hat      [[buffer(0)]],
    device const float     *err_norm   [[buffer(1)]],
    device const float     *x_norm     [[buffer(2)]],
    device const float     *lb_val     [[buffer(3)]],
    device atomic_uint     *surv_count [[buffer(4)]],
    device uint            *surv_ids   [[buffer(5)]],
    constant uint2         &cfg        [[buffer(6)]], // (vocab, surv_cap)
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    uint bi = tg_id.y;
    float xn = x_norm[bi];
    if (isinf(xn) || isnan(xn)) return;
    uint vocab = cfg.x, cap = cfg.y;
    float L = lb_val[bi];
    device const float *yb = y_hat + bi * vocab;
    device uint *dst = surv_ids + bi * cap;

    uint stride = 256u * 256u;
    for (uint i = tg_id.x * 256u + tid; i < vocab; i += stride) {
        bool keep = (yb[i] + err_norm[i] * xn >= L);
        uint ku = keep ? 1u : 0u;
        uint sg_cnt = simd_sum(ku);
        if (sg_cnt > 0u) {
            uint sg_base = 0u;
            if (lane == 0u) {
                sg_base = atomic_fetch_add_explicit(&surv_count[bi], sg_cnt, memory_order_relaxed);
            }
            sg_base = simd_broadcast_first(sg_base);
            if (keep) {
                uint slot = sg_base + simd_prefix_exclusive_sum(ku);
                if (slot < cap) dst[slot] = i;
            }
        }
    }
}

// Stage 1d: Prepare Metal indirect dispatch args (ind[0..2]=survivors, ind[4..6]=full fallback)
// Launch: gridTG = (1, 1, 1), tg = (32, 1, 1)
kernel void cert_lm_prep_indirect(
    device const uint *surv_count [[buffer(0)]],
    device uint       *ind_args   [[buffer(1)]], // [8]
    constant uint4    &cfg        [[buffer(2)]], // (B, vocab, surv_cap, 0)
    uint tid                      [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint B = cfg.x, vocab = cfg.y, cap = cfg.z;
    uint max_surv = 0u, any_ovf = 0u;
    for (uint t = 0u; t < B; ++t) {
        uint c = surv_count[t];
        if (c > cap) any_ovf = 1u;
        else if (c > max_surv) max_surv = c;
    }
    if (max_surv > 0u) {
        ind_args[0] = (max_surv + 7u) / 8u; ind_args[1] = B; ind_args[2] = 1u;
    } else {
        ind_args[0] = 0u; ind_args[1] = 0u; ind_args[2] = 0u;
    }
    ind_args[3] = 0u;
    if (any_ovf) {
        ind_args[4] = (vocab + 7u) / 8u; ind_args[5] = B; ind_args[6] = 1u;
    } else {
        ind_args[4] = 0u; ind_args[5] = 0u; ind_args[6] = 0u;
    }
    ind_args[7] = 0u;
}

// Stage 2a: Exact Q6_K evaluation ONLY on compact survivors (8 survivors/TG, 2/SG)
// Launch: indirect [0..2], tg = (128, 1, 1)
kernel void cert_lm_q6k_survivors(
    device const block_q6_K *W_q6k      [[buffer(0)]],
    device const float      *X          [[buffer(1)]],
    device const uint       *surv_count [[buffer(2)]],
    device const uint       *surv_ids   [[buffer(3)]],
    device float            *surv_val   [[buffer(4)]],
    constant uint2          &cfg        [[buffer(5)]], // (K, surv_cap)
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    ushort simd_gid                     [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint bi = tg_id.y;
    uint K = cfg.x, cap = cfg.y;
    uint cnt = surv_count[bi];
    if (cnt > cap) return;
    uint slot0 = (tg_id.x * 4u + simd_gid) * 2u;
    if (slot0 >= cnt) return;

    device const uint *ids = surv_ids + bi * cap;
    device float *vals = surv_val + bi * cap;
    device const float *xb = X + bi * K;
    uint nb = K >> 8;

    uint row0 = ids[slot0];
    bool has1 = (slot0 + 1u < cnt);
    uint row1 = has1 ? ids[slot0 + 1u] : row0;

    float acc0 = q6k_exact_dot_sg(W_q6k + row0 * nb, xb, nb, lane);
    float acc1 = has1 ? q6k_exact_dot_sg(W_q6k + row1 * nb, xb, nb, lane) : 0.0f;
    if (lane == 0u) {
        vals[slot0] = acc0;
        if (has1) vals[slot0 + 1u] = acc1;
    }
}

// Stage 2a-fallback: Full exact Q6_K ONLY for tokens exceeding surv_cap (grid=(0,0,0) on fast path!)
// Launch: indirect [4..6], tg = (128, 1, 1)
kernel void cert_lm_q6k_fallback(
    device const block_q6_K *W_q6k      [[buffer(0)]],
    device const float      *X          [[buffer(1)]],
    device const uint       *surv_count [[buffer(2)]],
    device float            *Y_full     [[buffer(3)]],
    constant uint4          &cfg        [[buffer(4)]], // (K, vocab, surv_cap, 0)
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    ushort simd_gid                     [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint bi = tg_id.y;
    uint K = cfg.x, M = cfg.y, cap = cfg.z;
    if (surv_count[bi] <= cap) return;
    uint row0 = (tg_id.x * 4u + simd_gid) * 2u;
    if (row0 >= M) return;
    uint nb = K >> 8;
    device const float *xb = X + bi * K;
    float acc0 = q6k_exact_dot_sg(W_q6k + row0 * nb, xb, nb, lane);
    float acc1 = (row0 + 1u < M) ? q6k_exact_dot_sg(W_q6k + (row0 + 1u) * nb, xb, nb, lane) : 0.0f;
    if (lane == 0u) {
        Y_full[bi * M + row0] = acc0;
        if (row0 + 1u < M) Y_full[bi * M + row0 + 1u] = acc1;
    }
}

// Stage 2b: Final exact argmax over survivors (or Y_full if overflow!)
// Launch: gridTG = (1, B, 1), tg = (256, 1, 1)
kernel void cert_lm_final_argmax(
    device const uint  *surv_count [[buffer(0)]],
    device const uint  *surv_ids   [[buffer(1)]],
    device const float *surv_val   [[buffer(2)]],
    device const float *Y_full     [[buffer(3)]],
    device const float *lb_val     [[buffer(4)]],
    device const uint  *lb_idx     [[buffer(5)]],
    device uint        *out_tok    [[buffer(6)]],
    constant uint2     &cfg        [[buffer(7)]], // (vocab, surv_cap)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    uint bi = tg_id.y;
    uint vocab = cfg.x, cap = cfg.y;
    uint cnt = surv_count[bi];

    float best_v = (cnt == 0u && tid == 0u) ? lb_val[bi] : -INFINITY;
    uint  best_i = (cnt == 0u && tid == 0u) ? lb_idx[bi] : 0xFFFFFFFFu;

    if (cnt <= cap) {
        device const uint  *ids  = surv_ids + bi * cap;
        device const float *vals = surv_val + bi * cap;
        for (uint s = tid; s < cnt; s += 256u) {
            float v = vals[s];
            uint  i = ids[s];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v; best_i = i;
            }
        }
    } else {
        device const float *yf = Y_full + bi * vocab;
        for (uint i = tid; i < vocab; i += 256u) {
            float v = yf[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v; best_i = i;
            }
        }
    }

    float wv = simd_max(best_v);
    uint  wi = simd_min((best_v == wv) ? best_i : 0xFFFFFFFFu);
    if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
        uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(sv);
        uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
        if (lane == 0u) out_tok[bi] = fi;
    }
}

#include "dspine2_kernels.metal"
#include "dflash2_kernels.metal"
#include "vision_kernels.metal"
#include "sprint_r_kernels.metal"
#include "sprint_s_topk64k.metal"
#include "sprint_s_verify.metal"
#include "sprint_s_prefill.metal"
#include "sprint_t_dense_decode.metal"
#include "sprint_t_moe_prefill.metal"
#include "sprint_t_gdn_hc.metal"
#include "sprint_t_spec.metal"

