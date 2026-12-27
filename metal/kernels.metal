#include <metal_stdlib>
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

// --- Q4_K GEMV (Exact FP32 8-block-in-flight 128-bit uint4 loads, NR=2, NSG=2 -> 4 rows/TG!) ---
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
            ushort sc2 = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2); \
            ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
            uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
            float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) \
                     + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu))) \
                     + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) \
                     + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu))); \
            float a1 = dot(ym0, float4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym1, float4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym2, float4(as_type<uchar4>((q1.z >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym3, float4(as_type<uchar4>((q1.w >> 4) & 0x0F0F0F0Fu))); \
            uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
            float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) \
                     + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu))) \
                     + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) \
                     + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu))); \
            float a3 = dot(yn0, float4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn1, float4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn2, float4(as_type<uchar4>((q2.z >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn3, float4(as_type<uchar4>((q2.w >> 4) & 0x0F0F0F0Fu))); \
            ACC += float(b.d) * (float(sc0 & 0xFFu) * a0 + float(sc0 >> 8) * a1 + \
                                 float(sc2 & 0xFFu) * a2 + float(sc2 >> 8) * a3) - \
                   float(b.dmin) * (float(sc1 & 0xFFu) * sumy0 + float(sc1 >> 8) * sumy1 + \
                                    float(sc3 & 0xFFu) * sumy2 + float(sc3 >> 8) * sumy3); \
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

// --- Q5_K GEMV (Exact FP32 8-block-in-flight 128-bit uint4 loads, NR=2, NSG=2 -> 4 rows/TG!) ---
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
    uint sh0 = 2u * iq, sh1 = sh0 + 1u, sh2 = sh0 + 4u, sh3 = sh0 + 5u;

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
            device const ushort *a = (device const ushort *)b.scales + iq; \
            ushort sc0 = a[0] & kmask1; \
            ushort sc1 = a[2] & kmask1; \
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
            ACC += float(b.d) * (float(sc0 & 0xFFu) * a0 + float(sc0 >> 8) * a1 + \
                                 float(sc2 & 0xFFu) * a2 + float(sc2 >> 8) * a3) - \
                   float(b.dmin) * (float(sc1 & 0xFFu) * sumy0 + float(sc1 >> 8) * sumy1 + \
                                    float(sc3 & 0xFFu) * sumy2 + float(sc3 >> 8) * sumy3); \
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

// --- Q6_K GEMV (NR=2 rows/SIMDgroup -> lower register pressure, higher occupancy!) ---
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

    uint l  = lane;
    uint is = l >> 4; // 0 or 1

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = 0; ib < nb; ++ib) {
        for (uint half_i = 0; half_i < 2u; ++half_i) {
            device const float *xp = x + (ib << 8) + (half_i << 7) + l;
            float xv0 = xp[0], xv1 = xp[32], xv2 = xp[64], xv3 = xp[96];
            uint ql_off = half_i * 64u + l;
            uint qh_off = half_i * 32u + l;
            uint sc_off = half_i * 8u + is;

            #define Q6K_ROW_STEP(W_PTR, ACC) { \
                device const block_q6_K &b = W_PTR[ib]; \
                uchar ql0 = b.ql[ql_off]; \
                uchar ql1 = b.ql[ql_off + 32u]; \
                uchar qhv = b.qh[qh_off]; \
                float q1 = float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32); \
                float q2 = float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32); \
                float q3 = float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32); \
                float q4 = float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32); \
                float s = float(b.scales[sc_off + 0]) * q1 * xv0 \
                        + float(b.scales[sc_off + 2]) * q2 * xv1 \
                        + float(b.scales[sc_off + 4]) * q3 * xv2 \
                        + float(b.scales[sc_off + 6]) * q4 * xv3; \
                ACC += float(b.d) * s; \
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

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint ibl = ix; ibl < 8u; ibl += 2u) {
        device const float4 *y4 = (device const float4 *)(x + ibl * 256u + sb * 32u + il * 8u);
        float4 y0 = y4[0], y1 = y4[4], y2 = y4[1], y3 = y4[5];
        #define IQ4XS_FAST_DOT(B, ACC) { \
            device const uint *q4 = (device const uint *)((B).qs + 16u * sb + 8u * il); \
            uint qa = q4[0], qb = q4[1]; \
            float4 a1 = y0 * float4(lut[(qa>>0)&15u], lut[(qa>>8)&15u], lut[(qa>>16)&15u], lut[(qa>>24)&15u]) \
                      + y2 * float4(lut[(qb>>0)&15u], lut[(qb>>8)&15u], lut[(qb>>16)&15u], lut[(qb>>24)&15u]); \
            float4 a2 = y1 * float4(lut[(qa>>4)&15u], lut[(qa>>12)&15u], lut[(qa>>20)&15u], lut[(qa>>28)&15u]) \
                      + y3 * float4(lut[(qb>>4)&15u], lut[(qb>>12)&15u], lut[(qb>>20)&15u], lut[(qb>>28)&15u]); \
            a1 += a2; \
            int ls = int((((B).scales_l[sb >> 1] >> (4u * (sb & 1u))) & 15u) | ((((B).scales_h >> (2u * sb)) & 3u) << 4)) - 32; \
            ACC += float((B).d) * float(ls) * ((a1.x + a1.y) + (a1.z + a1.w)); \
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
// Launch: gridTG = (2048 / 4, 1, 1), tg = (64, 1, 1) -> 4 rows/TG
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
    uint row0 = (tg_id * 2u + simd_gid) * 2u; // 0, 2, ..., 2046
    if (row0 >= 2048u) return;

    uint ix    = lane & 7u;        // 0..7 -> 4 experts x 2 blocks simultaneously!
    uint e_off = ix >> 1;          // 0..3
    uint ib    = ix & 1u;          // 0 or 1
    uint iq    = (lane >> 3) & 1u; // 0 or 1
    uint ir    = (lane >> 4) & 1u; // 0 or 1 (16 bytes -> aligned uint4!)
    uint l0    = 16u * ir;
    uint q_offset = 32u * iq + l0;
    uint y_offset = 64u * iq + l0;

    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint e_quad = 0; e_quad < 8u; e_quad += 4u) {
        uint slot = e_quad + e_off;
        uint eid  = top_ids[slot];
        float ew  = top_w[slot];

        device const float4 *y1v = (device const float4 *)(h_in + slot * 512u + ib * 256u + y_offset);
        float4 yl0 = y1v[0],  yl1 = y1v[1],  yl2 = y1v[2],  yl3 = y1v[3];
        float4 ym0 = y1v[8],  ym1 = y1v[9],  ym2 = y1v[10], ym3 = y1v[11];
        float4 yh0 = y1v[32], yh1 = y1v[33], yh2 = y1v[34], yh3 = y1v[35];
        float4 yn0 = y1v[40], yn1 = y1v[41], yn2 = y1v[42], yn3 = y1v[43];

        float4 s0 = (yl0 + yl1) + (yl2 + yl3); float sumy0 = (s0.x + s0.y) + (s0.z + s0.w);
        float4 s1 = (ym0 + ym1) + (ym2 + ym3); float sumy1 = (s1.x + s1.y) + (s1.z + s1.w);
        float4 s2 = (yh0 + yh1) + (yh2 + yh3); float sumy2 = (s2.x + s2.y) + (s2.z + s2.w);
        float4 s3 = (yn0 + yn1) + (yn2 + yn3); float sumy3 = (s3.x + s3.y) + (s3.z + s3.w);

        device const block_q4_K *wbase = W_down + eid * 4096u + row0 * 2u;

        #define MOED_F32_ROW(R_IDX, TOT) { \
            device const block_q4_K &b = wbase[(R_IDX) * 2u + ib]; \
            device const ushort *a = (device const ushort *)b.scales + iq; \
            ushort sc0 = a[0] & kmask1; \
            ushort sc1 = a[2] & kmask1; \
            ushort sc2 = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2); \
            ushort sc3 = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2); \
            uint4 q1 = *(device const uint4 *)(b.qs + q_offset); \
            float a0 = dot(yl0, float4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu))) \
                     + dot(yl1, float4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu))) \
                     + dot(yl2, float4(as_type<uchar4>(q1.z & 0x0F0F0F0Fu))) \
                     + dot(yl3, float4(as_type<uchar4>(q1.w & 0x0F0F0F0Fu))); \
            float a1 = dot(ym0, float4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym1, float4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym2, float4(as_type<uchar4>((q1.z >> 4) & 0x0F0F0F0Fu))) \
                     + dot(ym3, float4(as_type<uchar4>((q1.w >> 4) & 0x0F0F0F0Fu))); \
            uint4 q2 = *(device const uint4 *)(b.qs + q_offset + 64u); \
            float a2 = dot(yh0, float4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu))) \
                     + dot(yh1, float4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu))) \
                     + dot(yh2, float4(as_type<uchar4>(q2.z & 0x0F0F0F0Fu))) \
                     + dot(yh3, float4(as_type<uchar4>(q2.w & 0x0F0F0F0Fu))); \
            float a3 = dot(yn0, float4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn1, float4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn2, float4(as_type<uchar4>((q2.z >> 4) & 0x0F0F0F0Fu))) \
                     + dot(yn3, float4(as_type<uchar4>((q2.w >> 4) & 0x0F0F0F0Fu))); \
            float v = float(b.d) * (float(sc0 & 0xFFu) * a0 + float(sc0 >> 8) * a1 + \
                                    float(sc2 & 0xFFu) * a2 + float(sc2 >> 8) * a3) - \
                      float(b.dmin) * (float(sc1 & 0xFFu) * sumy0 + float(sc1 >> 8) * sumy1 + \
                                       float(sc3 & 0xFFu) * sumy2 + float(sc3 >> 8) * sumy3); \
            TOT += ew * v; \
        }
        MOED_F32_ROW(0u, tot0)
        MOED_F32_ROW(1u, tot1)
        #undef MOED_F32_ROW
    }

    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0) {
        y_out[row0]      = tot0;
        y_out[row0 + 1u] = tot1;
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

// Causal depthwise Conv1D (K=4, 8192 channels) + SiLU, updating [3, 8192] conv state
kernel void gdn_conv1d_silu(
    device const float *qkv_in  [[buffer(0)]], // [8192] (first 8192 of qkvz[12288])
    device float       *cstate  [[buffer(1)]], // [3, 8192] (t-3, t-2, t-1)
    device const float *w_conv  [[buffer(2)]], // [4, 8192] (4 contiguous floats per ch)
    device float       *qkv_out [[buffer(3)]], // [8192]
    uint c                      [[thread_position_in_grid]])
{
    if (c >= 8192) return;
    float s0 = cstate[0u * 8192u + c];
    float s1 = cstate[1u * 8192u + c];
    float s2 = cstate[2u * 8192u + c];
    float cur = qkv_in[c];

    device const float *wc = w_conv + c * 4u;
    float y = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * cur;
    qkv_out[c] = silu_f(y);

    cstate[0u * 8192u + c] = s1;
    cstate[1u * 8192u + c] = s2;
    cstate[2u * 8192u + c] = cur;
}

// L2-norm Q (16 heads x 128) and K (16 heads x 128) in-place inside qkv_out[0..4096]
// Launch: 32 SIMDgroups (8 threadgroups of 128 threads), 1 SIMDgroup per 128-dim head
kernel void gdn_l2norm_qk(
    device float *qkv [[buffer(0)]], // Q=[0..2048], K=[2048..4096]
    uint tg_id        [[threadgroup_position_in_grid]],
    uint simd_gid     [[simdgroup_index_in_threadgroup]],
    uint lane         [[thread_index_in_simdgroup]])
{
    uint h = tg_id * 4 + simd_gid; // 0..31 (0..15=Q, 16..31=K)
    if (h >= 32) return;
    device float *v = qkv + h * 128u;
    float ss = 0.0f;
    float r[4];
    for (uint i = 0; i < 4; ++i) {
        r[i] = v[lane * 4 + i];
        ss += r[i] * r[i];
    }
    float inv = rsqrt(simd_sum(ss) + 1e-6f);
    for (uint i = 0; i < 4; ++i) {
        v[lane * 4 + i] = r[i] * inv;
    }
}

// Register-resident Gated DeltaNet decode step (MLX-inspired, exact Qwen4 tiled V-head!)
// State S stored as [32, 128, 128] where S[hv, dv, dk] -> row `dv` of head `hv` has 128 contiguous dk floats!
// Launch: grid=(32 * 128, 32, 1) -> tg=(128, 1, 1) (4 SIMDgroups/TG); y=hv (0..31), row=dv (0..127)
kernel void gdn_recurrence_decode(
    device const float *qkv        [[buffer(0)]], // Q[0:2048], K[2048:4096], V[4096:8192]
    device const float *beta_alpha [[buffer(1)]], // beta[0:32], alpha[32:64]
    device const float *ssm_a      [[buffer(2)]], // [32] (already -exp(A_log))
    device const float *dt_bias    [[buffer(3)]], // [32]
    device float       *S          [[buffer(4)]], // [32, 128, 128]
    device float       *o_out      [[buffer(5)]], // [32, 128]
    uint3 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint dv = tg_id.x * 4 + simd_gid; // 0..127
    uint hv = tg_id.y;                // 0..31
    if (dv >= 128 || hv >= 32) return;

    // CRITICAL GGUF INVARIANT: V-heads are tiled -> hk = hv % 16 (NOT hv / 2!)
    uint hk = hv & 15u;
    device const float *q = qkv + hk * 128u;
    device const float *k = qkv + 2048u + hk * 128u;
    float v_val = qkv[4096u + hv * 128u + dv];

    float beta  = sigmoid_f(beta_alpha[hv]);
    float g     = ssm_a[hv] * softplus_f(beta_alpha[32u + hv] + dt_bias[hv]);
    float decay = exp(g);

    device float *s_row = S + (hv * 128u + dv) * 128u;
    float4 sv = ((device const float4 *)s_row)[lane] * decay;
    float4 kv = ((device const float4 *)k)[lane];
    float4 qv = ((device const float4 *)q)[lane];

    float m = simd_sum(dot(sv, kv));
    float delta = beta * (v_val - m);
    sv += delta * kv;
    ((device float4 *)s_row)[lane] = sv;

    float o = simd_sum(dot(sv, qv)) * rsqrt(128.0f);
    if (lane == 0) {
        o_out[hv * 128u + dv] = o;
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
        float freq = pow(10000000.0f, -float(2 * p) / 64.0f);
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
        float freq = pow(10000000.0f, -float(2 * lane) / 64.0f);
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
        float freq = pow(10000000.0f, -float(2 * lane) / 64.0f);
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
// Works identically to QSA for seq_len <= 2051 (100% causal prefix), and uses indexer top-k beyond 2051.
// Launch: 16 threadgroups (1 per Q head), 128 threads/TG (4 SIMDgroups) -> online softmax over KV positions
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
    // 256 dims across 128 threads -> each thread holds 2 output accumulators o0, o1
    // Actually: 1 TG of 32 threads (1 SIMDgroup) -> 8 dims/lane is super clean & zero TG barriers!
    // Launch with tg = (32, 1, 1), grid = (16 * 32, 1, 1)!
    uint hk = h >> 3; // 0 or 1
    device const float *qh = Q_rot + h * 256u;
    device const float *gh = G_attn + h * 256u;

    float qv[8];
    float ov[8];
    for (uint i = 0; i < 8; ++i) {
        qv[i] = qh[lane * 8 + i];
        ov[i] = 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    const float scale = 0.0625f; // 1 / sqrt(256)

    for (uint t = 0; t < seq_len; ++t) {
        device const half *kt = K_cache + (t * 2u + hk) * 256u + lane * 8;
        device const half *vt = V_cache + (t * 2u + hk) * 256u + lane * 8;

        float dot_p = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            dot_p += qv[i] * float(kt[i]);
        }
        float score = simd_sum(dot_p) * scale;

        float new_max = max(m_max, score);
        float exp_old = exp(m_max - new_max);
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        for (uint i = 0; i < 8; ++i) {
            ov[i] = ov[i] * exp_old + exp_cur * float(vt[i]);
        }
        m_max = new_max;
    }

    float inv_l = 1.0f / l_sum;
    device float *oh = out + h * 256u;
    for (uint i = 0; i < 8; ++i) {
        uint d = lane * 8 + i;
        oh[d] = (ov[i] * inv_l) * sigmoid_f(gh[d]);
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
    threadgroup uint  sh_i[8];

    uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint  best_i = 0;
    for (uint i = tg_id * 256u + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    float wv = simd_max(best_v);
    uint  wi = simd_min((best_v == wv) ? best_i : 0xFFFFFFFFu);
    if (lane == 0) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float v = (lane < 8) ? sh_v[lane] : -INFINITY;
        uint  idx = (lane < 8) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(v);
        uint  fi = simd_min((v == fv) ? idx : 0xFFFFFFFFu);
        if (lane == 0) {
            part_val[tg_id] = fv;
            part_idx[tg_id] = fi;
        }
    }
}

kernel void argmax_vocab_stage2(
    device const float *part_val [[buffer(0)]], // [256]
    device const uint  *part_idx [[buffer(1)]], // [256]
    device uint        *out_tok  [[buffer(2)]], // [1]
    uint tid                     [[thread_position_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];

    float v = part_val[tid];
    uint  i = part_idx[tid];
    float wv = simd_max(v);
    uint  wi = simd_min((v == wv) ? i : 0xFFFFFFFFu);
    if (lane == 0) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0) {
        float sv = (lane < 8) ? sh_v[lane] : -INFINITY;
        uint  si = (lane < 8) ? sh_i[lane] : 0xFFFFFFFFu;
        float fv = simd_max(sv);
        uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
        if (lane == 0) out_tok[0] = fi;
    }
}
