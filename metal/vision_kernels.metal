// ============================================================================
// Sprint P: Native Metal 3.1 Qwen4-35B-A3B Vision Encoder (Qwen3-VL ViT + Merger)
// Included at the bottom of metal/kernels.metal.
// Exact architecture verified against mmproj-F16.gguf (334 tensors):
//   - patch_size = 16, spatial_merge_size = 2 (each merged token = 32x32 px)
//   - n_embd = 1152, n_ff = 4304 (GELU tanh), n_layer = 27, n_head = 16 (hd = 72)
//   - LayerNorm (eps = 1e-6), 2D Vision RoPE (theta = 10000.0, hd/2 = 36)
//   - 48x48 learned position_embd resized with align_corners=true bilinear interp
//   - qwen3vl_merger: post_ln(1152) -> reshape(4608) -> mm.0 + GELU -> mm.2(2048)
// ============================================================================

inline float vis_gelu_tanh(float x) {
    // Exact ggml_gelu tanh approximation, clamped to avoid Metal fast-math tanh(large) -> NaN!
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    float x3 = x * x * x;
    float t  = clamp(kSqrt2OverPi * fma(0.044715f, x3, x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(t));
}

// ----------------------------------------------------------------------------
// 1. vis_patch_pos_embed — 2x2-merge-ordered Conv3D(t=2) patch embed + bias
//    + align_corners=true bilinear 48x48 -> (grid_h, grid_w) position_embd!
//    W0, W1: [1152, 3, 16, 16] F16 (GGUF dims: (16, 16, 3, 1152))
//    img_rgb: [3, H, W] F32 normalized to [-1, +1]
//    pos_embd: [2304, 1152] F32 (48x48 grid)
//    out: [n_patches, 1152] F16 in 2x2 merge block order!
//    Launch: gridTG = (1152 / 4, n_patches, 1), tg = (128, 1, 1) (4 SGs = 4 oc/TG)
// ----------------------------------------------------------------------------
kernel void vis_patch_pos_embed(
    device const float *img_rgb  [[buffer(0)]], // [3, H, W]
    device const half  *w0       [[buffer(1)]], // [1152, 768] F16
    device const half  *w1       [[buffer(2)]], // [1152, 768] F16
    device const float *bias     [[buffer(3)]], // [1152] F32
    device const float *pos_embd [[buffer(4)]], // [2304, 1152] F32 (48x48)
    device half        *out      [[buffer(5)]], // [n_patches, 1152] F16
    constant uint4     &cfg      [[buffer(6)]], // (grid_w, grid_h, H, W)
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    ushort simd_gid              [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint oc = tg_id.x * 4u + simd_gid;
    uint p  = tg_id.y;
    uint grid_w = cfg.x, grid_h = cfg.y, H = cfg.z, W = cfg.w;
    uint n_patches = grid_w * grid_h;
    if (oc >= 1152u || p >= n_patches) return;

    // Decode 2x2 spatial-merge block order: p = ((ty * pw + tx) * 4 + dy * 2 + dx)
    uint pw   = grid_w >> 1;
    uint blk  = p >> 2;
    uint sub  = p & 3u;
    uint ty   = blk / pw;
    uint tx   = blk % pw;
    uint dy   = sub >> 1;
    uint dx   = sub & 1u;
    uint py   = ty * 2u + dy; // 0..grid_h-1
    uint px   = tx * 2u + dx; // 0..grid_w-1

    device const half *wp0 = w0 + ulong(oc) * 768ul;
    device const half *wp1 = w1 + ulong(oc) * 768ul;
    uint y0 = py * 16u;
    uint x0 = px * 16u;
    ulong plane = ulong(H) * ulong(W);

    float acc = 0.0f;
    for (uint k = lane; k < 768u; k += 32u) {
        uint c  = k >> 8;          // 0..2 (256 pixels per channel)
        uint iy = (k >> 4) & 15u;  // 0..15
        uint ix = k & 15u;         // 0..15
        float pix = img_rgb[ulong(c) * plane + ulong(y0 + iy) * ulong(W) + ulong(x0 + ix)];
        float wt  = float(wp0[k]) + float(wp1[k]);
        acc = fma(pix, wt, acc);
    }
    float val = simd_sum(acc);

    if (lane == 0u) {
        // Align-corners bilinear interpolation of 48x48 learned position_embd
        float fy = (grid_h > 1u) ? (float(py) * 47.0f / float(grid_h - 1u)) : 0.0f;
        float fx = (grid_w > 1u) ? (float(px) * 47.0f / float(grid_w - 1u)) : 0.0f;
        uint iy0 = min(uint(floor(fy)), 47u);
        uint ix0 = min(uint(floor(fx)), 47u);
        uint iy1 = min(iy0 + 1u, 47u);
        uint ix1 = min(ix0 + 1u, 47u);
        float wy = fy - float(iy0);
        float wx = fx - float(ix0);

        float p00 = pos_embd[(iy0 * 48u + ix0) * 1152u + oc];
        float p01 = pos_embd[(iy0 * 48u + ix1) * 1152u + oc];
        float p10 = pos_embd[(iy1 * 48u + ix0) * 1152u + oc];
        float p11 = pos_embd[(iy1 * 48u + ix1) * 1152u + oc];
        float pe  = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01)
                  + wy          * ((1.0f - wx) * p10 + wx * p11);

        out[ulong(p) * 1152ul + oc] = half(val + bias[oc] + pe);
    }
}

// ----------------------------------------------------------------------------
// 2. vis_layernorm — Standard LayerNorm (FP16 IO, FP32 mean/var, eps=1e-6)
//    Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_layernorm(
    device const half  *x   [[buffer(0)]], // [B, D] F16
    device const float *w   [[buffer(1)]], // [D] F32
    device const float *b   [[buffer(2)]], // [D] F32
    device half        *out [[buffer(3)]], // [B, D] F16
    constant uint      &D   [[buffer(4)]],
    uint bi                 [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    threadgroup float sh_s[8];
    threadgroup float sh_sq[8];
    device const half *src = x + ulong(bi) * ulong(D);
    device half       *dst = out + ulong(bi) * ulong(D);

    float s = 0.0f, sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = float(src[i]);
        s  += v;
        sq  = fma(v, v, sq);
    }
    float gs  = simd_sum(s);
    float gsq = simd_sum(sq);
    if (lane == 0u) { sh_s[simd_gid] = gs; sh_sq[simd_gid] = gsq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float ts  = simd_sum((lane < 8u) ? sh_s[lane]  : 0.0f);
        float tsq = simd_sum((lane < 8u) ? sh_sq[lane] : 0.0f);
        if (lane == 0u) {
            float inv_d = 1.0f / float(D);
            float mean  = ts * inv_d;
            float var   = max(tsq * inv_d - mean * mean, 0.0f);
            sh_s[0]  = mean;
            sh_sq[0] = rsqrt(var + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh_s[0];
    float inv  = sh_sq[0];
    for (uint i = tid; i < D; i += 256u) {
        dst[i] = half(fma((float(src[i]) - mean) * inv, w[i], b[i]));
    }
}

// ----------------------------------------------------------------------------
// 3. vis_gemm_f16_bias & vis_gemm_f16_to_f32 — High-throughput BM=64, BN=64, BK=32
//    simdgroup_half8x8 (FP32 accum) GEMM with vectorized half4 loads!
//    Y[B, M] = (flags & 2 ? res : 0) + act(X[B, K] @ W[M, K]^T + bias[M])
//    flags: bit 0 (1) = apply vis_gelu_tanh; bit 1 (2) = add residual (FP16)
//    4 SIMDgroups = 128 threads, 2x2 grid of 32x32 (4x4 = 16 float8x8 accs/SG).
//    Requires K % 4 == 0 (all ViT/merger K are 1152, 4304, 4608).
//    Launch: gridTG = ((M + 63)/64, (B + 63)/64, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
template <typename OutT>
kernel void vis_gemm_f16_sg64_impl(
    device const half  *W    [[buffer(0)]],
    device const half  *X    [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device const half  *res  [[buffer(3)]],
    device OutT        *Y    [[buffer(4)]],
    constant uint4     &cfg  [[buffer(5)]],
    uint2 tg_id              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg.x, M = cfg.y, B = cfg.z, flags = cfg.w;
    uint m0 = tg_id.x * 64u;
    uint b0 = tg_id.y * 64u;

    threadgroup union {
        struct {
            half W[64][32];
            half X[64][32];
        } tile;
        float out[4][8][32];
    } sm; // 8,192 B (8.0 KiB -> 4x concurrent TG occupancy + 4x fewer epilogue barriers!)

    uint sg_m = (simd_gid >> 1) * 32u; // 0 or 32
    uint sg_b = (simd_gid & 1u) * 32u; // 0 or 32

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 64x32 = 512 half4s -> 4 half4 loads per thread (stride 16 rows)
    uint r0 = tid >> 3;        // 0..15
    uint c4 = (tid & 7u) << 2; // 0, 4, 8, 12, 16, 20, 24, 28

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        bool k_in = (k0 + c4 < K);
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            uint r  = r0 + step * 16u;
            uint gm = m0 + r;
            uint gb = b0 + r;
            half4 wv = (gm < M && k_in)
                ? *reinterpret_cast<device const half4 *>(W + ulong(gm) * ulong(K) + k0 + c4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(&sm.tile.W[r][c4]) = wv;

            half4 xv = (gb < B && k_in)
                ? *reinterpret_cast<device const half4 *>(X + ulong(gb) * ulong(K) + k0 + c4)
                : half4(0.0h);
            *reinterpret_cast<threadgroup half4 *>(&sm.tile.X[r][c4]) = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint ib = 0u; ib < 4u; ++ib)
                simdgroup_load(a[ib], &sm.tile.X[sg_b + ib * 8u][ks], 32);
            #pragma unroll
            for (uint im = 0u; im < 4u; ++im)
                simdgroup_load(b[im], &sm.tile.W[sg_m + im * 8u][ks], 32, ulong2(0, 0), true);
            #pragma unroll
            for (uint ib = 0u; ib < 4u; ++ib)
                #pragma unroll
                for (uint im = 0u; im < 4u; ++im)
                    simdgroup_multiply_accumulate(acc[ib][im], a[ib], b[im], acc[ib][im]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    uint r_ep = lane >> 2;        // 0..7
    uint c_ep = (lane & 3u) * 8u; // 0, 8, 16, 24
    bool do_gelu = (flags & 1u) != 0u;
    bool do_res  = (flags & 2u) != 0u;

    #pragma unroll
    for (uint ib = 0u; ib < 4u; ++ib) {
        #pragma unroll
        for (uint im = 0u; im < 4u; ++im) {
            simdgroup_store(acc[ib][im], &sm.out[simd_gid][0][im * 8u], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gb = b0 + sg_b + ib * 8u + r_ep;
        if (gb < B) {
            ulong row_off = ulong(gb) * ulong(M);
            uint gm0 = m0 + sg_m + c_ep;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                uint gm = gm0 + u;
                if (gm < M) {
                    float v = sm.out[simd_gid][r_ep][c_ep + u] + bias[gm];
                    if (do_gelu) v = vis_gelu_tanh(v);
                    if (do_res)  v += float(res[row_off + gm]);
                    Y[row_off + gm] = OutT(v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("vis_gemm_f16_bias")]]
kernel void vis_gemm_f16_sg64_impl<half>(
    device const half*, device const half*, device const float*, device const half*,
    device half*, constant uint4&, uint2, uint, ushort);

template [[host_name("vis_gemm_f16_to_f32")]]
kernel void vis_gemm_f16_sg64_impl<float>(
    device const half*, device const half*, device const float*, device const half*,
    device float*, constant uint4&, uint2, uint, ushort);

// ----------------------------------------------------------------------------
// 4. vis_rope_2d — Exact Qwen3-VL GGML_ROPE_TYPE_VISION 2D RoPE on FP16 Q & K
//    qkv layout: [n_patches, 3456] F16 = [Q(1152), K(1152), V(1152)]
//    head_dim = 72, n_head = 16, n_dims = 36, theta = 10000.0
//    Launch: gridTG = (16, n_patches, 1), tg = (64, 1, 1) (lanes 0..35 active)
// ----------------------------------------------------------------------------
kernel void vis_rope_2d(
    device half    *qkv [[buffer(0)]], // [n_patches, 3456] F16 (in-place Q and K)
    constant uint4 &cfg [[buffer(1)]], // (grid_w, grid_h, 0, 0)
    uint2 tg_id         [[threadgroup_position_in_grid]],
    uint tid            [[thread_index_in_threadgroup]])
{
    uint h = tg_id.x; // 0..15
    uint p = tg_id.y; // 0..n_patches-1
    if (tid >= 36u) return;

    uint grid_w = cfg.x;
    uint pw     = grid_w >> 1;
    uint blk    = p >> 2;
    uint sub    = p & 3u;
    uint py     = (blk / pw) * 2u + (sub >> 1);
    uint px     = (blk % pw) * 2u + (sub & 1u);

    uint  k    = (tid < 18u) ? tid : (tid - 18u);
    float pos  = (tid < 18u) ? float(py) : float(px);
    float freq = pow(10000.0f, -float(2u * k) / 36.0f);
    float th   = pos * freq;
    float cs   = cos(th);
    float sn   = sin(th);

    ulong base_q = ulong(p) * 3456ul + ulong(h) * 72ul;
    ulong base_k = base_q + 1152ul;

    float q0 = float(qkv[base_q + tid]);
    float q1 = float(qkv[base_q + tid + 36u]);
    qkv[base_q + tid]       = half(q0 * cs - q1 * sn);
    qkv[base_q + tid + 36u] = half(q0 * sn + q1 * cs);

    float k0 = float(qkv[base_k + tid]);
    float k1 = float(qkv[base_k + tid + 36u]);
    qkv[base_k + tid]       = half(k0 * cs - k1 * sn);
    qkv[base_k + tid + 36u] = half(k0 * sn + k1 * cs);
}

// ----------------------------------------------------------------------------
// 5. vis_flash_attn — Tensor-Core simdgroup_half8x8 FlashAttention-2 (hd=72)
//    BQ=32 (4 SGs x 8 queries), BKV=32, HD=72 (9 x 8).
//    Cooperative TG K/V tiling (half4 loads) + FP16 MMA Q@K^T & P@V (FP32 accum)
//    + warp-level online softmax (4 lanes/row via simd_shuffle_xor, 0 extra barriers).
//    TG memory: smK(4.75 KiB) + smV(4.75 KiB) + smS(4.5 KiB) = 14.0 KiB (2x occupancy!)
//    Launch: gridTG = (16, (n_patches + 31)/32, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_flash_attn(
    device const half *qkv       [[buffer(0)]], // [n_patches, 3456] F16
    device half       *out       [[buffer(1)]], // [n_patches, 1152] F16
    constant uint     &n_patches [[buffer(2)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    ushort simd_gid              [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    constexpr float kScale = 0.11785113019775793f; // 1 / sqrt(72)
    uint h  = tg_id.x; // 0..15
    uint q0 = tg_id.y * 32u;
    if (h >= 16u || q0 >= n_patches) return;

    threadgroup union {
        struct {
            half  K[32][72];    // 4,608 B (also used for initial Q load)
            float S[4][8][32];  // 4,096 B (S[8x32] float)
        } ks;
        float O[4][8][72];      // 9,216 B (all 9 blocks of O[8x72] rescaled/stored in 1 pass!)
    } u;                        // 9,216 B
    threadgroup half smV[32][72];   // 4,608 B
    threadgroup half smP[4][8][32]; // 2,048 B
    threadgroup uint smAny[4];      //    16 B -> Total TG = 15,888 B < 16 KiB (2x occupancy!)

    // 1. Cooperatively load 32x72 Q * kScale into u.ks.K (576 half4s / 128 threads -> 4..5 loads/thread)
    for (uint idx = tid; idx < 576u; idx += 128u) {
        uint r  = (idx * 3641u) >> 16; // exact idx / 18 for 0 <= idx < 576
        uint c4 = (idx - r * 18u) * 4u;
        uint qp = q0 + r;
        half4 qv = (qp < n_patches)
            ? half4(float4(*reinterpret_cast<device const half4 *>(qkv + ulong(qp) * 3456ul + ulong(h) * 72ul + c4)) * kScale)
            : half4(0.0h);
        *reinterpret_cast<threadgroup half4 *>(&u.ks.K[r][c4]) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load this SG's 8x72 Q permanently into 9 simdgroup_half8x8 registers!
    simdgroup_half8x8  q_reg[9];
    simdgroup_float8x8 o_acc[9];
    #pragma unroll
    for (uint d = 0u; d < 9u; ++d) {
        simdgroup_load(q_reg[d], &u.ks.K[simd_gid * 8u][d * 8u], 72);
        o_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Online softmax state: 4 lanes per query row (r_local = 0..7, g_col = 0..3 -> 8 cols/lane)
    uint  r_loc = lane >> 2;        // 0..7
    uint  g_col = (lane & 3u) * 8u; // 0, 8, 16, 24
    uint  g_idx = lane & 3u;        // 0..3
    float m_i   = -1e30f;
    float l_i   = 0.0f;

    // 2. Stream K/V tiles of BKV=32 patches
    for (uint j0 = 0u; j0 < n_patches; j0 += 32u) {
        for (uint idx = tid; idx < 576u; idx += 128u) {
            uint r  = (idx * 3641u) >> 16; // exact idx / 18 for 0 <= idx < 576
            uint c4 = (idx - r * 18u) * 4u;
            uint kp = j0 + r;
            if (kp < n_patches) {
                ulong k_off = ulong(kp) * 3456ul + 1152ul + ulong(h) * 72ul + c4;
                *reinterpret_cast<threadgroup half4 *>(&u.ks.K[r][c4]) = *reinterpret_cast<device const half4 *>(qkv + k_off);
                *reinterpret_cast<threadgroup half4 *>(&smV[r][c4])    = *reinterpret_cast<device const half4 *>(qkv + k_off + 1152ul);
            } else {
                *reinterpret_cast<threadgroup half4 *>(&u.ks.K[r][c4]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4 *>(&smV[r][c4])    = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. S[8x32] = Q[8x72] @ K[32x72]^T using FP16 tensor cores (FP32 accum)
        simdgroup_float8x8 s_acc[4];
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) s_acc[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint d = 0u; d < 9u; ++d) {
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, &u.ks.K[b * 8u][d * 8u], 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[b], q_reg[d], kb, s_acc[b]);
            }
        }
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            simdgroup_store(s_acc[b], &u.ks.S[simd_gid][0][b * 8u], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Warp-level online softmax across 32 KV columns (4 lanes/row)
        float sv[8];
        float tmax = -1e30f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            uint j = j0 + g_col + c;
            float v = (j < n_patches) ? u.ks.S[simd_gid][r_loc][g_col + c] : -1e30f;
            sv[c] = v;
            tmax = max(tmax, v);
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 2));

        float new_m = (j0 == 0u) ? tmax : max(m_i, tmax);
        float scale_old = (j0 == 0u) ? 1.0f : exp(m_i - new_m);

        float tsum = 0.0f;
        half  pv[8];
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            uint j = j0 + g_col + c;
            float p = (j < n_patches) ? exp(sv[c] - new_m) : 0.0f;
            tsum += p;
            pv[c] = half(p);
        }
        tsum += simd_shuffle_xor(tsum, 1);
        tsum += simd_shuffle_xor(tsum, 2);

        l_i = (j0 == 0u) ? tsum : fma(l_i, scale_old, tsum);
        m_i = new_m;

        // Write P[8x32] as half into non-aliased smP[simd_gid]
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            smP[simd_gid][r_loc][g_col + c] = pv[c];
        }

        // TG-uniform rescale check — rescales ALL 9 blocks of o_acc in ONE single pass (2 barriers vs 9!)
        uint sg_need = (j0 > 0u && simd_any(scale_old < 0.999999f)) ? 1u : 0u;
        if (lane == 0u) smAny[simd_gid] = sg_need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((smAny[0] | smAny[1] | smAny[2] | smAny[3]) != 0u) {
            #pragma unroll
            for (uint d = 0u; d < 9u; ++d) {
                simdgroup_store(o_acc[d], &u.O[simd_gid][0][d * 8u], 72);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 4 lanes per row scale all 72 elements (18 elements/lane)
            #pragma unroll
            for (uint c = g_idx * 18u; c < g_idx * 18u + 18u; ++c) {
                u.O[simd_gid][r_loc][c] *= scale_old;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint d = 0u; d < 9u; ++d) {
                simdgroup_load(o_acc[d], &u.O[simd_gid][0][d * 8u], 72);
            }
        }

        // 2c. O[8x72] += P[8x32] @ V[32x72] using FP16 tensor cores!
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            simdgroup_half8x8 pb;
            simdgroup_load(pb, &smP[simd_gid][0][b * 8u], 32);
            #pragma unroll
            for (uint d = 0u; d < 9u; ++d) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &smV[b * 8u][d * 8u], 72);
                simdgroup_multiply_accumulate(o_acc[d], pb, vb, o_acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Normalize by 1/l_i and store ALL 72 dims in ONE single pass (1 barrier vs 6!)
    #pragma unroll
    for (uint d = 0u; d < 9u; ++d) {
        simdgroup_store(o_acc[d], &u.O[simd_gid][0][d * 8u], 72);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_row = q0 + simd_gid * 8u + r_loc;
    if (q_row < n_patches) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device half *dst = out + ulong(q_row) * 1152ul + ulong(h) * 72ul;
        uint c0 = g_idx * 18u;
        #pragma unroll
        for (uint c = 0u; c < 18u; ++c) {
            dst[c0 + c] = half(u.O[simd_gid][r_loc][c0 + c] * inv_l);
        }
    }
}

// ============================================================================
// 6-9. LLM Multimodal Override + 3D Interleaved M-RoPE (IMROPE [11, 11, 10])
//      Zero-overhead on text-only requests (only dispatched during/after images!)
// ============================================================================

// Overwrite 4-stream HC residual R[bi, 0..3, 0..2047] for image token rows (is_img[bi] != 0)
// Launch: gridTG = (8, B, 1), tg = (256, 1, 1)
kernel void embed_override_hc4_batch(
    device float       *R        [[buffer(0)]], // [B, 4, 2048]
    device const float *img_embd [[buffer(1)]], // [B, 2048]
    device const uchar *is_img   [[buffer(2)]], // [B]
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]])
{
    uint bi = tg_id.y;
    if (is_img[bi] == 0u) return;
    uint d = tg_id.x * 256u + tid;
    float v = img_embd[ulong(bi) * 2048ul + d];
    ulong base = ulong(bi) * 8192ul + d;
    R[base + 0u]    = v;
    R[base + 2048u] = v;
    R[base + 4096u] = v;
    R[base + 6144u] = v;
}

// Exact Qwen4 / Qwen3-VL Interleaved M-RoPE ([11, 11, 10] across 32 rotary pairs)
inline float imrope_pos_for_lane(int4 mp, uint lane) {
    uint m = lane % 3u;
    int rp = (m == 1u) ? mp.y : ((m == 2u && lane < 30u) ? mp.z : mp.x);
    return float(rp);
}

// FP16 KV variant of qsa_qknorm_rope_kvstore_batch with 3D IMROPE or shifted 1D RoPE
// cfg = (use_buf, rope_pos0, kv_pos0, 0)
// Launch: gridTG = (5, B, 1), tg = (128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_mrope_batch(
    device const float *Q_full    [[buffer(0)]],  // [B, 8192]
    device const float *K_raw     [[buffer(1)]],  // [B, 512]
    device const float *V_raw     [[buffer(2)]],  // [B, 512]
    device const float *w_qnorm   [[buffer(3)]],  // [256]
    device const float *w_knorm   [[buffer(4)]],  // [256]
    device float       *Q_out     [[buffer(5)]],  // [B, 4096]
    device float       *G_out     [[buffer(6)]],  // [B, 4096]
    device half        *K_cache   [[buffer(7)]],  // [max_ctx, 2, 256]
    device half        *V_cache   [[buffer(8)]],  // [max_ctx, 2, 256]
    device const int4  *mrope_pos [[buffer(9)]],  // [B] (pos_t, pos_h, pos_w, kv_pos)
    constant int4      &cfg       [[buffer(10)]], // (use_buf, rope_pos0, kv_pos0, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u) return;

    int4 mp = (cfg.x != 0)
        ? mrope_pos[bi]
        : int4(cfg.y + int(bi), cfg.y + int(bi), cfg.y + int(bi), cfg.z + int(bi));
    uint kv_pos = uint(mp.w);
    float freq  = pow(10000000.0f, -float(2u * lane) / 64.0f);
    float theta = imrope_pos_for_lane(mp, lane) * freq;
    float c = cos(theta), s = sin(theta);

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
        kc[lane]       = half(x0 * c - x1 * s);
        kc[lane + 32u] = half(x0 * s + x1 * c);
        for (uint i = 64u + lane; i < 256u; i += 32u) kc[i] = half(kh[i] * inv * w_knorm[i]);
    }
}

// Q8_0 KV variant of qsa_qknorm_rope_kvstore_batch with 3D IMROPE or shifted 1D RoPE
// Launch: gridTG = (5, B, 1), tg = (128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_mrope_batch_q8(
    device const float *Q_full    [[buffer(0)]],
    device const float *K_raw     [[buffer(1)]],
    device const float *V_raw     [[buffer(2)]],
    device const float *w_qnorm   [[buffer(3)]],
    device const float *w_knorm   [[buffer(4)]],
    device float       *Q_out     [[buffer(5)]],
    device float       *G_out     [[buffer(6)]],
    device char        *K_q       [[buffer(7)]],
    device char        *V_q       [[buffer(8)]],
    device half        *K_sc      [[buffer(9)]],
    device half        *V_sc      [[buffer(10)]],
    device const int4  *mrope_pos [[buffer(11)]],
    constant int4      &cfg       [[buffer(12)]], // (use_buf, rope_pos0, kv_pos0, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint simd_gid                 [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u) return;

    int4 mp = (cfg.x != 0)
        ? mrope_pos[bi]
        : int4(cfg.y + int(bi), cfg.y + int(bi), cfg.y + int(bi), cfg.z + int(bi));
    uint kv_pos = uint(mp.w);
    float freq  = pow(10000000.0f, -float(2u * lane) / 64.0f);
    float theta = imrope_pos_for_lane(mp, lane) * freq;
    float c = cos(theta), s = sin(theta);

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
        qsa_quant_store_q8_blk32(x0 * c - x1 * s, kq, ksc, 0u, lane);
        qsa_quant_store_q8_blk32(x0 * s + x1 * c, kq, ksc, 1u, lane);
        for (uint blk = 2u; blk < 8u; ++blk) {
            uint i = blk * 32u + lane;
            qsa_quant_store_q8_blk32(kh[i] * inv * w_knorm[i], kq, ksc, blk, lane);
        }
    }
}

// QSA Indexer Q IMRoPE + K scatter variant for multimodal / shifted-RoPE chunks
// Launch: gridTG = (wraps ? 2 : 1, B, 1), tg = (128, 1, 1)
kernel void qsa_indexer_qk_pool_mrope_batch(
    device const float *Q_idx_raw  [[buffer(0)]],
    device const float *K_idx_raw  [[buffer(1)]],
    device const float *w_qnorm    [[buffer(2)]],
    device const float *w_knorm    [[buffer(3)]],
    device float       *Q_idx_rot  [[buffer(4)]],
    device float       *K_raw_buf  [[buffer(5)]],
    device half        *K_pool_buf [[buffer(6)]],
    device const int4  *mrope_pos  [[buffer(7)]],
    constant int4      &cfg        [[buffer(8)]], // (use_buf, rope_pos0, kv_pos0, 0)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 5u) return;

    int4 mp = (cfg.x != 0)
        ? mrope_pos[bi]
        : int4(cfg.y + int(bi), cfg.y + int(bi), cfg.y + int(bi), cfg.z + int(bi));
    uint kv_pos = uint(mp.w);

    if (idx < 4u) {
        device const float *qh = Q_idx_raw + bi * 512u + idx * 128u;
        device float       *qo = Q_idx_rot + bi * 512u + idx * 128u;
        float ss = 0.0f;
        for (uint i = lane; i < 128u; i += 32u) { float v = qh[i]; ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / 128.0f + 1e-6f);
        float x0 = qh[lane] * inv * w_qnorm[lane];
        float x1 = qh[lane + 32u] * inv * w_qnorm[lane + 32u];
        float freq  = pow(10000000.0f, -float(2u * lane) / 64.0f);
        float theta = imrope_pos_for_lane(mp, lane) * freq;
        float c = cos(theta), s = sin(theta);
        qo[lane]       = x0 * c - x1 * s;
        qo[lane + 32u] = x0 * s + x1 * c;
        qo[lane + 64u] = qh[lane + 64u] * inv * w_qnorm[lane + 64u];
        qo[lane + 96u] = qh[lane + 96u] * inv * w_qnorm[lane + 96u];
    } else {
        device const float *kr = K_idx_raw + bi * 128u;
        device float       *kd = K_raw_buf + (kv_pos & 511u) * 128u;
        for (uint i = lane; i < 128u; i += 32u) kd[i] = kr[i];
    }
}

// QSA Indexer 4-token block pooling with 3D IMRoPE / shifted RoPE
// cfg = (use_buf, rope_pos_delta, b0, 0)
// Launch: gridTG = (n_pool, 1, 1), tg = (32, 1, 1)
kernel void qsa_indexer_pool_blocks_mrope(
    device const float *K_raw_buf  [[buffer(0)]],
    device const float *w_knorm    [[buffer(1)]],
    device half        *K_pool_buf [[buffer(2)]],
    device const int4  *blk_mrope  [[buffer(3)]], // [n_pool] (pos_t, pos_h, pos_w, kv_pos) when use_buf != 0
    constant int4      &cfg        [[buffer(4)]], // (use_buf, rope_pos_delta, b0, 0)
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint b  = uint(cfg.z) + tg_id;
    uint p  = b * 4u;
    uint pr = p & 511u;
    float m0 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane]       + K_raw_buf[(pr+1u)*128u + lane]       + K_raw_buf[(pr+2u)*128u + lane]       + K_raw_buf[(pr+3u)*128u + lane]);
    float m1 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 32u] + K_raw_buf[(pr+1u)*128u + lane + 32u] + K_raw_buf[(pr+2u)*128u + lane + 32u] + K_raw_buf[(pr+3u)*128u + lane + 32u]);
    float m2 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 64u] + K_raw_buf[(pr+1u)*128u + lane + 64u] + K_raw_buf[(pr+2u)*128u + lane + 64u] + K_raw_buf[(pr+3u)*128u + lane + 64u]);
    float m3 = 0.25f * (K_raw_buf[(pr+0u)*128u + lane + 96u] + K_raw_buf[(pr+1u)*128u + lane + 96u] + K_raw_buf[(pr+2u)*128u + lane + 96u] + K_raw_buf[(pr+3u)*128u + lane + 96u]);

    float inv = rsqrt(simd_sum(m0*m0 + m1*m1 + m2*m2 + m3*m3) / 128.0f + 1e-6f);
    float x0 = m0 * inv * w_knorm[lane];
    float x1 = m1 * inv * w_knorm[lane + 32u];

    int4 mp = (cfg.x != 0)
        ? blk_mrope[tg_id]
        : int4(int(p) + cfg.y, int(p) + cfg.y, int(p) + cfg.y, int(p));
    float freq  = pow(10000000.0f, -float(2u * lane) / 64.0f);
    float theta = imrope_pos_for_lane(mp, lane) * freq;
    float c = cos(theta), s = sin(theta);

    device half *kp = K_pool_buf + b * 128u;
    kp[lane]       = half(x0 * c - x1 * s);
    kp[lane + 32u] = half(x0 * s + x1 * c);
    kp[lane + 64u] = half(m2 * inv * w_knorm[lane + 64u]);
    kp[lane + 96u] = half(m3 * inv * w_knorm[lane + 96u]);
}

// Overwrite the embedding half of blk.40 eh_cat[bi*4 + 0..3, 0..2047] with RMSNorm(img_embd[bi]) * w_enorm
// Launch: gridTG = (1, B, 1), tg = (256, 1, 1)
kernel void mtp_override_eh_cat_batch(
    device float       *eh_cat   [[buffer(0)]], // [B * 4, 4096]
    device const float *img_embd [[buffer(1)]], // [B, 2048]
    device const uchar *is_img   [[buffer(2)]], // [B]
    device const float *w_enorm  [[buffer(3)]], // [2048]
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_gid                [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint bi = tg_id.y;
    if (is_img[bi] == 0u) return;

    threadgroup float s_ss[8];
    device const float *src = img_embd + ulong(bi) * 2048ul;
    float ss = 0.0f;
    for (uint i = tid; i < 2048u; i += 256u) {
        float v = src[i];
        ss += v * v;
    }
    float wsum = simd_sum(ss);
    if (lane == 0u) s_ss[simd_gid] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? s_ss[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) s_ss[0] = rsqrt(tot / 2048.0f + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_ss[0];

    for (uint i = tid; i < 2048u; i += 256u) {
        float en = src[i] * inv * w_enorm[i];
        for (uint s = 0u; s < 4u; ++s) {
            eh_cat[(ulong(bi) * 4ul + s) * 4096ul + i] = en;
        }
    }
}
