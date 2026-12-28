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
//    out: [n_patches, 1152] F32 in 2x2 merge block order!
//    Launch: gridTG = (1152 / 4, n_patches, 1), tg = (128, 1, 1) (4 SGs = 4 oc/TG)
// ----------------------------------------------------------------------------
kernel void vis_patch_pos_embed(
    device const float *img_rgb  [[buffer(0)]], // [3, H, W]
    device const half  *w0       [[buffer(1)]], // [1152, 768] F16
    device const half  *w1       [[buffer(2)]], // [1152, 768] F16
    device const float *bias     [[buffer(3)]], // [1152] F32
    device const float *pos_embd [[buffer(4)]], // [2304, 1152] F32 (48x48)
    device float       *out      [[buffer(5)]], // [n_patches, 1152] F32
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

        out[ulong(p) * 1152ul + oc] = val + bias[oc] + pe;
    }
}

// ----------------------------------------------------------------------------
// 2. vis_layernorm — Standard LayerNorm (mean + var, eps=1e-6)
//    Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_layernorm(
    device const float *x   [[buffer(0)]], // [B, D]
    device const float *w   [[buffer(1)]], // [D]
    device const float *b   [[buffer(2)]], // [D]
    device float       *out [[buffer(3)]], // [B, D]
    constant uint      &D   [[buffer(4)]],
    uint bi                 [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    threadgroup float sh_s[8];
    threadgroup float sh_sq[8];
    device const float *src = x + ulong(bi) * ulong(D);
    device float       *dst = out + ulong(bi) * ulong(D);

    float s = 0.0f, sq = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float v = src[i];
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
        dst[i] = fma((src[i] - mean) * inv, w[i], b[i]);
    }
}

// ----------------------------------------------------------------------------
// 3. vis_gemm_f16_bias — simdgroup_half8x8 (FP32 accum) GEMM:
//    Y[B, M] = (flags & 2 ? res : 0) + act(X[B, K] @ W[M, K]^T + bias[M])
//    flags: bit 0 (1) = apply vis_gelu_tanh; bit 1 (2) = add residual
//    Tile: BM=32 (M), BN=32 (B), BK=32 (K), 4 SIMDgroups = 128 threads (2x2 of 16x16)
//    Launch: gridTG = ((M + 31)/32, (B + 31)/32, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_gemm_f16_bias(
    device const half  *W    [[buffer(0)]], // [M, K] F16
    device const float *X    [[buffer(1)]], // [B, K] F32
    device const float *bias [[buffer(2)]], // [M] F32
    device const float *res  [[buffer(3)]], // [B, M] F32 (used if flags & 2)
    device float       *Y    [[buffer(4)]], // [B, M] F32
    constant uint4     &cfg  [[buffer(5)]], // (K, M, B, flags)
    uint2 tg_id              [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    ushort simd_gid          [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg.x, M = cfg.y, B = cfg.z, flags = cfg.w;
    uint m0 = tg_id.x * 32u;
    uint b0 = tg_id.y * 32u;

    threadgroup half smW[32][36]; // [m_local, k_local] padded stride=36
    threadgroup half smX[32][36]; // [b_local, k_local] padded stride=36
    threadgroup float smOut[4][8][8]; // per-SG staging for bias/gelu/res epilogue

    uint sg_m = (simd_gid >> 1) * 16u; // 0 or 16
    uint sg_b = (simd_gid & 1u) * 16u; // 0 or 16

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0; i < 2; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 32x32 tile = 8 elements/thread (4 rows x 2 halfs or 8 contiguous)
    uint r_base = tid >> 2;        // 0..31
    uint c_base = (tid & 3u) << 3; // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint gm = m0 + r_base;
        uint gb = b0 + r_base;
        if (gm < M) {
            device const half *wp = W + ulong(gm) * ulong(K) + k0 + c_base;
            #pragma unroll
            for (uint u = 0; u < 8; ++u) {
                smW[r_base][c_base + u] = (k0 + c_base + u < K) ? wp[u] : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint u = 0; u < 8; ++u) smW[r_base][c_base + u] = half(0.0h);
        }
        if (gb < B) {
            device const float *xp = X + ulong(gb) * ulong(K) + k0 + c_base;
            #pragma unroll
            for (uint u = 0; u < 8; ++u) {
                smX[r_base][c_base + u] = (k0 + c_base + u < K) ? half(xp[u]) : half(0.0h);
            }
        } else {
            #pragma unroll
            for (uint u = 0; u < 8; ++u) smX[r_base][c_base + u] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b_0, b_1;
            // Compute C[b, m] = X[b, k] @ W[m, k]^T => A = smX (row-major [b, k]), B = smW^T (col-major [k, m])
            simdgroup_load(a0, &smX[sg_b + 0u][ks], 36);
            simdgroup_load(a1, &smX[sg_b + 8u][ks], 36);
            simdgroup_load(b_0, &smW[sg_m + 0u][ks], 36, ulong2(0, 0), true);
            simdgroup_load(b_1, &smW[sg_m + 8u][ks], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b_0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b_1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b_0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b_1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint lane = tid & 31u;
    bool do_gelu = (flags & 1u) != 0u;
    bool do_res  = (flags & 2u) != 0u;

    #pragma unroll
    for (uint ib = 0u; ib < 2u; ++ib) {
        #pragma unroll
        for (uint im = 0u; im < 2u; ++im) {
            simdgroup_store(acc[ib][im], &smOut[simd_gid][0][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // 32 lanes write 64 elements (2 per lane)
            for (uint e = lane; e < 64u; e += 32u) {
                uint lb = e >> 3;
                uint lm = e & 7u;
                uint gb = b0 + sg_b + ib * 8u + lb;
                uint gm = m0 + sg_m + im * 8u + lm;
                if (gb < B && gm < M) {
                    float v = smOut[simd_gid][lb][lm] + bias[gm];
                    if (do_gelu) v = vis_gelu_tanh(v);
                    if (do_res)  v += res[ulong(gb) * ulong(M) + gm];
                    Y[ulong(gb) * ulong(M) + gm] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. vis_rope_2d — Exact Qwen3-VL GGML_ROPE_TYPE_VISION 2D RoPE on Q & K
//    qkv layout: [n_patches, 3456] = [Q(1152), K(1152), V(1152)]
//    head_dim = 72, n_head = 16, n_dims = 36, theta = 10000.0
//    ic = 0..17: freq = 10000^(-2*ic/36), angle = y * freq -> rotates (ic, ic+36)
//    ic = 18..35: freq = 10000^(-2*(ic-18)/36), angle = x * freq -> rotates (ic, ic+36)
//    Launch: gridTG = (16, n_patches, 1), tg = (64, 1, 1) (lanes 0..35 active)
// ----------------------------------------------------------------------------
kernel void vis_rope_2d(
    device float   *qkv [[buffer(0)]], // [n_patches, 3456] (in-place Q and K)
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

    float q0 = qkv[base_q + tid];
    float q1 = qkv[base_q + tid + 36u];
    qkv[base_q + tid]       = q0 * cs - q1 * sn;
    qkv[base_q + tid + 36u] = q0 * sn + q1 * cs;

    float k0 = qkv[base_k + tid];
    float k1 = qkv[base_k + tid + 36u];
    qkv[base_k + tid]       = k0 * cs - k1 * sn;
    qkv[base_k + tid + 36u] = k0 * sn + k1 * cs;
}

// ----------------------------------------------------------------------------
// 5. vis_flash_attn — Full bidirectional 16-head FlashAttention (hd=72)
//    qkv: [n_patches, 3456] = [Q(1152), K(1152), V(1152)]
//    out: [n_patches, 1152]
//    4 SIMDgroups per TG handle 4 query patches for 1 head; each lane holds 3 dims (3*32=96 >= 72).
//    Launch: gridTG = (16, (n_patches + 3)/4, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_flash_attn(
    device const float *qkv       [[buffer(0)]], // [n_patches, 3456]
    device float       *out       [[buffer(1)]], // [n_patches, 1152]
    constant uint      &n_patches [[buffer(2)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    constexpr float kScale = 0.11785113019775793f; // 1 / sqrt(72)
    uint h = tg_id.x; // 0..15
    uint q_idx = tg_id.y * 4u + simd_gid;
    if (h >= 16u || q_idx >= n_patches) return;

    uint d0 = lane;
    uint d1 = lane + 32u;
    uint d2 = lane + 64u;
    bool has2 = (d2 < 72u);

    device const float *qp = qkv + ulong(q_idx) * 3456ul + ulong(h) * 72ul;
    float q0 = qp[d0] * kScale;
    float q1 = qp[d1] * kScale;
    float q2 = has2 ? (qp[d2] * kScale) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    for (uint j = 0u; j < n_patches; ++j) {
        device const float *kp = qkv + ulong(j) * 3456ul + 1152ul + ulong(h) * 72ul;
        device const float *vp = kp + 1152ul;
        float partial = fma(q0, kp[d0], q1 * kp[d1]) + (has2 ? (q2 * kp[d2]) : 0.0f);
        float score   = simd_sum(partial);

        if (j == 0u) {
            m_max = score;
            l_sum = 1.0f;
            o0    = vp[d0];
            o1    = vp[d1];
            if (has2) o2 = vp[d2];
        } else {
            float new_m = max(m_max, score);
            float e_old = exp(m_max - new_m);
            float e_cur = exp(score - new_m);
            l_sum = fma(l_sum, e_old, e_cur);
            o0    = fma(o0, e_old, e_cur * vp[d0]);
            o1    = fma(o1, e_old, e_cur * vp[d1]);
            if (has2) o2 = fma(o2, e_old, e_cur * vp[d2]);
            m_max = new_m;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device float *dst = out + ulong(q_idx) * 1152ul + ulong(h) * 72ul;
    dst[d0] = o0 * inv_l;
    dst[d1] = o1 * inv_l;
    if (has2) dst[d2] = o2 * inv_l;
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
