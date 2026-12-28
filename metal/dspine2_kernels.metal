// ============================================================================
// 19. Wave 2 (Sprint O): Native Metal 3.1 DSpine2-b8 Drafter Kernels
//     Included at the bottom of metal/kernels.metal — reuses block_q4_K,
//     block_q5_K, block_q6_K, block_q8_0, silu_f, sigmoid_f, softplus_f,
//     get_scale_min_k4_dev, float_to_ordered_u32, q6k_exact_dot_sg, and
//     SG32_STRIDE / SG8_LOAD_X / SG8_MMA_STEP / SG8_STORE_OUT.
// ============================================================================

// ----------------------------------------------------------------------------
// 1. gemm_q4_k_sg8 — Exact FP32 simdgroup_float8x8 Q4_K GEMM for B = 1..8
//    BM=32, BN=8, BK=32 (mirrors gemm_q5_k_sg8 / gemm_q8_0_sg8)
//    Launch: gridTG = ((M + 31) / 32, (B + 7) / 8, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_q4_k_sg8(
    device const block_q4_K *W    [[buffer(0)]],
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
        device const block_q4_K &b = W[min(r0 + r, M - 1u) * nb + ib];
        float bd  = valid_r ? float(b.d)    : 0.0f;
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
            SG8_LOAD_X(smX, X, K, B, t0, (ib << 8) + (sub << 5), tid)
            SG8_MMA_STEP(smX, smW, sg_r, C)
        }
    }
    SG8_STORE_OUT(smX, Y, M, B, r0, t0, sg_r, tid, C)
}

// ----------------------------------------------------------------------------
// 2. dspine_extract_core8k — One-time startup extraction of Core-8192 tables:
//    token_embd.weight (Q5_K) -> emb_core[core_k, 2048] (half)
//    output.weight     (Q6_K) -> lm_core[core_k, 64]    (block_q8_0)
//    Launch: gridTG = (core_k, 1, 1), tg = (64, 1, 1) (1 thread per 32-elem block)
// ----------------------------------------------------------------------------
kernel void dspine_extract_core8k(
    device const block_q5_K *embd     [[buffer(0)]],
    device const block_q6_K *lm_head  [[buffer(1)]],
    device const int        *core_ids [[buffer(2)]],
    device half             *emb_core [[buffer(3)]],
    device block_q8_0       *lm_core  [[buffer(4)]],
    constant uint           &core_k   [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    if (tg_id >= core_k || tid >= 64u) return;
    uint tok = uint(core_ids[tg_id]);
    uint blk_idx = tid >> 3;      // 0..7 (each 256-elem block)
    uint sub     = tid & 7u;      // 0..7 (each 32-elem sub-block)

    // (A) Dequantize Q5_K sub-block -> emb_core[tg_id, tid*32 .. tid*32+31] (FP16)
    {
        device const block_q5_K &b5 = embd[ulong(tok) * 8ul + blk_idx];
        uchar sc, mn;
        get_scale_min_k4_dev(sub, b5.scales, sc, mn);
        float ds = float(b5.d) * float(sc);
        float dm = float(b5.dmin) * float(mn);
        uint pair = sub >> 1;
        uint hi   = sub & 1u;
        device half *dst_e = emb_core + ulong(tg_id) * 2048ul + tid * 32u;
        for (uint l = 0u; l < 32u; ++l) {
            uchar ql_byte = b5.qs[pair * 32u + l];
            uint q_low  = hi ? (ql_byte >> 4) : (ql_byte & 0xFu);
            uint qh_bit = (b5.qh[l] >> sub) & 1u;
            dst_e[l] = half(ds * float(q_low + (qh_bit << 4)) - dm);
        }
    }

    // (B) Dequantize Q6_K sub-block -> re-quantize to block_q8_0 lm_core[tg_id, tid]
    {
        device const block_q6_K &b6 = lm_head[ulong(tok) * 8ul + blk_idx];
        float bd = float(b6.d);
        uint half_i = sub >> 2;        // 0 or 1
        uint q_idx  = sub & 3u;        // 0..3
        uint ql_off = half_i * 64u + (q_idx & 1u) * 32u;
        uint qh_off = half_i * 32u;
        uint ql_sh  = (q_idx >= 2u) ? 4u : 0u;
        uint qh_sh  = q_idx * 2u;
        float sc0   = bd * float(b6.scales[half_i * 8u + q_idx * 2u + 0u]);
        float sc1   = bd * float(b6.scales[half_i * 8u + q_idx * 2u + 1u]);

        float vals[32];
        float amax = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            uint ql_v = (b6.ql[ql_off + l] >> ql_sh) & 0xFu;
            uint qh_v = (b6.qh[qh_off + l] >> qh_sh) & 3u;
            int  q6   = int(ql_v | (qh_v << 4)) - 32;
            float v   = ((l < 16u) ? sc0 : sc1) * float(q6);
            vals[l]   = v;
            amax      = max(amax, fabs(v));
        }
        half  d_h   = half(amax / 127.0f);
        float d_f   = float(d_h);
        float inv_d = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

        device block_q8_0 &dst_q = lm_core[ulong(tg_id) * 64ul + tid];
        dst_q.d = d_h;
        for (uint l = 0u; l < 32u; ++l) {
            dst_q.qs[l] = char(clamp(rint(vals[l] * inv_d), -127.0f, 127.0f));
        }
    }
}

// ----------------------------------------------------------------------------
// 3. dspine_embed_q5k_row — Single-token Q5_K embedding lookup + optional RMS
//    Supports direct tok ID (use_tok_buf=0) or GPU-resident tok_buf[tok_idx] (use_tok_buf=1)
//    Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_embed_q5k_row(
    device const block_q5_K *embd    [[buffer(0)]],
    device float            *out     [[buffer(1)]], // [dim]
    device float            *rms_out [[buffer(2)]], // [1] written if cfg.z != 0
    device const uint       *tok_buf [[buffer(3)]], // read at tok_buf[cfg.x] if cfg.y != 0
    constant uint4          &cfg     [[buffer(4)]], // (tok_or_idx, use_tok_buf, write_rms, dim)
    uint tid                         [[thread_index_in_threadgroup]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sh[8];
    uint tok = (cfg.y != 0u) ? tok_buf[cfg.x] : cfg.x;
    uint dim = cfg.w;
    uint nb  = dim >> 8;
    float ss = 0.0f;

    for (uint i = tid; i < dim; i += 256u) {
        uint blk_idx = i >> 8;
        uint in_blk  = i & 255u;
        device const block_q5_K &b = embd[ulong(tok) * ulong(nb) + blk_idx];
        uint pair = in_blk >> 6;
        uint sub  = (in_blk >> 5) & 1u;
        uint l    = in_blk & 31u;
        uint is   = pair * 2u + sub;
        uchar sc, mn;
        get_scale_min_k4_dev(is, b.scales, sc, mn);
        uchar ql_byte = b.qs[pair * 32u + l];
        uint  q_low   = (sub == 0u) ? (ql_byte & 0xFu) : (ql_byte >> 4);
        uint  qh_bit  = (b.qh[l] >> is) & 1u;
        float val     = (float(b.d) * float(sc)) * float(q_low + (qh_bit << 4))
                      - (float(b.dmin) * float(mn));
        out[i] = val;
        ss += val * val;
    }

    if (cfg.z != 0u) {
        float w = simd_sum(ss);
        if (lane == 0u) sh[simd_gid] = w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
            if (lane == 0u) rms_out[0] = sqrt(max(tot / float(dim), 1e-6f));
        }
    }
}

// ----------------------------------------------------------------------------
// 4a. dspine_rmsnorm — Batched 1-centered RMSNorm (eps=1e-6)
//     Supports optional x_stride / out_stride and force_zero flag.
//     Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_rmsnorm(
    device const float *x   [[buffer(0)]],
    device const float *w   [[buffer(1)]],
    device float       *out [[buffer(2)]],
    constant uint4     &cfg [[buffer(3)]], // (dim, out_stride_or_0, force_zero, x_stride_or_0)
    uint bi                 [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    threadgroup float sh[8];
    uint dim        = cfg.x;
    uint out_stride = (cfg.y != 0u) ? cfg.y : dim;
    uint x_stride   = (cfg.w != 0u) ? cfg.w : dim;
    device float *dst = out + ulong(bi) * out_stride;

    if (cfg.z != 0u) {
        for (uint i = tid; i < dim; i += 256u) dst[i] = 0.0f;
        return;
    }

    device const float *src = x + ulong(bi) * x_stride;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = src[i];
        ss += v * v;
    }
    float sg_s = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = rsqrt(tot / float(dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];

    for (uint i = tid; i < dim; i += 256u) {
        dst[i] = src[i] * inv * w[i];
    }
}

// ----------------------------------------------------------------------------
// 4b. dspine_rmsnorm_per_row_w — Batched 1-centered RMSNorm with per-row weights
//     (e.g. aux_fusion.norms.0..4 in 1 dispatch!)
//     Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_rmsnorm_per_row_w(
    device const float *x   [[buffer(0)]], // [B, dim]
    device const float *w   [[buffer(1)]], // [B, w_stride]
    device float       *out [[buffer(2)]], // [B, dim]
    constant uint4     &cfg [[buffer(3)]], // (dim, w_stride_or_0, force_zero, 0)
    uint bi                 [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    ushort simd_gid         [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    threadgroup float sh[8];
    uint dim      = cfg.x;
    uint w_stride = (cfg.y != 0u) ? cfg.y : dim;
    device float *dst = out + ulong(bi) * dim;

    if (cfg.z != 0u) {
        for (uint i = tid; i < dim; i += 256u) dst[i] = 0.0f;
        return;
    }

    device const float *src = x + ulong(bi) * dim;
    device const float *wr  = w + ulong(bi) * w_stride;
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = src[i];
        ss += v * v;
    }
    float sg_s = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = rsqrt(tot / float(dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh[0];

    for (uint i = tid; i < dim; i += 256u) {
        dst[i] = src[i] * inv * wr[i];
    }
}

// ----------------------------------------------------------------------------
// 4c. dspine_add_gate_scale — out[b, i] = base[b_base, i] + scale * x[b_x, i]
//     mode bits:
//       bit 0 (1): broadcast base[0, i]
//       bit 1 (2): broadcast x[0, i]
//       bit 2 (4): unit scale (1.0f, ignores scale_w)
//       bit 3 (8): zero base (0.0f, ignores base)
//       bit 4 (16): scalar scale (scale_w[0] instead of scale_w[i])
//     Launch: gridTG = ((dim + 255) / 256, B, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_add_gate_scale(
    device const float *base    [[buffer(0)]],
    device const float *x       [[buffer(1)]],
    device const float *scale_w [[buffer(2)]],
    device float       *out     [[buffer(3)]],
    constant uint4     &cfg     [[buffer(4)]], // (dim, B, mode, 0)
    uint2 gid                   [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint b = gid.y;
    uint dim = cfg.x, B = cfg.y, mode = cfg.z;
    if (i >= dim || b >= B) return;

    float bv = ((mode & 8u) != 0u) ? 0.0f : base[((mode & 1u) != 0u ? 0u : b) * dim + i];
    float xv = x[((mode & 2u) != 0u ? 0u : b) * dim + i];
    float sv = ((mode & 4u) != 0u) ? 1.0f : (((mode & 16u) != 0u) ? scale_w[0] : scale_w[i]);
    out[b * dim + i] = fma(sv, xv, bv);
}

// ----------------------------------------------------------------------------
// 4d. dspine_silu_inplace — x[i] = silu(x[i]) for i < n
//     Launch: gridTG = ((n + 255) / 256, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_silu_inplace(
    device float  *x [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint tid         [[thread_position_in_grid]])
{
    if (tid < n) x[tid] = silu_f(x[tid]);
}

// ----------------------------------------------------------------------------
// 5. dspine_slot_init_up_q4_k — Coalesced einsum("jr,jrh->jh") + slot_embed + anc_rms
//    slot_init_up is Q4_K [6, 512, 2048] (8 block_q4_K blocks per [j, r] row).
//    Directly writes h_out[1 + j, c] = anc_rms[0] * (slot_embed[j, c] + delta[j, c]).
//    Launch: gridTG = (8, 6, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_slot_init_up_q4_k(
    device const float      *si_lat     [[buffer(0)]], // [6, 512]
    device const block_q4_K *W_up       [[buffer(1)]], // [6 * 512 * 8]
    device const float      *slot_embed [[buffer(2)]], // [6, 2048]
    device const float      *anc_rms    [[buffer(3)]], // [1]
    device float            *h_out      [[buffer(4)]], // [7, 2048] (writes rows 1..6)
    constant uint4          &cfg        [[buffer(5)]], // (rank=512, dim=2048, apply_silu, 0)
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]])
{
    threadgroup float sh_lat[512];
    uint blk  = tg_id.x; // 0..7
    uint j    = tg_id.y; // 0..5
    uint rank = cfg.x;
    uint dim  = cfg.y;
    uint nb   = dim >> 8;
    bool do_silu = (cfg.z != 0u);

    for (uint r = tid; r < rank; r += 256u) {
        float v = si_lat[j * rank + r];
        sh_lat[r] = do_silu ? silu_f(v) : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c    = blk * 256u + tid;
    uint pair = tid >> 6;          // 0..3
    uint sub  = tid >> 5;          // 0..7
    uint hi   = sub & 1u;          // 0 or 1
    uint l    = tid & 31u;         // 0..31

    float acc = 0.0f;
    device const block_q4_K *w_base = W_up + ulong(j * rank) * ulong(nb) + blk;
    for (uint r = 0u; r < rank; ++r) {
        device const block_q4_K &b = w_base[ulong(r) * ulong(nb)];
        uchar sc, mn;
        get_scale_min_k4_dev(sub, b.scales, sc, mn);
        uchar qbyte = b.qs[pair * 32u + l];
        uint  q     = hi ? (qbyte >> 4) : (qbyte & 0xFu);
        float wval  = float(b.d) * float(sc) * float(q) - float(b.dmin) * float(mn);
        acc = fma(sh_lat[r], wval, acc);
    }

    h_out[(1u + j) * dim + c] = anc_rms[0] * (slot_embed[j * dim + c] + acc);
}

// ----------------------------------------------------------------------------
// 6. dspine_ctx_combine — Fused raw_ctx[l] + RMSNorm(..., context_norm, 1e-6)
//    raw_ctx[l, c] = base_ctx[c] + sum_{k=0..5} probs[l, k] * taps6[k, c]
//    Launch: gridTG = (5, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_ctx_combine(
    device const float *base_ctx      [[buffer(0)]], // [2048]
    device const float *taps6         [[buffer(1)]], // [6, 2048] = [aux_prev[0..4], h_prev]
    device const float *fusion_w      [[buffer(2)]], // [5, 6] raw logits (is_probs=0) or probs (is_probs=1)
    device const float *context_norm  [[buffer(3)]], // [2048]
    device float       *ctx5_out      [[buffer(4)]], // [5, 2048]
    constant uint4     &cfg           [[buffer(5)]], // (dim=2048, is_probs, valid, 0)
    uint l                            [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    ushort simd_gid                   [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float sh_p[6];
    threadgroup float sh_ss[8];
    uint dim   = cfg.x;
    bool valid = (cfg.z != 0u);

    if (tid == 0u) {
        if (cfg.y != 0u) {
            for (uint k = 0u; k < 6u; ++k) sh_p[k] = fusion_w[l * 6u + k];
        } else {
            float mx = -INFINITY;
            float wv[6];
            for (uint k = 0u; k < 6u; ++k) {
                wv[k] = fusion_w[l * 6u + k];
                mx = max(mx, wv[k]);
            }
            float s = 0.0f;
            for (uint k = 0u; k < 6u; ++k) {
                wv[k] = exp(wv[k] - mx);
                s += wv[k];
            }
            float inv_s = 1.0f / s;
            for (uint k = 0u; k < 6u; ++k) sh_p[k] = wv[k] * inv_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p0 = sh_p[0], p1 = sh_p[1], p2 = sh_p[2], p3 = sh_p[3], p4 = sh_p[4], p5 = sh_p[5];
    float v[8];
    float ss = 0.0f;
    uint n_iter = dim >> 8; // 8 for dim=2048
    for (uint it = 0u; it < n_iter; ++it) {
        uint c = it * 256u + tid;
        float val = base_ctx[c];
        if (valid) {
            val = fma(p0, taps6[0u * dim + c], val);
            val = fma(p1, taps6[1u * dim + c], val);
            val = fma(p2, taps6[2u * dim + c], val);
            val = fma(p3, taps6[3u * dim + c], val);
            val = fma(p4, taps6[4u * dim + c], val);
            val = fma(p5, taps6[5u * dim + c], val);
        }
        v[it] = val;
        ss += val * val;
    }

    float sg_s = simd_sum(ss);
    if (lane == 0u) sh_ss[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh_ss[lane] : 0.0f);
        if (lane == 0u) sh_ss[0] = rsqrt(tot / float(dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_ss[0];

    device float *dst = ctx5_out + ulong(l) * dim;
    for (uint it = 0u; it < n_iter; ++it) {
        uint c = it * 256u + tid;
        dst[c] = v[it] * inv * context_norm[c];
    }
}

// ----------------------------------------------------------------------------
// 7. dspine_dflash_conv2 — DFlashConv2 prepare (phase=0) & finish+res (phase=1)
//    g = c >> 4 (128 groups x 16 ch = 2048), prev[0] = 0, prev[s] = x[s-1].
//    base_kernel[phase, tap, c] -> [2, 2, 2048]
//    Launch: gridTG = (8, 7, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_dflash_conv2(
    device const float *x           [[buffer(0)]], // [B, 2048]
    device const float *kproj       [[buffer(1)]], // [B, 512]
    device const float *base_kernel [[buffer(2)]], // [2, 2, 2048]
    device const float *res         [[buffer(3)]], // [B, 2048] (used when phase==1)
    device float       *out         [[buffer(4)]], // [B, 2048]
    constant uint4     &cfg         [[buffer(5)]], // (dim=2048, B=7, phase, 0)
    uint2 gid                       [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint s = gid.y;
    uint dim = cfg.x, B = cfg.y, phase = cfg.z;
    if (c >= dim || s >= B) return;

    uint g = c >> 4;
    uint kp_off = s * 512u + phase * 256u;
    float w0 = base_kernel[phase * 2u * dim + 0u * dim + c] + kproj[kp_off + g];
    float w1 = base_kernel[phase * 2u * dim + 1u * dim + c] + kproj[kp_off + 128u + g];

    float cur  = x[s * dim + c];
    float prev = (s == 0u) ? 0.0f : x[(s - 1u) * dim + c];
    float y    = fma(w0, cur, w1 * prev);
    out[s * dim + c] = (phase != 0u) ? (res[s * dim + c] + y) : y;
}

// ----------------------------------------------------------------------------
// 8. dspine_qsa_qk_prep — Split qg[B, 8192] -> q_raw, gate; 0-centered
//    (1 + q_norm)/(1 + k_norm) RMSNorm; partial NeoX RoPE(64, theta=1e7) at
//    pos = anc_pos + s; multiply all 256 Q dims by (1 + q_scale[h, d]).
//    Launch: gridTG = (18, B, 1), tg = (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_qsa_qk_prep(
    device const float *qg       [[buffer(0)]], // [B, 8192]
    device const float *k_raw    [[buffer(1)]], // [B, 512]
    device const float *q_norm   [[buffer(2)]], // [256] (0-centered)
    device const float *k_norm   [[buffer(3)]], // [256] (0-centered)
    device const float *q_scale  [[buffer(4)]], // [16, 256] (0-centered)
    device float       *q_out    [[buffer(5)]], // [B, 16, 256]
    device float       *gate_out [[buffer(6)]], // [B, 16, 256]
    device float       *k_out    [[buffer(7)]], // [B, 2, 256]
    constant uint4     &cfg      [[buffer(8)]], // (anc_pos, B, 0, 0)
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x; // 0..15 Q heads, 16..17 K heads
    uint s   = tg_id.y; // 0..B-1
    if (s >= cfg.y) return;
    uint pos = cfg.x + s;

    float freq  = pow(10000000.0f, -float(2u * lane) / 64.0f);
    float theta = float(pos) * freq;
    float cs    = cos(theta);
    float sn    = sin(theta);

    if (idx < 16u) {
        device const float *qh = qg + s * 8192u + idx * 512u;
        device const float *gh = qh + 256u;
        device float *qo = q_out    + s * 4096u + idx * 256u;
        device float *go = gate_out + s * 4096u + idx * 256u;
        device const float *qs = q_scale + idx * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) {
            float v = qh[i];
            ss += v * v;
            go[i] = gh[i];
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = qh[lane]       * inv * (1.0f + q_norm[lane]);
        float x1 = qh[lane + 32u] * inv * (1.0f + q_norm[lane + 32u]);
        float r0 = x0 * cs - x1 * sn;
        float r1 = x0 * sn + x1 * cs;
        qo[lane]       = r0 * (1.0f + qs[lane]);
        qo[lane + 32u] = r1 * (1.0f + qs[lane + 32u]);

        for (uint i = 64u + lane; i < 256u; i += 32u) {
            qo[i] = qh[i] * inv * (1.0f + q_norm[i]) * (1.0f + qs[i]);
        }
    } else {
        uint hk = idx - 16u;
        device const float *kh = k_raw + s * 512u + hk * 256u;
        device float       *ko = k_out + s * 512u + hk * 256u;

        float ss = 0.0f;
        for (uint i = lane; i < 256u; i += 32u) {
            float v = kh[i];
            ss += v * v;
        }
        float inv = rsqrt(simd_sum(ss) / 256.0f + 1e-6f);

        float x0 = kh[lane]       * inv * (1.0f + k_norm[lane]);
        float x1 = kh[lane + 32u] * inv * (1.0f + k_norm[lane + 32u]);
        ko[lane]       = x0 * cs - x1 * sn;
        ko[lane + 32u] = x0 * sn + x1 * cs;

        for (uint i = 64u + lane; i < 256u; i += 32u) {
            ko[i] = kh[i] * inv * (1.0f + k_norm[i]);
        }
    }
}

// ----------------------------------------------------------------------------
// 9. Joint GQA-8 Shared-KV Online FlashAttention (FP16 & Q8_0 prefix + causal
//    block [0..s] + learned sink_logits[h] + sigmoid(gate))
//    Both single-pass (gridTG=(2, B, 1)) and Split-K (gridTG=(2, B, n_splits)
//    + reduce gridTG=(16, B, 1)) provided!
// ----------------------------------------------------------------------------
inline void dspine_qsa_block_tile_update(
    float4 q0, float4 q1,
    device const float *k_blk, device const float *v_blk,
    uint s, uint hk, uint sg, uint lane,
    threadgroup half4 (&shK)[8][64], threadgroup half4 (&shV)[8][64],
    thread float &m_max, thread float &l_sum, thread float4 &o0, thread float4 &o1)
{
    uint cnt = s + 1u; // 1..7 (fits in 1 tile of 8!)
    uint l2  = lane * 2u;
    if (sg < cnt) {
        uint off = (sg * 2u + hk) * 256u + lane * 8u;
        device const float4 *kt = (device const float4 *)(k_blk + off);
        device const float4 *vt = (device const float4 *)(v_blk + off);
        shK[sg][l2]      = half4(kt[0]);
        shK[sg][l2 + 1u] = half4(kt[1]);
        shV[sg][l2]      = half4(vt[0]);
        shV[sg][l2 + 1u] = half4(vt[1]);
    } else {
        shK[sg][l2] = shK[sg][l2 + 1u] = half4(0.0h);
        shV[sg][l2] = shV[sg][l2 + 1u] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[8];
    float tile_max = m_max;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float score = simd_sum(dot(q0, float4(shK[k][l2])) + dot(q1, float4(shK[k][l2 + 1u])));
        if (k >= cnt) score = -INFINITY;
        sc[k] = score;
        tile_max = max(tile_max, score);
    }
    float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
    l_sum *= exp_old;
    o0 *= exp_old;
    o1 *= exp_old;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float w = (k < cnt) ? fast::exp2(sc[k] - tile_max) : 0.0f;
        l_sum = max(l_sum, l_sum + w);
        o0 = fma(float4(w), float4(shV[k][l2]),      o0);
        o1 = fma(float4(w), float4(shV[k][l2 + 1u]), o1);
    }
    m_max = tile_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-pass FP16 prefix + causal block + sink + gate
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void dspine_qsa_attn_joint_fp16(
    device const float *Q_rot       [[buffer(0)]], // [B, 16, 256]
    device const float *G_attn      [[buffer(1)]], // [B, 16, 256]
    device const half  *K_cache     [[buffer(2)]], // [max_ctx, 2, 256] (layer-offset)
    device const half  *V_cache     [[buffer(3)]], // [max_ctx, 2, 256] (layer-offset)
    device const float *k_blk       [[buffer(4)]], // [B, 2, 256]
    device const float *v_blk       [[buffer(5)]], // [B, 2, 256]
    device const uint  *sel_pos     [[buffer(6)]], // [2048] (layer-offset)
    device const uint  *sel_len_ptr [[buffer(7)]], // [1] (layer-offset)
    device const float *sink_logits [[buffer(8)]], // [16]
    device float       *out         [[buffer(9)]], // [B, 16, 256]
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    constexpr float kLog2E      = 1.4426950408889634f;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];

    uint hk = tg_id.x;
    uint s  = tg_id.y;
    uint h  = hk * 8u + sg;
    uint n_sel = sel_len_ptr[0];
    uint head_off = s * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0] * kScaleLog2E, q1 = qp[1] * kScaleLog2E;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = sink_logits[h] * kLog2E;
    float l_sum = 1.0f;
    uint l2 = lane * 2u;

    for (uint base = 0u; base < n_sel; base += 8u) {
        uint cnt = min(8u, n_sel - base);
        if (sg < cnt) {
            uint t = sel_pos[base + sg];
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
            float score = simd_sum(dot(q0, float4(shK[k][l2])) + dot(q1, float4(shK[k][l2 + 1u])));
            if (k >= cnt) score = -INFINITY;
            sc[k] = score;
            tile_max = max(tile_max, score);
        }
        float exp_old = fast::exp2(m_max - tile_max);
        l_sum *= exp_old;
        o0 *= exp_old;
        o1 *= exp_old;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float w = (k < cnt) ? fast::exp2(sc[k] - tile_max) : 0.0f;
            l_sum = max(l_sum, l_sum + w);
            o0 = fma(float4(w), float4(shV[k][l2]),      o0);
            o1 = fma(float4(w), float4(shV[k][l2 + 1u]), o1);
        }
        m_max = tile_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    dspine_qsa_block_tile_update(q0, q1, k_blk, v_blk, s, hk, sg, lane, shK, shV, m_max, l_sum, o0, o1);
    qsa_gqa8_store({o0, o1, m_max, l_sum}, G_attn, out, head_off);
}

// Single-pass Q8_0 prefix + causal block + sink + gate
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void dspine_qsa_attn_joint_q8(
    device const float *Q_rot       [[buffer(0)]],
    device const float *G_attn      [[buffer(1)]],
    device const char  *K_q         [[buffer(2)]],
    device const char  *V_q         [[buffer(3)]],
    device const half  *K_sc        [[buffer(4)]],
    device const half  *V_sc        [[buffer(5)]],
    device const float *k_blk       [[buffer(6)]],
    device const float *v_blk       [[buffer(7)]],
    device const uint  *sel_pos     [[buffer(8)]],
    device const uint  *sel_len_ptr [[buffer(9)]],
    device const float *sink_logits [[buffer(10)]],
    device float       *out         [[buffer(11)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    constexpr float kLog2E      = 1.4426950408889634f;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];

    uint hk = tg_id.x;
    uint s  = tg_id.y;
    uint h  = hk * 8u + sg;
    uint n_sel = sel_len_ptr[0];
    uint head_off = s * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0] * kScaleLog2E, q1 = qp[1] * kScaleLog2E;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = sink_logits[h] * kLog2E;
    float l_sum = 1.0f;
    uint l2  = lane * 2u;
    uint blk = lane >> 2;

    for (uint base = 0u; base < n_sel; base += 8u) {
        uint cnt = min(8u, n_sel - base);
        if (sg < cnt) {
            uint t = sel_pos[base + sg];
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
            float score = simd_sum(dot(q0, float4(shK[k][l2])) + dot(q1, float4(shK[k][l2 + 1u])));
            if (k >= cnt) score = -INFINITY;
            sc[k] = score;
            tile_max = max(tile_max, score);
        }
        float exp_old = fast::exp2(m_max - tile_max);
        l_sum *= exp_old;
        o0 *= exp_old;
        o1 *= exp_old;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float w = (k < cnt) ? fast::exp2(sc[k] - tile_max) : 0.0f;
            l_sum = max(l_sum, l_sum + w);
            o0 = fma(float4(w), float4(shV[k][l2]),      o0);
            o1 = fma(float4(w), float4(shV[k][l2 + 1u]), o1);
        }
        m_max = tile_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    dspine_qsa_block_tile_update(q0, q1, k_blk, v_blk, s, hk, sg, lane, shK, shV, m_max, l_sum, o0, o1);
    qsa_gqa8_store({o0, o1, m_max, l_sum}, G_attn, out, head_off);
}

// Split-K FP16 prefix + causal block (on sp_id==0 with sink init) -> merge with existing qsa_attn_splitk_reduce!
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void dspine_qsa_attn_joint_splitk_fp16(
    device const float *Q_rot       [[buffer(0)]],
    device const half  *K_cache     [[buffer(1)]],
    device const half  *V_cache     [[buffer(2)]],
    device const float *k_blk       [[buffer(3)]],
    device const float *v_blk       [[buffer(4)]],
    device const uint  *sel_pos     [[buffer(5)]],
    device const uint  *sel_len_ptr [[buffer(6)]],
    device const float *sink_logits [[buffer(7)]],
    device float       *part_o      [[buffer(8)]],  // [B, n_splits, 16, 256]
    device float2      *part_ml     [[buffer(9)]],  // [B, n_splits, 16]
    constant uint      &n_splits    [[buffer(10)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    constexpr float kLog2E      = 1.4426950408889634f;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];

    uint hk    = tg_id.x;
    uint s     = tg_id.y;
    uint sp_id = tg_id.z;
    uint h     = hk * 8u + sg;
    uint n_sel = sel_len_ptr[0];
    uint s_lo  = (n_sel * sp_id) / n_splits;
    uint s_hi  = (n_sel * (sp_id + 1u)) / n_splits;
    uint head_off = s * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);

    QsaPartial p = qsa_gqa8_partial<true>(
        qp, K_cache, V_cache, sel_pos, s_lo, s_hi, hk, sg, lane, shK, shV);

    if (sp_id == 0u) {
        // Fold learned sink logit and causal block [0..s] into split 0!
        float sink_m = sink_logits[h] * kLog2E;
        if (p.sum > 0.0f) {
            float nm = max(p.max_log2, sink_m);
            float ew = fast::exp2(p.max_log2 - nm);
            p.lo *= ew; p.hi *= ew;
            p.sum = p.sum * ew + fast::exp2(sink_m - nm);
            p.max_log2 = nm;
        } else {
            p.max_log2 = sink_m;
            p.sum = 1.0f;
        }
        float4 q0 = qp[0] * kScaleLog2E, q1 = qp[1] * kScaleLog2E;
        dspine_qsa_block_tile_update(q0, q1, k_blk, v_blk, s, hk, sg, lane, shK, shV,
                                     p.max_log2, p.sum, p.lo, p.hi);
    }

    uint slot = (s * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// Split-K Q8_0 prefix + causal block (on sp_id==0 with sink init) -> merge with existing qsa_attn_splitk_reduce!
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void dspine_qsa_attn_joint_splitk_q8(
    device const float *Q_rot       [[buffer(0)]],
    device const char  *K_q         [[buffer(1)]],
    device const char  *V_q         [[buffer(2)]],
    device const half  *K_sc        [[buffer(3)]],
    device const half  *V_sc        [[buffer(4)]],
    device const float *k_blk       [[buffer(5)]],
    device const float *v_blk       [[buffer(6)]],
    device const uint  *sel_pos     [[buffer(7)]],
    device const uint  *sel_len_ptr [[buffer(8)]],
    device const float *sink_logits [[buffer(9)]],
    device float       *part_o      [[buffer(10)]],
    device float2      *part_ml     [[buffer(11)]],
    constant uint      &n_splits    [[buffer(12)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    constexpr float kLog2E      = 1.4426950408889634f;
    constexpr float kScaleLog2E = 0.0625f * kLog2E;
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];

    uint hk    = tg_id.x;
    uint s     = tg_id.y;
    uint sp_id = tg_id.z;
    uint h     = hk * 8u + sg;
    uint n_sel = sel_len_ptr[0];
    uint s_lo  = (n_sel * sp_id) / n_splits;
    uint s_hi  = (n_sel * (sp_id + 1u)) / n_splits;
    uint head_off = s * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);

    QsaPartial p = qsa_gqa8_partial_q8<true>(
        qp, K_q, K_sc, V_q, V_sc, sel_pos, s_lo, s_hi, hk, sg, lane, shK, shV);

    if (sp_id == 0u) {
        float sink_m = sink_logits[h] * kLog2E;
        if (p.sum > 0.0f) {
            float nm = max(p.max_log2, sink_m);
            float ew = fast::exp2(p.max_log2 - nm);
            p.lo *= ew; p.hi *= ew;
            p.sum = p.sum * ew + fast::exp2(sink_m - nm);
            p.max_log2 = nm;
        } else {
            p.max_log2 = sink_m;
            p.sum = 1.0f;
        }
        float4 q0 = qp[0] * kScaleLog2E, q1 = qp[1] * kScaleLog2E;
        dspine_qsa_block_tile_update(q0, q1, k_blk, v_blk, s, hk, sg, lane, shK, shV,
                                     p.max_log2, p.sum, p.lo, p.hi);
    }

    uint slot = (s * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo; po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// ----------------------------------------------------------------------------
// 10. dspine_qsa_sel_wloc — Exact DSpine2 k_sel=2048, w_loc=512 selector
//     When a <= k_sel: emits 0..a-1, sel_len = a.
//     When a > k_sel: selects top-(k_sel - w_loc)/4 (=384) blocks from
//     scores[li, 0..tail_blocks-1] (tail_start = a - w_loc, tail_blocks = tail_start >> 2),
//     expands to 1536 sorted positions, appends [tail_start .. a-1] (512 positions).
//     Launch: gridTG = (5, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_qsa_sel_wloc(
    device const float *scores  [[buffer(0)]], // [5, score_stride]
    device uint        *sel_pos [[buffer(1)]], // [5, 2048]
    device uint        *sel_len [[buffer(2)]], // [5]
    constant uint4     &params  [[buffer(3)]], // (a, score_stride, k_sel=2048, w_loc=512)
    uint li                     [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]])
{
    uint a            = params.x;
    uint score_stride = params.y;
    uint k_sel        = params.z;
    uint w_loc        = params.w;
    device uint *dst  = sel_pos + li * k_sel;

    if (a <= k_sel) {
        for (uint p = tid; p < a; p += 256u) dst[p] = p;
        if (tid == 0u) sel_len[li] = a;
        return;
    }

    uint tail_start  = a - w_loc;
    uint tail_blocks = tail_start >> 2;
    uint n_pick      = (k_sel - w_loc) >> 2; // 384 blocks -> 1536 positions

    if (tail_blocks <= n_pick) {
        uint pre_pos = tail_blocks * 4u;
        for (uint p = tid; p < pre_pos; p += 256u) dst[p] = p;
        for (uint i = tid; i < w_loc; i += 256u) dst[pre_pos + i] = tail_start + i;
        if (tid == 0u) sel_len[li] = pre_pos + w_loc;
        return;
    }

    device const float *sb = scores + ulong(li) * score_stride;
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = n_pick; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        uint mask  = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        uint pval  = sh_prefix_val;
        uint rem   = sh_remaining;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint b = tid; b < tail_blocks; b += 256u) {
                uint k = float_to_ordered_u32(sb[b]);
                atomic_fetch_add_explicit(&hist[k >> 24], 1u, memory_order_relaxed);
            }
        } else {
            for (uint b = tid; b < tail_blocks; b += 256u) {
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

    uint kth     = sh_prefix_val;
    bool exact_b = (sh_exact_boundary != 0u);
    uint n_words = (tail_blocks + 31u) >> 5;
    uint mask_gt = 0u, mask_eq = 0u;
    if (tid < n_words) {
        uint b0 = tid << 5;
        uint n_loc = min(32u, tail_blocks - b0);
        if (exact_b) {
            for (uint j = 0u; j < n_loc; ++j) {
                if (float_to_ordered_u32(sb[b0 + j]) >= kth) mask_gt |= (1u << j);
            }
        } else {
            for (uint j = 0u; j < n_loc; ++j) {
                uint k = float_to_ordered_u32(sb[b0 + j]);
                if (k > kth) mask_gt |= (1u << j);
                else if (k == kth) mask_eq |= (1u << j);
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

    uint pre_pos = n_pick * 4u; // 1536
    for (uint i = tid; i < w_loc; i += 256u) {
        dst[pre_pos + i] = tail_start + i;
    }
    if (tid == 0u) sel_len[li] = pre_pos + w_loc; // 2048
}

// ----------------------------------------------------------------------------
// 11. dspine_gdn_conv4_prep — 4-tap causal depthwise conv over [bnd[3], cur[7]]
//     + SiLU + L2-norm(128, eps=1e-6) on q & k (NO L2-norm on v) + g, beta (if is_wy)
//     cfg = (B=7, is_wy, bnd_valid_mask, 0)
//       bnd_valid_mask bits 0..2: bit t=1 means bnd[t] is valid (a >= 3-t)
//     Launch: gridTG = (32, 1, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_gdn_conv4_prep(
    device const float *q_bnd     [[buffer(0)]],  // [3, 2048]
    device const float *q_cur     [[buffer(1)]],  // [B, 2048]
    device const float *conv_q_w  [[buffer(2)]],  // [2048, 4]
    device const float *kv_bnd    [[buffer(3)]],  // [3, 6144] (unused if !is_wy)
    device const float *kv_cur    [[buffer(4)]],  // [B, 6144] (unused if !is_wy)
    device const float *conv_kv_w [[buffer(5)]],  // [6144, 4] (unused if !is_wy)
    device const float *a_in      [[buffer(6)]],  // [B, 32]   (unused if !is_wy)
    device const float *b_in      [[buffer(7)]],  // [B, 32]   (unused if !is_wy)
    device const float *A_log     [[buffer(8)]],  // [32]      (unused if !is_wy)
    device const float *dt_bias   [[buffer(9)]],  // [32]      (unused if !is_wy)
    device float       *q_out     [[buffer(10)]], // [B, 2048]
    device float       *k_out     [[buffer(11)]], // [B, 2048] (if is_wy)
    device float       *v_out     [[buffer(12)]], // [B, 4096] (if is_wy)
    device float       *g_out     [[buffer(13)]], // [32, B]   (if is_wy)
    device float       *beta_out  [[buffer(14)]], // [32, B]   (if is_wy)
    constant uint4     &cfg       [[buffer(15)]], // (B=7, is_wy, bnd_valid_mask, 0)
    uint hv                       [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float sh_ss[4];
    uint B      = cfg.x;
    bool is_wy  = (cfg.y != 0u);
    uint vmask  = cfg.z;

    // Q (heads 0..15)
    if (hv < 16u) {
        uint c = hv * 128u + d;
        float4 w = ((device const float4 *)conv_q_w)[c];
        float seq[10];
        seq[0] = ((vmask & 1u) != 0u) ? q_bnd[0u * 2048u + c] : 0.0f;
        seq[1] = ((vmask & 2u) != 0u) ? q_bnd[1u * 2048u + c] : 0.0f;
        seq[2] = ((vmask & 4u) != 0u) ? q_bnd[2u * 2048u + c] : 0.0f;
        for (uint s = 0u; s < B; ++s) seq[3u + s] = q_cur[s * 2048u + c];

        for (uint s = 0u; s < B; ++s) {
            float y = w.x * seq[s] + w.y * seq[s + 1u] + w.z * seq[s + 2u] + w.w * seq[s + 3u];
            y = silu_f(y);
            float sg_s = simd_sum(y * y);
            if (lane == 0u) sh_ss[simd_gid] = sg_s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = rsqrt(sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3] + 1e-6f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q_out[s * 2048u + c] = y * inv;
        }

        // K (heads 0..15, first 2048 channels of kv)
        if (is_wy) {
            float4 wk = ((device const float4 *)conv_kv_w)[c];
            seq[0] = ((vmask & 1u) != 0u) ? kv_bnd[0u * 6144u + c] : 0.0f;
            seq[1] = ((vmask & 2u) != 0u) ? kv_bnd[1u * 6144u + c] : 0.0f;
            seq[2] = ((vmask & 4u) != 0u) ? kv_bnd[2u * 6144u + c] : 0.0f;
            for (uint s = 0u; s < B; ++s) seq[3u + s] = kv_cur[s * 6144u + c];

            for (uint s = 0u; s < B; ++s) {
                float y = wk.x * seq[s] + wk.y * seq[s + 1u] + wk.z * seq[s + 2u] + wk.w * seq[s + 3u];
                y = silu_f(y);
                float sg_s = simd_sum(y * y);
                if (lane == 0u) sh_ss[simd_gid] = sg_s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv = rsqrt(sh_ss[0] + sh_ss[1] + sh_ss[2] + sh_ss[3] + 1e-6f);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                k_out[s * 2048u + c] = y * inv;
            }
        }
    }

    // V (all 32 heads, channels 2048..6143 of kv, SiLU ONLY — no L2-norm!) + g, beta
    if (is_wy) {
        uint cv = 2048u + hv * 128u + d;
        float4 wv = ((device const float4 *)conv_kv_w)[cv];
        float seq[10];
        seq[0] = ((vmask & 1u) != 0u) ? kv_bnd[0u * 6144u + cv] : 0.0f;
        seq[1] = ((vmask & 2u) != 0u) ? kv_bnd[1u * 6144u + cv] : 0.0f;
        seq[2] = ((vmask & 4u) != 0u) ? kv_bnd[2u * 6144u + cv] : 0.0f;
        for (uint s = 0u; s < B; ++s) seq[3u + s] = kv_cur[s * 6144u + cv];

        for (uint s = 0u; s < B; ++s) {
            float y = wv.x * seq[s] + wv.y * seq[s + 1u] + wv.z * seq[s + 2u] + wv.w * seq[s + 3u];
            v_out[s * 4096u + hv * 128u + d] = silu_f(y);
        }

        if (d < B) {
            float neg_exp_a = -exp(A_log[hv]);
            g_out[hv * B + d]    = neg_exp_a * softplus_f(a_in[d * 32u + hv] + dt_bias[hv]);
            beta_out[hv * B + d] = sigmoid_f(b_in[d * 32u + hv]);
        }
    }
}

// ----------------------------------------------------------------------------
// 12. dspine_gdn_wy7_gate_norm — CLSM GDN Reader (mode=0 readonly, mode=1 inblock_wy)
//     Maps hk = hv_pt >> 1 and CRITICAL V-HEAD REMAP:
//       hv_target = ((hv_pt & 1u) << 4) | (hv_pt >> 1)
//     Exact 7x7 nilpotent WY inverse: inv = ((I - L) @ (I + L^2)) @ (I + L^4)
//     Fused per-head 128-dim 1-centered RMSNorm(o, gdn_norm, 1e-6) * sigmoid(z).
//     Launch: gridTG = (32, 1, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_gdn_wy7_gate_norm(
    device const float *q_in     [[buffer(0)]],  // [B, 2048]
    device const float *k_in     [[buffer(1)]],  // [B, 2048] (mode=1)
    device const float *v_in     [[buffer(2)]],  // [B, 4096] (mode=1)
    device const float *z_in     [[buffer(3)]],  // [B, 4096]
    device const float *g_in     [[buffer(4)]],  // [32, B]   (mode=1)
    device const float *beta_in  [[buffer(5)]],  // [32, B]   (mode=1)
    device const float *S_target [[buffer(6)]],  // [32, 128, 128] (malm tiled V-head order!)
    device const float *gdn_norm [[buffer(7)]],  // [128] (1-centered)
    device float       *og_out   [[buffer(8)]],  // [B, 4096]
    constant uint4     &cfg      [[buffer(9)]],  // (B=7, mode: 0=readonly 1=wy, valid, 0)
    uint hv_pt                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    ushort simd_gid              [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    threadgroup float shQ[7][128];
    threadgroup float shK[7][128];
    threadgroup float shRq[7][128];
    threadgroup float shRk[7][128];
    threadgroup float shKK[7][7];
    threadgroup float shQK[7][7];
    threadgroup float shInv[7][7];
    threadgroup float shAttn[7][7];
    threadgroup float shTmp1[7][7];
    threadgroup float shTmp2[7][7];
    threadgroup float shExpCg[7];
    threadgroup float shBeta[7];
    threadgroup float shRed[4];

    uint B     = cfg.x; // 7
    uint mode  = cfg.y; // 0=readonly, 1=inblock_wy
    bool valid = (cfg.z != 0u);
    uint hk    = hv_pt >> 1;
    uint hv_target = ((hv_pt & 1u) << 4) | (hv_pt >> 1);
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)

    for (uint s = 0u; s < B; ++s) {
        shQ[s][tid] = q_in[s * 2048u + hk * 128u + tid];
        if (mode != 0u) {
            shK[s][tid] = k_in[s * 2048u + hk * 128u + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced S_target[hv_target, dv, dk] dot with shQ (and shK if mode==1)
    if (valid) {
        device const float *S_head = S_target + ulong(hv_target) * 16384ul;
        for (uint dv = simd_gid; dv < 128u; dv += 4u) {
            float4 sv = ((device const float4 *)(S_head + dv * 128u))[lane];
            for (uint s = 0u; s < B; ++s) {
                float rq = simd_sum(dot(sv, ((threadgroup const float4 *)shQ[s])[lane]));
                if (lane == 0u) shRq[s][dv] = rq;
                if (mode != 0u) {
                    float rk = simd_sum(dot(sv, ((threadgroup const float4 *)shK[s])[lane]));
                    if (lane == 0u) shRk[s][dv] = rk;
                }
            }
        }
    } else {
        for (uint s = 0u; s < B; ++s) {
            shRq[s][tid] = 0.0f;
            if (mode != 0u) shRk[s][tid] = 0.0f;
        }
    }

    float o_val[7];
    if (mode == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < B; ++s) o_val[s] = shRq[s][tid] * kScale;
    } else {
        // Compute 7x7 KK and QK dot products in parallel across 4 SIMDgroups
        uint n_pairs = B * B;
        for (uint p = simd_gid; p < n_pairs; p += 4u) {
            uint i = p / B;
            uint j = p % B;
            float4 ki = ((threadgroup const float4 *)shK[i])[lane];
            float4 kj = ((threadgroup const float4 *)shK[j])[lane];
            float4 qi = ((threadgroup const float4 *)shQ[i])[lane];
            float d_kk = simd_sum(dot(ki, kj));
            float d_qk = simd_sum(dot(qi, kj));
            if (lane == 0u) {
                shKK[i][j] = d_kk;
                shQK[i][j] = d_qk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact 7x7 nilpotent WY inverse in TG SRAM (zero per-thread stack spill!):
        // inv = ((I - L) @ (I + L^2)) @ (I + L^4)
        if (tid == 0u) {
            float cg[7];
            float running = 0.0f;
            for (uint s = 0u; s < B; ++s) {
                running += g_in[hv_pt * B + s];
                cg[s] = running;
                shExpCg[s] = exp(running);
                shBeta[s]  = beta_in[hv_pt * B + s];
            }
            // shTmp1 = L (strictly lower-tri), shAttn = (q*scale @ k^T) * (pd + I)
            for (uint i = 0u; i < B; ++i) {
                for (uint j = 0u; j < B; ++j) {
                    float pd = (i > j) ? exp(cg[i] - cg[j]) : 0.0f;
                    shTmp1[i][j] = (i > j) ? (shKK[i][j] * shBeta[i] * pd) : 0.0f;
                    float pd_eye = (i > j) ? pd : ((i == j) ? 1.0f : 0.0f);
                    shAttn[i][j] = (i >= j) ? (shQK[i][j] * kScale * pd_eye) : 0.0f;
                }
            }
            // shTmp2 = L^2
            for (uint i = 0u; i < B; ++i) {
                for (uint j = 0u; j < B; ++j) {
                    float s2 = 0.0f;
                    for (uint k = 0u; k < B; ++k) s2 = fma(shTmp1[i][k], shTmp1[k][j], s2);
                    shTmp2[i][j] = s2;
                }
            }
            // shKK = (I - L) @ (I + L^2)  [reusing shKK now that L is built!]
            for (uint i = 0u; i < B; ++i) {
                for (uint j = 0u; j < B; ++j) {
                    float s_ab = 0.0f;
                    for (uint k = 0u; k < B; ++k) {
                        float a_ik = ((i == k) ? 1.0f : 0.0f) - shTmp1[i][k];
                        float b_kj = ((k == j) ? 1.0f : 0.0f) + shTmp2[k][j];
                        s_ab = fma(a_ik, b_kj, s_ab);
                    }
                    shKK[i][j] = s_ab;
                }
            }
            // shTmp1 = I + L^4 = I + L^2 @ L^2
            for (uint i = 0u; i < B; ++i) {
                for (uint j = 0u; j < B; ++j) {
                    float s4 = (i == j) ? 1.0f : 0.0f;
                    for (uint k = 0u; k < B; ++k) s4 = fma(shTmp2[i][k], shTmp2[k][j], s4);
                    shTmp1[i][j] = s4;
                }
            }
            // shInv = ((I - L)(I + L^2)) @ (I + L^4)
            for (uint i = 0u; i < B; ++i) {
                for (uint j = 0u; j < B; ++j) {
                    float s_inv = 0.0f;
                    for (uint k = 0u; k < B; ++k) s_inv = fma(shKK[i][k], shTmp1[k][j], s_inv);
                    shInv[i][j] = s_inv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rhs[7], delta[7];
        for (uint s = 0u; s < B; ++s) {
            float v_val = v_in[s * 4096u + hv_pt * 128u + tid];
            rhs[s] = (v_val - shRk[s][tid] * shExpCg[s]) * shBeta[s];
        }
        for (uint i = 0u; i < B; ++i) {
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) acc = fma(shInv[i][j], rhs[j], acc);
            delta[i] = acc;
        }
        for (uint i = 0u; i < B; ++i) {
            float intra = 0.0f;
            for (uint j = 0u; j <= i; ++j) intra = fma(shAttn[i][j], delta[j], intra);
            o_val[i] = fma(shRq[i][tid] * kScale, shExpCg[i], intra);
        }
    }

    // Per-head 128-dim 1-centered RMSNorm(o, gdn_norm, 1e-6) * sigmoid(z)
    float nw = gdn_norm[tid];
    for (uint s = 0u; s < B; ++s) {
        float ov = o_val[s];
        float sg_s = simd_sum(ov * ov);
        if (lane == 0u) shRed[simd_gid] = sg_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((shRed[0] + shRed[1] + shRed[2] + shRed[3]) / 128.0f + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float zv = z_in[s * 4096u + hv_pt * 128u + tid];
        og_out[s * 4096u + hv_pt * 128u + tid] = (ov * inv * nw) * sigmoid_f(zv);
    }
}

// ----------------------------------------------------------------------------
// 13. dspine_bridge_top16_gather — Exact Top-16 over core_logits[6, 8192],
//     softmax(top16 * beta), weighted gather from emb_core[8192, 2048] (half)
//     into e_in[1+s, 2048], and copies raw_e into e_in[0, 2048].
//     Launch: gridTG = (6, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_bridge_top16_gather(
    device const float *core_logits  [[buffer(0)]], // [6, 8192]
    device const half  *emb_core     [[buffer(1)]], // [8192, 2048]
    device const float *raw_e        [[buffer(2)]], // [2048]
    device const float *raw_inv_temp [[buffer(3)]], // [2]
    device float       *e_in         [[buffer(4)]], // [7, 2048]
    constant uint4     &cfg          [[buffer(5)]], // (core_k=8192, hop, dim=2048, 0)
    uint s                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup float top_v[16];
    threadgroup uint  top_i[16];
    threadgroup float top_p[16];
    threadgroup uint  sh_win_i;

    uint core_k = cfg.x;
    uint hop    = cfg.y;
    uint dim    = cfg.z;

    if (s == 0u) {
        for (uint c = tid; c < dim; c += 256u) e_in[c] = raw_e[c];
    }

    // Load 32 elements per thread from core_logits[s, 0..core_k-1]
    device const float *row = core_logits + ulong(s) * core_k;
    float vals[32];
    float lv = -INFINITY;
    uint  li = 0xFFFFFFFFu;
    uint  lk = 0u;
    for (uint k = 0u; k < 32u; ++k) {
        uint idx = k * 256u + tid;
        float v  = (idx < core_k) ? row[idx] : -INFINITY;
        vals[k]  = v;
        if (v > lv || (v == lv && idx < li)) {
            lv = v; li = idx; lk = k;
        }
    }

    // 16 exact global-argmax extraction rounds (only 1 winning thread rescans per round!)
    for (uint m = 0u; m < 16u; ++m) {
        float wv = simd_max(lv);
        uint  wi = simd_min((lv == wv) ? li : 0xFFFFFFFFu);
        if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
            uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
            float fv = simd_max(sv);
            uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
            if (lane == 0u) {
                top_v[m] = fv;
                top_i[m] = fi;
                sh_win_i = fi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li == sh_win_i) {
            vals[lk] = -INFINITY;
            lv = -INFINITY; li = 0xFFFFFFFFu; lk = 0u;
            for (uint k = 0u; k < 32u; ++k) {
                uint idx = k * 256u + tid;
                float v  = vals[k];
                if (v > lv || (v == lv && idx < li)) {
                    lv = v; li = idx; lk = k;
                }
            }
        }
    }

    // Softmax(top16 * beta)
    if (tid == 0u) {
        float beta = 0.5f + 11.5f * sigmoid_f(raw_inv_temp[hop]);
        float mx   = top_v[0];
        float sumw = 0.0f;
        for (uint m = 0u; m < 16u; ++m) {
            float w = exp((top_v[m] - mx) * beta);
            top_p[m] = w;
            sumw += w;
        }
        float inv_s = 1.0f / sumw;
        for (uint m = 0u; m < 16u; ++m) top_p[m] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted embedding gather (256 threads x 8 floats = 2048 dims, coalesced half4 loads)
    uint c8 = tid * 8u;
    if (c8 < dim) {
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
        for (uint m = 0u; m < 16u; ++m) {
            float pm = top_p[m];
            device const half4 *ep = (device const half4 *)(emb_core + ulong(top_i[m]) * dim + c8);
            acc0 = fma(float4(pm), float4(ep[0]), acc0);
            acc1 = fma(float4(pm), float4(ep[1]), acc1);
        }
        device float4 *dst = (device float4 *)(e_in + ulong(1u + s) * dim + c8);
        dst[0] = acc0;
        dst[1] = acc1;
    }
}

// ----------------------------------------------------------------------------
// 14a. dspine_bridge_alibi_spine — 8-head causal ALiBi attention over [B, 512]
//      slope[h] = -0.25f * pow(2.0f, float(h) / 7.0f), scale = 0.125f (1/sqrt(64))
//      Launch: gridTG = (8, 1, 1), tg = (64, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_bridge_alibi_spine(
    device const float *Q   [[buffer(0)]], // [B, 512]
    device const float *K   [[buffer(1)]], // [B, 512]
    device const float *V   [[buffer(2)]], // [B, 512]
    device float       *U   [[buffer(3)]], // [B, 512]
    constant uint4     &cfg [[buffer(4)]], // (B=7, 0, 0, 0)
    uint h                  [[threadgroup_position_in_grid]],
    uint d                  [[thread_index_in_threadgroup]])
{
    threadgroup float shQ[7][64];
    threadgroup float shK[7][64];
    threadgroup float shV[7][64];
    threadgroup float shSc[7][7];

    uint B = cfg.x; // <= 7
    for (uint s = 0u; s < B; ++s) {
        uint off = s * 512u + h * 64u + d;
        shQ[s][d] = Q[off];
        shK[s][d] = K[off];
        shV[s][d] = V[off];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel computation of all B*(B+1)/2 (<= 28) lower-triangular dot products
    uint n_pairs = B * B;
    if (d < n_pairs) {
        uint s = d / B;
        uint j = d % B;
        if (j <= s) {
            float dot_qk = 0.0f;
            for (uint k = 0u; k < 64u; ++k) dot_qk = fma(shQ[s][k], shK[j][k], dot_qk);
            float slope = -0.25f * pow(2.0f, float(h) / 7.0f);
            shSc[s][j] = dot_qk * 0.125f + slope * float(s - j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < B; ++s) {
        float mx = -INFINITY;
        for (uint j = 0u; j <= s; ++j) mx = max(mx, shSc[s][j]);
        float sumw = 0.0f;
        float w[7];
        for (uint j = 0u; j <= s; ++j) {
            w[j] = exp(shSc[s][j] - mx);
            sumw += w[j];
        }
        float inv_s = 1.0f / sumw;
        float out_d = 0.0f;
        for (uint j = 0u; j <= s; ++j) out_d = fma(w[j] * inv_s, shV[j][d], out_d);
        U[s * 512u + h * 64u + d] = out_d;
    }
}

// ----------------------------------------------------------------------------
// 14b. dspine_bridge_rms_writeback — In-place RMS-scaled bridge residual:
//      h[s, c] += sqrt(max(mean(h[s]^2), 1e-30f)) * write_scales[hop] * delta[s, c]
//      Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_bridge_rms_writeback(
    device float       *h            [[buffer(0)]], // [B, 2048]
    device const float *delta        [[buffer(1)]], // [B, 2048]
    device const float *write_scales [[buffer(2)]], // [2]
    constant uint4     &cfg          [[buffer(3)]], // (dim=2048, hop, 0, 0)
    uint s                           [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    ushort simd_gid                  [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sh[8];
    uint dim = cfg.x;
    uint hop = cfg.y;
    device float       *hr = h     + ulong(s) * dim;
    device const float *dr = delta + ulong(s) * dim;

    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        float v = hr[i];
        ss += v * v;
    }
    float sg_s = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot = simd_sum((lane < 8u) ? sh[lane] : 0.0f);
        if (lane == 0u) sh[0] = sqrt(max(tot / float(dim), 1e-30f)) * write_scales[hop];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gain = sh[0];

    for (uint i = tid; i < dim; i += 256u) {
        hr[i] = fma(gain, dr[i], hr[i]);
    }
}

// ----------------------------------------------------------------------------
// 15a. dspine_shortlist_stage1 — Interleaved-tile Top-8 per 1024-id tile
//      243 interleaved tiles x top-8 = 1944 candidates per row (s = 0..6)
//      Launch: gridTG = (243, B, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_shortlist_stage1(
    device const float *logits    [[buffer(0)]], // [B, vocab]
    device float       *s1_vals   [[buffer(1)]], // [B, 243 * 8]
    device uint        *s1_ids    [[buffer(2)]], // [B, 243 * 8]
    constant uint4     &cfg       [[buffer(3)]], // (vocab=248320, n_tiles=243, 0, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[4];
    threadgroup uint  sh_i[4];
    threadgroup uint  sh_win_i;

    uint t       = tg_id.x;
    uint s       = tg_id.y;
    uint vocab   = cfg.x;
    uint n_tiles = cfg.y;
    device const float *row = logits + ulong(s) * vocab;

    float vals[8];
    uint  ids[8];
    float lv = -INFINITY;
    uint  li = 0xFFFFFFFFu;
    uint  lk = 0u;

    for (uint m = 0u; m < 8u; ++m) {
        uint k  = m * 128u + tid;
        uint id = t + k * n_tiles;
        float v = (id < vocab) ? row[id] : -INFINITY;
        vals[m] = v;
        ids[m]  = id;
        if (v > lv || (v == lv && id < li)) {
            lv = v; li = id; lk = m;
        }
    }

    ulong out_base = ulong(s * n_tiles + t) * 8ul;
    for (uint r = 0u; r < 8u; ++r) {
        float wv = simd_max(lv);
        uint  wi = simd_min((lv == wv) ? li : 0xFFFFFFFFu);
        if (lane == 0u) { sh_v[simd_gid] = wv; sh_i[simd_gid] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            float sv = (lane < 4u) ? sh_v[lane] : -INFINITY;
            uint  si = (lane < 4u) ? sh_i[lane] : 0xFFFFFFFFu;
            float fv = simd_max(sv);
            uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
            if (lane == 0u) {
                s1_vals[out_base + r] = fv;
                s1_ids[out_base + r]  = fi;
                sh_win_i = fi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (li == sh_win_i) {
            vals[lk] = -INFINITY;
            lv = -INFINITY; li = 0xFFFFFFFFu; lk = 0u;
            for (uint m = 0u; m < 8u; ++m) {
                float v = vals[m];
                uint id = ids[m];
                if (v > lv || (v == lv && id < li)) {
                    lv = v; li = id; lk = m;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 15b. dspine_shortlist_stage2 — Exact 4-pass 8-bit radix Top-1024 out of 1944
//      in threadgroup SRAM! Emits exact K=1024 unique candidate IDs per row.
//      Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_shortlist_stage2(
    device const float *s1_vals  [[buffer(0)]], // [B, n_in] (n_in=1944)
    device const uint  *s1_ids   [[buffer(1)]], // [B, n_in]
    device uint        *cand_ids [[buffer(2)]], // [B, k_out] (k_out=1024)
    constant uint4     &cfg      [[buffer(3)]], // (n_in=1944, k_out=1024, 0, 0)
    uint s                       [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint sh_key[2048];
    threadgroup uint sh_id[2048];
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_tot[8];
    threadgroup uint sh_prefix_val;
    threadgroup uint sh_remaining;
    threadgroup uint sh_exact_boundary;

    uint n_in  = cfg.x; // 1944 (<= 2048)
    uint k_out = cfg.y; // 1024
    device const float *rv = s1_vals + ulong(s) * n_in;
    device const uint  *ri = s1_ids  + ulong(s) * n_in;

    for (uint i = tid; i < n_in; i += 256u) {
        sh_key[i] = float_to_ordered_u32(rv[i]);
        sh_id[i]  = ri[i];
    }
    if (tid == 0u) { sh_prefix_val = 0u; sh_remaining = k_out; sh_exact_boundary = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - pass * 8u;
        uint mask  = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        uint pval  = sh_prefix_val;
        uint rem   = sh_remaining;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u) {
            for (uint i = tid; i < n_in; i += 256u) {
                atomic_fetch_add_explicit(&hist[sh_key[i] >> 24], 1u, memory_order_relaxed);
            }
        } else {
            for (uint i = tid; i < n_in; i += 256u) {
                uint k = sh_key[i];
                if ((k & mask) == pval) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint bin_idx = 255u - tid;
        uint cnt     = atomic_load_explicit(&hist[bin_idx], memory_order_relaxed);
        uint sg_inc  = simd_prefix_inclusive_sum(cnt);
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
            sh_remaining  = next_rem;
            if (next_rem == cnt) sh_exact_boundary = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_exact_boundary != 0u) break;
    }

    uint kth     = sh_prefix_val;
    bool exact_b = (sh_exact_boundary != 0u);
    uint mask_gt = 0u, mask_eq = 0u;
    for (uint m = 0u; m < 8u; ++m) {
        uint idx = tid * 8u + m;
        if (idx < n_in) {
            uint k = sh_key[idx];
            if (exact_b) {
                if (k >= kth) mask_gt |= (1u << m);
            } else {
                if (k > kth) mask_gt |= (1u << m);
                else if (k == kth) mask_eq |= (1u << m);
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
    uint out_pos = (f_inc - f_cnt) + sg_tot[sg];

    device uint *dst = cand_ids + ulong(s) * k_out;
    uint m = final_mask;
    while (m != 0u) {
        uint bit = ctz(m);
        m &= m - 1u;
        dst[out_pos++] = sh_id[tid * 8u + bit];
    }
}

// ----------------------------------------------------------------------------
// 16a. dspine_tail_q6k_gather_dot — Exact Q6_K dot product for 1024 shortlist
//      candidates: scores[k] = output.weight[cand_ids[s, k]] . x
//      Launch: gridTG = (256, 1, 1), tg = (128, 1, 1) (4 SGs/TG = 1024 SGs)
// ----------------------------------------------------------------------------
kernel void dspine_tail_q6k_gather_dot(
    device const block_q6_K *W_out    [[buffer(0)]], // [vocab, K/256]
    device const float      *x        [[buffer(1)]], // [K]
    device const uint       *cand_ids [[buffer(2)]], // [B, n_cand]
    device float            *scores   [[buffer(3)]], // [n_cand]
    constant uint4          &cfg      [[buffer(4)]], // (K=2048, n_cand=1024, step_s, 0)
    uint tg_id                        [[threadgroup_position_in_grid]],
    ushort simd_gid                   [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]])
{
    uint k = tg_id * 4u + simd_gid;
    uint K = cfg.x, n_cand = cfg.y, step_s = cfg.z;
    if (k >= n_cand) return;

    uint nb  = K >> 8;
    uint tok = cand_ids[ulong(step_s) * n_cand + k];
    float dot_val = q6k_exact_dot_sg(W_out + ulong(tok) * ulong(nb), x, nb, lane);
    if (lane == 0u) scores[k] = dot_val;
}

// ----------------------------------------------------------------------------
// 16b. dspine_tail_argmax_conf — 1-TG exact argmax + softmax max-prob confidence
//      Writes out_draft[s] = best_tok and out_conf[s] = max_prob (for min_conf
//      gating and GPU-resident next-step embedding lookup!).
//      Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void dspine_tail_argmax_conf(
    device const float *scores    [[buffer(0)]], // [n_cand]
    device const uint  *cand_ids  [[buffer(1)]], // [B, n_cand]
    device uint        *out_draft [[buffer(2)]], // [B]
    device float       *out_conf  [[buffer(3)]], // [B]
    constant uint4     &cfg       [[buffer(4)]], // (n_cand=1024, step_s, 0, 0)
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];

    uint n_cand = cfg.x;
    uint step_s = cfg.y;
    device const uint *cids = cand_ids + ulong(step_s) * n_cand;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint k = tid; k < n_cand; k += 256u) {
        float v = scores[k];
        uint  i = cids[k];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v; best_i = i;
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
        if (lane == 0u) {
            sh_v[0] = fv;
            out_draft[step_s] = fi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = sh_v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_e = 0.0f;
    for (uint k = tid; k < n_cand; k += 256u) {
        sum_e += exp(scores[k] - mx);
    }
    float sg_e = simd_sum(sum_e);
    if (lane == 0u) sh_v[simd_gid] = sg_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float tot_e = simd_sum((lane < 8u) ? sh_v[lane] : 0.0f);
        if (lane == 0u) out_conf[step_s] = (tot_e > 0.0f) ? (1.0f / tot_e) : 0.0f;
    }
}

// Zero-encoder-switch concurrent compute copy for trunk tap capture (avoids 8x MTLBlitCommandEncoder switches/verify!)
kernel void dspine_copy_f32(
    device const float4 *src [[buffer(0)]],
    device float4       *dst [[buffer(1)]],
    constant uint       &n4  [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]])
{
    if (tid < n4) dst[tid] = src[tid];
}
