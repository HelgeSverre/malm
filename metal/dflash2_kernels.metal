// ============================================================================
// Sprint Q3: Native Metal 3.1 DFlash2 Parallel Block Diffusion Drafter Kernels
// Targets incoai/Qwen4-35B-A3B-DFlash2 (5 dense layers, block_size=8, GQA 16:2,
// head_dim=128, sliding_window=2048, 2-stage grouped dynamic causal conv,
// 256-dim bilinear candidate_selector over 96,064 narrow vocab).
// ============================================================================

#define DF2_DIM              2048u
#define DF2_MLP_DIM          6144u
#define DF2_HEADS            16u
#define DF2_KV_HEADS         2u
#define DF2_HEAD_DIM         128u
#define DF2_BLOCK_SIZE       8u
#define DF2_RING_SIZE        2048u
#define DF2_RING_MASK        2047u
#define DF2_MASK_TOK         248077u
#define DF2_SEL_RANK         256u
#define DF2_SEL_TOPK         16u
#define DF2_NARROW_BASE      95744u
#define DF2_NARROW_SPEC_BASE 248000u
#define DF2_NARROW_VOCAB     96064u

// 1. Capture trunk layer tap (b_cur [B, 2048]) into concatenated buffer [B, 5 * 2048]
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void df2_tap_copy_f32(
    device const float *cur_in  [[buffer(0)]],
    device float       *tap_out [[buffer(1)]],
    constant uint      &slot    [[buffer(2)]], // 0..4 for il in {20, 24, 28, 32, 36}
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]])
{
    uint bi = tg_id.y;
    uint idx4 = tg_id.x * 256u + tid; // 0..511 (x4 = 0..2044)
    device const float4 *src = (device const float4 *)(cur_in + bi * 2048u);
    device float4       *dst = (device float4 *)(tap_out + (bi * 5u + slot) * 2048u);
    dst[idx4] = src[idx4];
}

// 2. Standard Qwen3 RMSNorm (dim=2048, eps=1e-6, batched B rows)
// Launch: gridTG = (B, 1, 1), tg = (256, 1, 1)
kernel void df2_rmsnorm_batch(
    device const float *x_in  [[buffer(0)]],
    device const float *w     [[buffer(1)]],
    device float       *y_out [[buffer(2)]],
    uint tg_id                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    ushort simd_gid           [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    threadgroup float sh_ss[8];
    uint bi = tg_id;
    device const float4 *xp = (device const float4 *)(x_in + bi * 2048u);
    device const float4 *wp = (device const float4 *)w;
    device float4       *yp = (device float4 *)(y_out + bi * 2048u);

    float4 v0 = xp[tid];
    float4 v1 = xp[tid + 256u];
    float ss = dot(v0, v0) + dot(v1, v1);
    ss = simd_sum(ss);
    if (lane == 0u) sh_ss[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        float t = (lane < 8u) ? sh_ss[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) sh_ss[0] = rsqrt(t / 2048.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_ss[0];
    yp[tid]        = v0 * inv * wp[tid];
    yp[tid + 256u] = v1 * inv * wp[tid + 256u];
}

// 3. Context K-Norm + NeoX RoPE (theta=1e7, dim=128) + Sliding-Window Ring Store (B rows)
// Launch: gridTG = (2, B, 1), tg = (64, 1, 1)
kernel void df2_kv_norm_rope_ring_store(
    device const float *K_raw   [[buffer(0)]], // [B, 256]
    device const float *V_raw   [[buffer(1)]], // [B, 256]
    device const float *w_knorm [[buffer(2)]], // [128]
    device half        *K_ring  [[buffer(3)]], // [2048, 2, 128]
    device half        *V_ring  [[buffer(4)]], // [2048, 2, 128]
    constant uint      &pos0    [[buffer(5)]],
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    ushort simd_gid             [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float sh_ss[2];
    uint hk = tg_id.x; // 0..1
    uint bi = tg_id.y;
    uint pos = pos0 + bi;
    uint slot = pos & DF2_RING_MASK;

    device const float *kh = K_raw + bi * 256u + hk * 128u;
    device const float *vh = V_raw + bi * 256u + hk * 128u;
    device half *kc = K_ring + (slot * 2u + hk) * 128u;
    device half *vc = V_ring + (slot * 2u + hk) * 128u;

    float x0 = kh[tid];
    float x1 = kh[tid + 64u];
    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) sh_ss[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sh_ss[0] + sh_ss[1]) / 128.0f + 1e-6f);

    float y0 = x0 * inv * w_knorm[tid];
    float y1 = x1 * inv * w_knorm[tid + 64u];
    // exact log2(1e7) / 64 = 0.36333588537830525f
    float freq = fast::exp2(-0.363335885f * float(tid));
    float theta = float(pos) * freq;
    float c = cos(theta), s = sin(theta);
    kc[tid]       = half(y0 * c - y1 * s);
    kc[tid + 64u] = half(y0 * s + y1 * c);
    vc[tid]       = half(vh[tid]);
    vc[tid + 64u] = half(vh[tid + 64u]);
}

// 4. Gather target Q5_K token_embd for B=8 block: row 0 = anchor_tok, rows 1..7 = mask_tok
// Launch: gridTG = (8, 8, 1), tg = (256, 1, 1)
kernel void df2_block_embed_q5k(
    device const block_q5_K *embd   [[buffer(0)]],
    device float            *out    [[buffer(1)]], // [8, 2048]
    constant uint2          &params [[buffer(2)]], // (anchor_tok, mask_tok)
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint ib = tg_id.x; // 0..7 (8 blocks of 256 = 2048)
    uint bi = tg_id.y; // 0..7
    uint tok = (bi == 0u) ? params.x : params.y;
    uint safe_tok = (tok < 248320u) ? tok : 0u;
    device const block_q5_K &b = embd[ulong(safe_tok) * 8ul + ulong(ib)];

    uint sub = tid >> 5;           // 0..7
    uint l   = tid & 31u;          // 0..31
    uint pair = sub >> 1;          // 0..3
    uint hi   = sub & 1u;          // 0..1
    uchar sc, mn;
    get_scale_min_k4_dev(sub, b.scales, sc, mn);
    uint qv = b.qs[pair * 32u + l];
    uint ql = hi ? ((qv >> 4) & 15u) : (qv & 15u);
    uint qh = ((b.qh[l] >> sub) & 1u) << 4;
    float w = float(b.d) * float(sc) * float(ql | qh) - float(b.dmin) * float(mn);
    out[bi * 2048u + ib * 256u + tid] = w;
}

// 5. 2-Stage Grouped Dynamic Causal Convolution (stage=0 prepare, stage=1 finish + optional residual)
// base_kernel: [2, 2, 2048] ([stage, tap, channel])
// dyn:         [8, 512]     ([row, stage, tap, group], group_size=16, num_groups=128)
// Launch: gridTG = (8, 8, 1), tg = (256, 1, 1)
kernel void df2_dyn_conv_b8(
    device const float *x_in        [[buffer(0)]], // [8, 2048]
    device const float *base_kernel [[buffer(1)]], // [2, 2, 2048]
    device const float *dyn         [[buffer(2)]], // [8, 512]
    device const float *residual    [[buffer(3)]], // [8, 2048] (read iff add_res != 0)
    device float       *out         [[buffer(4)]], // [8, 2048]
    constant uint2     &params      [[buffer(5)]], // (stage 0..1, add_res 0..1)
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint c = tg_id.x * 256u + tid;
    uint r = tg_id.y; // 0..7
    uint stage = params.x;
    uint add_res = params.y;
    uint g = c >> 4;  // 0..127

    uint base_s0 = (stage * 2u + 0u) * 2048u + c;
    uint dyn_s0  = r * 512u + (stage * 2u + 0u) * 128u + g;
    float w0 = base_kernel[base_s0] + dyn[dyn_s0];
    float val = w0 * x_in[r * 2048u + c];
    if (r > 0u) {
        uint base_s1 = (stage * 2u + 1u) * 2048u + c;
        uint dyn_s1  = r * 512u + (stage * 2u + 1u) * 128u + g;
        float w1 = base_kernel[base_s1] + dyn[dyn_s1];
        val = fma(w1, x_in[(r - 1u) * 2048u + c], val);
    }
    if (add_res) {
        val += residual[r * 2048u + c];
    }
    out[r * 2048u + c] = val;
}

// 6. Block Q/K Head RMSNorm + NeoX RoPE (theta=1e7, dim=128, B=8)
// Launch: gridTG = (18, 8, 1), tg = (64, 1, 1) -> 0..15 = Q heads, 16..17 = K heads
kernel void df2_qk_norm_rope_b8(
    device const float *Q_in    [[buffer(0)]], // [8, 2048]
    device const float *K_in    [[buffer(1)]], // [8, 256]
    device const float *w_qnorm [[buffer(2)]], // [128]
    device const float *w_knorm [[buffer(3)]], // [128]
    device float       *Q_out   [[buffer(4)]], // [8, 2048]
    device half        *K_out   [[buffer(5)]], // [8, 256]
    constant uint      &pos0    [[buffer(6)]], // anchor_pos
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    ushort simd_gid             [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float sh_ss[2];
    uint idx = tg_id.x; // 0..15 = Q, 16..17 = K
    uint bi  = tg_id.y; // 0..7
    uint pos = pos0 + bi;

    bool is_q = (idx < 16u);
    uint h = is_q ? idx : (idx - 16u);
    device const float *src = is_q ? (Q_in + bi * 2048u + h * 128u) : (K_in + bi * 256u + h * 128u);
    device const float *wn  = is_q ? w_qnorm : w_knorm;

    float x0 = src[tid];
    float x1 = src[tid + 64u];
    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) sh_ss[simd_gid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sh_ss[0] + sh_ss[1]) / 128.0f + 1e-6f);

    float y0 = x0 * inv * wn[tid];
    float y1 = x1 * inv * wn[tid + 64u];
    float freq = fast::exp2(-0.363335885f * float(tid));
    float theta = float(pos) * freq;
    float c = cos(theta), s = sin(theta);
    float r0 = y0 * c - y1 * s;
    float r1 = y0 * s + y1 * c;
    if (is_q) {
        device float *dst = Q_out + bi * 2048u + h * 128u;
        dst[tid]       = r0;
        dst[tid + 64u] = r1;
    } else {
        device half *dst = K_out + bi * 256u + h * 128u;
        dst[tid]       = half(r0);
        dst[tid + 64u] = half(r1);
    }
}

// 7. Causal + Sliding-Window-2048 GQA 16:2 Attention over [ring_ctx; block_kv] (head_dim=128, B=8)
// Launch: gridTG = (16, 8, 1), tg = (128, 1, 1) -> 4 simdgroups splitting keys, exact FP32 merge
kernel void df2_gqa_attn_b8(
    device const float *Q_rot     [[buffer(0)]], // [8, 2048]
    device const half  *K_ring    [[buffer(1)]], // [2048, 2, 128]
    device const half  *V_ring    [[buffer(2)]], // [2048, 2, 128]
    device const half  *K_blk     [[buffer(3)]], // [8, 256]
    device const float *V_blk     [[buffer(4)]], // [8, 256]
    device float       *out       [[buffer(5)]], // [8, 2048]
    constant uint      &cache_len [[buffer(6)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o[4][32];

    uint h  = tg_id.x; // 0..15
    uint bi = tg_id.y; // 0..7
    uint hk = h >> 3;  // 0..1 (GQA 8:1)

    uint q_pos = cache_len + bi;
    uint k_lo  = (q_pos >= (DF2_RING_SIZE - 1u)) ? (q_pos - (DF2_RING_SIZE - 1u)) : 0u;
    uint n_ctx = (cache_len > k_lo) ? (cache_len - k_lo) : 0u;
    uint n_blk = bi + 1u;
    uint total_k = n_ctx + n_blk;

    // 1/sqrt(128) * log2(e) = 0.08838834764831845 * 1.4426950408889634
    constexpr float kScaleLog2E = 0.1275174252548358f;
    float4 qv = ((device const float4 *)(Q_rot + bi * 2048u + h * 128u))[lane] * kScaleLog2E;

    float4 acc = float4(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint idx = sg; idx < total_k; idx += 4u) {
        float4 kv, vv;
        if (idx < n_ctx) {
            uint slot = (k_lo + idx) & DF2_RING_MASK;
            uint off = (slot * 2u + hk) * 128u;
            kv = float4(((device const half4 *)(K_ring + off))[lane]);
            vv = float4(((device const half4 *)(V_ring + off))[lane]);
        } else {
            uint j = idx - n_ctx;
            uint off = (j * 2u + hk) * 128u;
            kv = float4(((device const half4 *)(K_blk + off))[lane]);
            vv = ((device const float4 *)(V_blk + off))[lane];
        }
        float s = simd_sum(dot(qv, kv));
        float new_m = max(m_max, s);
        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - new_m) : 0.0f;
        float w = fast::exp2(s - new_m);
        acc = fma(float4(w), vv, acc * exp_old);
        l_sum = fma(l_sum, exp_old, w);
        m_max = new_m;
    }

    if (lane == 0u) { sh_m[sg] = m_max; sh_l[sg] = l_sum; }
    sh_o[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_max = max(max(sh_m[0], sh_m[1]), max(sh_m[2], sh_m[3]));
        float4 o_tot = float4(0.0f);
        float  l_tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            float ls = sh_l[s];
            if (ls > 0.0f) {
                float sc = fast::exp2(sh_m[s] - g_max);
                o_tot = fma(float4(sc), sh_o[s][lane], o_tot);
                l_tot = fma(ls, sc, l_tot);
            }
        }
        float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        ((device float4 *)(out + bi * 2048u + h * 128u))[lane] = o_tot * inv;
    }
}


// 9a. Exact Stage-1 Top-16 per chunk (64 chunks per proposal row, 7 rows)
// Launch: gridTG = (64, 7, 1), tg = (256, 1, 1)
kernel void df2_topk16_stage1(
    device const float *logits   [[buffer(0)]], // [7, vocab]
    device float       *part_val [[buffer(1)]], // [7, 64 * 16]
    device uint        *part_idx [[buffer(2)]], // [7, 64 * 16]
    constant uint      &vocab    [[buffer(3)]], // 96064
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    ushort sg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup float sh_L[1536]; // 6 KiB: cache chunk once in TG SRAM (16x less DRAM traffic!)

    uint chunk = tg_id.x; // 0..63
    uint row   = tg_id.y; // 0..6
    uint chunk_sz = (vocab + 63u) / 64u; // 1501 for vocab=96064
    uint lo = chunk * chunk_sz;
    uint hi = min(vocab, lo + chunk_sz);
    uint cnt = (hi > lo) ? (hi - lo) : 0u;
    device const float *L = logits + row * vocab + lo;

    for (uint j = tid; j < cnt; j += 256u) {
        sh_L[j] = L[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint j = tid; j < cnt; j += 256u) {
            float v = sh_L[j];
            if (v > bv || (v == bv && j < bi)) { bv = v; bi = j; }
        }
        float wv = simd_max(bv);
        uint  wi = simd_min((bv == wv) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { sh_v[sg] = wv; sh_i[sg] = wi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
            uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
            float fv = simd_max(sv);
            uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
            if (lane == 0u) {
                if (fi != 0xFFFFFFFFu) sh_L[fi] = -INFINITY;
                part_val[row * 1024u + chunk * 16u + k] = fv;
                part_idx[row * 1024u + chunk * 16u + k] = (fi != 0xFFFFFFFFu) ? (lo + fi) : 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9b. Exact Stage-2 Top-16 merge + 7-step Bilinear Candidate Selector Greedy Chain Walk!
// Reads Q8_0 narrow codebooks [96064, 256] (8 block_q8_0 per row) + sel_hidden [7, 256].
// Outputs 7 full-vocab draft token IDs into out_toks[0..6] (and optional debug cand/scores).
// Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
inline uint df2_full_to_narrow(uint full_tok) {
    if (full_tok < DF2_NARROW_BASE) return full_tok;
    if (full_tok >= DF2_NARROW_SPEC_BASE && full_tok < DF2_NARROW_SPEC_BASE + (DF2_NARROW_VOCAB - DF2_NARROW_BASE)) {
        return DF2_NARROW_BASE + (full_tok - DF2_NARROW_SPEC_BASE);
    }
    return 0xFFFFFFFFu;
}
inline uint df2_narrow_to_full(uint narrow_idx) {
    return (narrow_idx < DF2_NARROW_BASE) ? narrow_idx : (DF2_NARROW_SPEC_BASE + (narrow_idx - DF2_NARROW_BASE));
}


//     Exports out_tree[(p * 16 + u * 4 + c) * 2 + {0: full_tok, 1: as_type<uint>(prob)}] (896 bytes total!)
//     Parents at depth p: for p=0, only u=0 (anchor_tok); for p>=1, u in 0..3 are the top-4 narrow tokens
//     produced by the primary parent (u=0) at depth p-1!
//     Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
kernel void df2_selector_tree_extract(
    device const float      *part_val   [[buffer(0)]], // [7, 1024]
    device const uint       *part_idx   [[buffer(1)]], // [7, 1024]
    device const float      *sel_h      [[buffer(2)]], // [7, 256]
    device const block_q8_0 *pred_cb    [[buffer(3)]], // [96064, 8 blocks]
    device const block_q8_0 *succ_cb    [[buffer(4)]], // [96064, 8 blocks]
    device uint             *out_tree   [[buffer(5)]], // [7 * 4 * 4 * 2] = 224 uints
    constant uint           &anchor_tok [[buffer(6)]],
    uint tid                            [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup float cand_val[16];
    threadgroup uint  cand_idx[16];
    threadgroup float score_c[16];
    threadgroup float pred_vec[256];
    threadgroup uint  prev_parents[4];
    threadgroup uint  next_parents[4];

    if (tid == 0u) {
        prev_parents[0] = df2_full_to_narrow(anchor_tok);
        prev_parents[1] = 0xFFFFFFFFu;
        prev_parents[2] = 0xFFFFFFFFu;
        prev_parents[3] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint blk = tid >> 5;
    uint sub = tid & 31u;

    for (uint p = 0u; p < 7u; ++p) {
        device const float *pv = part_val + p * 1024u;
        device const uint  *pi = part_idx + p * 1024u;

        // 1. Exact Top-16 merge over 1024 stage-1 candidates
        for (uint k = 0u; k < 16u; ++k) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            for (uint j = tid; j < 1024u; j += 256u) {
                uint id = pi[j];
                if (id == 0xFFFFFFFFu) continue;
                bool already = false;
                for (uint q = 0u; q < k; ++q) {
                    if (cand_idx[q] == id) { already = true; break; }
                }
                if (!already) {
                    float v = pv[j];
                    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                }
            }
            float wv = simd_max(bv);
            uint  wi = simd_min((bv == wv) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) { sh_v[sg] = wv; sh_i[sg] = wi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float sv = (lane < 8u) ? sh_v[lane] : -INFINITY;
                uint  si = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
                float fv = simd_max(sv);
                uint  fi = simd_min((sv == fv) ? si : 0xFFFFFFFFu);
                if (lane == 0u) {
                    cand_val[k] = fv;
                    cand_idx[k] = fi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Score all 16 candidates conditioned on each parent u in [0..n_par-1]
        uint n_par = (p == 0u) ? 1u : 4u;
        float sh_d = sel_h[p * 256u + tid];
        for (uint u = 0u; u < n_par; ++u) {
            uint p_nar = prev_parents[u];
            if (p_nar != 0xFFFFFFFFu) {
                device const block_q8_0 &pb = pred_cb[p_nar * 8u + blk];
                pred_vec[tid] = float(pb.d) * float(pb.qs[sub]) * sh_d;
            } else {
                pred_vec[tid] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                uint c = pass * 8u + sg;
                uint c_nar = cand_idx[c];
                float edge = 0.0f;
                if (p_nar != 0xFFFFFFFFu && c_nar != 0xFFFFFFFFu) {
                    float acc = 0.0f;
                    device const block_q8_0 *sb_row = succ_cb + c_nar * 8u;
                    #pragma unroll
                    for (uint b = 0u; b < 8u; ++b) {
                        device const block_q8_0 &sb = sb_row[b];
                        acc = fma(pred_vec[b * 32u + lane], float(sb.d) * float(sb.qs[lane]), acc);
                    }
                    edge = simd_sum(acc);
                }
                if (lane == 0u) score_c[c] = cand_val[c] + edge;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Extract exact top-4 candidates & softmax probs over top-16 for parent u!
            if (sg == 0u) {
                float sc = (lane < 16u) ? score_c[lane] : -INFINITY;
                uint  ci = (lane < 16u) ? cand_idx[lane] : 0xFFFFFFFFu;
                float max_sc = simd_max(sc);
                bool  valid_max = isfinite(max_sc);
                float ex = (lane < 16u && valid_max && isfinite(sc)) ? fast::exp(sc - max_sc) : 0.0f;
                float z  = max(simd_sum(ex), 1e-9f);
                float prob = valid_max ? (ex / z) : 0.0f;

                float cur_sc = (lane < 16u && isfinite(sc)) ? sc : -INFINITY;
                uint  cur_ci = (lane < 16u && isfinite(sc)) ? ci : 0xFFFFFFFFu;
                for (uint r = 0u; r < 4u; ++r) {
                    float best_sc = simd_max(cur_sc);
                    bool  ok = isfinite(best_sc);
                    uint  best_ci = ok ? simd_min((cur_sc == best_sc) ? cur_ci : 0xFFFFFFFFu) : 0xFFFFFFFFu;
                    float best_p  = (ok && best_ci != 0xFFFFFFFFu) ? simd_max((cur_ci == best_ci && lane < 16u) ? prob : 0.0f) : 0.0f;
                    if (ok && cur_ci == best_ci) {
                        cur_sc = -INFINITY;
                        cur_ci = 0xFFFFFFFFu;
                    }
                    if (lane == 0u) {
                        uint out_off = ((p * 4u + u) * 4u + r) * 2u;
                        out_tree[out_off + 0u] = (best_ci != 0xFFFFFFFFu) ? df2_narrow_to_full(best_ci) : 0xFFFFFFFFu;
                        out_tree[out_off + 1u] = as_type<uint>(best_p);
                        if (u == 0u) next_parents[r] = best_ci;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 4u) prev_parents[tid] = next_parents[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Split-K GQA-8 + B=8 Shared-KV MMA DFlash2 Attention + FP32 Reducer
// ============================================================================

namespace st_spec {

// 1/sqrt(128) * log2(e) = 0.08838834764831845 * 1.4426950408889634
constexpr constant float kDf2ScaleLog2E = 0.1275174252548358f;
// 136 halves = 272 B = 68 32-bit banks (4-bank stride across 8 rows -> 0-way bank conflict!)
constexpr constant uint  kDf2KvStride   = 136u;


inline void df2_gqa_attn_b8_tk16_sk_fast(
    device const float  *Q_rot,
    device const half   *K_ring,
    device const half   *V_ring,
    device const half   *K_blk,
    device const float  *V_blk,
    device float        *part_o,
    device float2       *part_ml,
    uint                 cache_len,
    uint                 n_splits,
    uint                 hk,
    uint                 sp_id,
    ushort               sg,
    ushort               lane,
    threadgroup half    *shK,
    threadgroup half    *shV,
    threadgroup uchar   *sh_rmask)
{
    uint h = hk * 8u + uint(sg);
    sgmatrix::Lane l = sgmatrix::lane_map(uint(lane));
    uint row_bit = 1u << l.fm;

    uint k_lo0       = (cache_len >= (DF2_RING_SIZE - 1u)) ? (cache_len - (DF2_RING_SIZE - 1u)) : 0u;
    uint n_ctx_total = (cache_len > k_lo0) ? (cache_len - k_lo0) : 0u;
    uint splits      = max(n_splits, 1u);
    uint n_tiles     = (n_ctx_total + 15u) >> 4;
    uint s_lo        = ((n_tiles * sp_id) / splits) << 4;
    uint s_hi        = min(n_ctx_total, ((n_tiles * (sp_id + 1u)) / splits) << 4);
    bool do_tail     = (sp_id == (splits - 1u));

    if (s_lo >= s_hi && !do_tail) {
        if (l.fn == 0u) {
            uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
            part_ml[slot] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    half2 q_hi[16];
    device const float *qr = Q_rot + uint(l.fm) * 2048u + h * 128u + uint(l.fn);
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        q_hi[j] = half2(*(device const float2 *)(qr + 8u * j) * kDf2ScaleLog2E);
    }

    float2 o_reg[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) o_reg[j] = float2(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    threadgroup const half *vr0 = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
    threadgroup const half *vr1 = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);

    // 1. 16-key context tiles (8.5 KiB TG SRAM -> 3 TGs/core, ZERO runtime precision branches!)
    for (uint base = s_lo; base < s_hi; base += 16u) {
        uint cnt = min(16u, s_hi - base);
        uint p0  = k_lo0 + base;
        bool full_unmasked = (cnt == 16u) && (((p0 + (DF2_RING_SIZE - 1u)) - cache_len) >= 7u);

        if (full_unmasked) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk   = pass * 8u + uint(sg);
                uint slot = (p0 + tk) & DF2_RING_MASK;
                uint off  = (slot * 2u + hk) * 128u;
                ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_ring + off))[lane];
                ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane] = ((device const half4 *)(V_ring + off))[lane];
            }
        } else {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint tk = pass * 8u + uint(sg);
                threadgroup half4 *dk = (threadgroup half4 *)(shK + tk * kDf2KvStride);
                threadgroup half4 *dv = (threadgroup half4 *)(shV + tk * kDf2KvStride);
                uchar rm = 0u;
                if (tk < cnt) {
                    uint p = p0 + tk;
                    uint delta = (p + (DF2_RING_SIZE - 1u)) - cache_len;
                    rm = (delta >= 7u) ? uchar(0xFFu) : uchar((1u << (delta + 1u)) - 1u);
                    uint slot = p & DF2_RING_MASK;
                    uint off  = (slot * 2u + hk) * 128u;
                    dk[lane] = ((device const half4 *)(K_ring + off))[lane];
                    dv[lane] = ((device const half4 *)(V_ring + off))[lane];
                } else {
                    dk[lane] = half4(0.0h);
                    dv[lane] = half4(0.0h);
                }
                if (lane == 0u) sh_rmask[tk] = rm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Bk0, Bk1;
            sgmatrix::te(Aq) = q_hi[j];
            simdgroup_load(Bk0, shK + 0u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_load(Bk1, shK + 8u * kDf2KvStride + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
            simdgroup_multiply_accumulate(S1, Aq, Bk1, S1);
        }

        float2 s0 = sgmatrix::te(S0);
        float2 s1 = sgmatrix::te(S1);

        float f0a, f0b, f1a, f1b;
        bool  v0a, v0b, v1a, v1b;
        if (full_unmasked) {
            v0a = v0b = v1a = v1b = true;
            f0a = s0.x; f0b = s0.y; f1a = s1.x; f1b = s1.y;
        } else {
            v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
            v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
            v1a = (sh_rmask[l.fn + 8u] & row_bit) != 0u;
            v1b = (sh_rmask[l.fn + 9u] & row_bit) != 0u;
            f0a = v0a ? s0.x : -INFINITY; f0b = v0b ? s0.y : -INFINITY;
            f1a = v1a ? s1.x : -INFINITY; f1b = v1b ? s1.y : -INFINITY;
        }

        float rmax = max(max(f0a, f0b), max(f1a, f1b));
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float w1a = v1a ? fast::exp2(f1a - tile_max) : 0.0f;
        float w1b = v1b ? fast::exp2(f1b - tile_max) : 0.0f;
        float tsum = (w0a + w0b) + (w1a + w1b);
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0, P1;
        sgmatrix::te(P0) = half2(half(w0a), half(w0b));
        sgmatrix::te(P1) = half2(half(w1a), half(w1b));

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 V0, V1;
            sgmatrix::te(V0) = *(threadgroup const half2 *)(vr0 + 8u * j);
            sgmatrix::te(V1) = *(threadgroup const half2 *)(vr1 + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0, V0, Cj);
            simdgroup_multiply_accumulate(Dj, P1, V1, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }

        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
        if (base + 16u < s_hi || do_tail) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Causal 8-token block tail [K_blk, V_blk] (exact hi+lo precision!)
    if (do_tail) {
        uint tk  = uint(sg);
        uint off = (tk * 2u + hk) * 128u;
        ((threadgroup half4 *)(shK + tk * kDf2KvStride))[lane] = ((device const half4 *)(K_blk + off))[lane];
        float4 vf = ((device const float4 *)(V_blk + off))[lane];
        half4  vh = half4(vf);
        half4  vl = half4(vf - float4(vh));
        ((threadgroup half4 *)(shV + tk * kDf2KvStride))[lane]        = vh;
        ((threadgroup half4 *)(shV + (tk + 8u) * kDf2KvStride))[lane] = vl;
        if (lane == 0u) sh_rmask[tk] = uchar(0xFFu & (~((1u << tk) - 1u)));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Aql, Bk0;
            sgmatrix::te(Aq) = q_hi[j];
            float2 qf = *(device const float2 *)(qr + 8u * j) * kDf2ScaleLog2E;
            sgmatrix::te(Aql) = half2(qf - float2(q_hi[j]));
            simdgroup_load(Bk0, shK + 8u * j, kDf2KvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq,  Bk0, S0);
            simdgroup_multiply_accumulate(S0, Aql, Bk0, S0);
        }
        float2 s0 = sgmatrix::te(S0);
        bool v0a = (sh_rmask[l.fn]      & row_bit) != 0u;
        bool v0b = (sh_rmask[l.fn + 1u] & row_bit) != 0u;
        float f0a = v0a ? s0.x : -INFINITY;
        float f0b = v0b ? s0.y : -INFINITY;

        float rmax = max(f0a, f0b);
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        float tile_max = max(m_max, rmax);

        float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
        float w0a = v0a ? fast::exp2(f0a - tile_max) : 0.0f;
        float w0b = v0b ? fast::exp2(f0b - tile_max) : 0.0f;
        float tsum = w0a + w0b;
        tsum += simd_shuffle_xor(tsum, 1u);
        tsum += simd_shuffle_xor(tsum, 8u);

        if (exp_old != 1.0f) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) o_reg[j] *= exp_old;
        }

        simdgroup_half8x8 P0_hi, P0_lo;
        half p0a_h = half(w0a), p0b_h = half(w0b);
        sgmatrix::te(P0_hi) = half2(p0a_h, p0b_h);
        sgmatrix::te(P0_lo) = half2(half(w0a - float(p0a_h)), half(w0b - float(p0b_h)));

        threadgroup const half *vr_h = shV + (0u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        threadgroup const half *vr_l = shV + (8u + uint(l.fm)) * kDf2KvStride + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Vh, Vl;
            sgmatrix::te(Vh) = *(threadgroup const half2 *)(vr_h + 8u * j);
            sgmatrix::te(Vl) = *(threadgroup const half2 *)(vr_l + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0_hi, Vh, Cj);
            simdgroup_multiply_accumulate(Dj, P0_hi, Vl, Dj);
            simdgroup_multiply_accumulate(Dj, P0_lo, Vh, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }
        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
    }

    uint slot = (sp_id * 16u + h) * 8u + uint(l.fm);
    if (l_sum > 0.0f) {
        device float *po = part_o + slot * 128u + uint(l.fn);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            *(device float2 *)(po + 8u * j) = o_reg[j];
        }
    }
    if (l.fn == 0u) {
        part_ml[slot] = float2(m_max, l_sum);
    }
}

} // namespace st_spec

// ============================================================================

// ============================================================================
// Kernel 1B: Fast Split-K TK=32 GQA-8 + B=8 Shared-KV DFlash2 Attention
// Reuses b_df_logits (2.56 MiB) -> 0 bytes extra RAM!
// Launch: gridTG = (2, n_splits, 1), tg = (256, 1, 1) (recommended n_splits = 16)
// Scratch inside b_df_logits:
//   part_o  @ offset 0:              [n_splits, 16, 8, 128] float  (n_splits * 64 KiB)
//   part_ml @ offset n_splits*65536: [n_splits, 16, 8]      float2 (n_splits * 1 KiB)
// ============================================================================
kernel void df2_gqa_attn_b8_v2_sk(
    device const float *Q_rot   [[buffer(0)]], // [8, 2048]
    device const half  *K_ring  [[buffer(1)]], // [2048, 2, 128]
    device const half  *V_ring  [[buffer(2)]], // [2048, 2, 128]
    device const half  *K_blk   [[buffer(3)]], // [8, 256]
    device const float *V_blk   [[buffer(4)]], // [8, 256]
    device float       *part_o  [[buffer(5)]], // [n_splits, 16, 8, 128]
    device float2      *part_ml [[buffer(6)]], // [n_splits, 16, 8]
    constant uint2     &params  [[buffer(7)]], // (cache_len, n_splits)
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    ushort sg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  shK[16u * st_spec::kDf2KvStride];
    threadgroup half  shV[16u * st_spec::kDf2KvStride];
    threadgroup uchar sh_rmask[16];

    uint hk       = tg_id.x;
    uint sp_id    = tg_id.y;
    uint n_splits = params.y;
    if (hk >= 2u || n_splits == 0u || sp_id >= n_splits) return;

    st_spec::df2_gqa_attn_b8_tk16_sk_fast(
        Q_rot, K_ring, V_ring, K_blk, V_blk, part_o, part_ml,
        params.x, n_splits, hk, sp_id, sg, lane, shK, shV, sh_rmask);
}

// High-precision Split-K TK=16 variant (~1e-7 parity across all cache_len!)

// ============================================================================
// Kernel 1C: SIMD-Parallel FP32 Split-K Reducer for coalesced [sp, h, bi, 128] part_o
// Zero register array! Computes g_max, all split exp2 weights, and l_tot in 1 SIMD wave!
// Launch: gridTG = (16, 8, 1), tg = (32, 1, 1)
// ============================================================================
kernel void df2_gqa_attn_b8_v2_sk_red(
    device const float  *part_o   [[buffer(0)]], // [n_splits, 16, 8, 128]
    device const float2 *part_ml  [[buffer(1)]], // [n_splits, 16, 8]
    device float        *out      [[buffer(2)]], // [8, 2048]
    constant uint       &n_splits [[buffer(3)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint h  = tg_id.x; // 0..15
    uint bi = tg_id.y; // 0..7
    if (h >= 16u || bi >= 8u || n_splits == 0u) return;

    uint hb = h * 8u + bi;
    if (n_splits <= 32u) {
        float2 ml = (uint(lane) < n_splits) ? part_ml[uint(lane) * 128u + hb] : float2(-INFINITY, 0.0f);
        float g_max = simd_max((ml.y > 0.0f) ? ml.x : -INFINITY);
        float sc    = (ml.y > 0.0f) ? fast::exp2(ml.x - g_max) : 0.0f;
        float l_tot = simd_sum(ml.y * sc);

        float4 o_tot = float4(0.0f);
        for (uint sp = 0u; sp < n_splits; ++sp) {
            float s = simd_broadcast(sc, ushort(sp));
            if (s > 0.0f) {
                float4 pv = ((device const float4 *)(part_o + (sp * 128u + hb) * 128u))[lane];
                o_tot = fma(float4(s), pv, o_tot);
            }
        }
        float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        ((device float4 *)(out + bi * 2048u + h * 128u))[lane] = o_tot * inv;
        return;
    }

    float g_max = -INFINITY;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float2 ml = part_ml[sp * 128u + hb];
        if (ml.y > 0.0f) g_max = max(g_max, ml.x);
    }
    float4 o_tot = float4(0.0f);
    float  l_tot = 0.0f;
    for (uint sp = 0u; sp < n_splits; ++sp) {
        float2 ml = part_ml[sp * 128u + hb];
        if (ml.y > 0.0f) {
            float sc = fast::exp2(ml.x - g_max);
            float4 pv = ((device const float4 *)(part_o + (sp * 128u + hb) * 128u))[lane];
            o_tot = fma(float4(sc), pv, o_tot);
            l_tot = fma(ml.y, sc, l_tot);
        }
    }
    float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    ((device float4 *)(out + bi * 2048u + h * 128u))[lane] = o_tot * inv;
}
