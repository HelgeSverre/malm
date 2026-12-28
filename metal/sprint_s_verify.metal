// sprint_s_verify.metal — Sprint S Long-Context Speculative Verify Sparse Attention Kernels
// Designed to be #include'd at the bottom of metal/kernels.metal (reuses QsaPartial,
// qsa_gqa8_store, sigmoid_f, MalmTreeMeta, and sgmatrix::* with zero duplicate symbols).
//
// Kernels:
//   A. Upgraded GQA-8 Shared-KV + Split-K Branching Tree Sparse Attention (FP16 & Q8_0 KV):
//      - qsa_attn_tree_sparse_gqa8        (FP16 KV, single-pass, gridTG=(2, B, 1),        tg=256)
//      - qsa_attn_tree_sparse_gqa8_sk     (FP16 KV, Split-K,     gridTG=(2, B, n_splits), tg=256)
//      - qsa_attn_tree_sparse_gqa8_q8     (Q8_0 KV, single-pass, gridTG=(2, B, 1),        tg=256)
//      - qsa_attn_tree_sparse_gqa8_sk_q8  (Q8_0 KV, Split-K,     gridTG=(2, B, n_splits), tg=256)
//      All _sk variants write directly into part_o/part_ml for existing qsa_attn_splitk_reduce!
//
//   B. Zero-Spill D-Split Apple8 MMA Multi-Row Shared-KV Speculative Verify (B=1..8 in ONE KV pass!):
//      - qsa_indexer_union_topk512_verify         (GPU union builder: per-row sel_pos -> union_pos + union_mask, <=64K ctx)
//      - qsa_attn_sparse_gqa8_verify_shared       (FP16 KV, single-pass, gridTG=(2, 1, 1),        tg=512)
//      - qsa_attn_sparse_gqa8_verify_shared_sk    (FP16 KV, Split-K,     gridTG=(2, 1, n_splits), tg=512)
//      - qsa_attn_sparse_gqa8_verify_shared_q8    (Q8_0 KV, single-pass, gridTG=(2, 1, 1),        tg=512)
//      - qsa_attn_sparse_gqa8_verify_shared_sk_q8 (Q8_0 KV, Split-K,     gridTG=(2, 1, n_splits), tg=512)
//      1 TG = 16 SIMDgroups (8 Q heads x 2 D-halves of 128 dims) -> 16 half2 q_reg + 16 float2 o_reg (ZERO register spill!)
//      Reads shared KV ONCE across all 8 Q heads AND all B<=8 rows (up to 64x KV reuse, 4x-8x less KV DRAM traffic!).
//      Supports BOTH:
//        - Anchor / shared Top-512 mode (flags & 1 == 0): all B rows attend to shared_pos (< pos0)
//        - Exact per-row union mode     (flags & 1 == 1): each shared_pos entry carries an 8-bit row bitmask
//        - Causal tail [pos0..pos0+B-1] (flags & 2 == 0) OR explicit tree anc_mask tail (flags & 2 == 2)

struct MalmSharedVerifyParams {
    uint B;             // speculative batch size (1..8)
    uint pos0;          // prefix length; shared_pos entries >= pos0 are skipped, tail lives at [pos0 .. pos0 + B - 1]
    uint n_splits;      // 1 for single-pass, >= 1 for Split-K (recommended: 16 on M2 Max -> 32 TGs, 1 full wave!)
    uint flags;         // bit 0: use per-token shared_mask[idx] (exact union); bit 1: use tail_mask[8] (tree anc_mask); bit 2: tail already in shared_pos/mask (exact causal)
    uint tail_mask[8];  // per-row bitmask over j in [0..B-1] (used when flags & 2)
};

namespace ssv {

constexpr constant float kScaleLog2E = 0.0625f * 1.4426950408889634f;
constexpr constant uint  kKvStride   = 264u; // 264 halves = 132 banks (4-bank row offset -> 0-way bank conflict!)

// -----------------------------------------------------------------------------
// Helper A: Branchless GQA-8 Shared-KV Tree Sparse Partial Attention (FP16 or Q8_0 KV)
//   - 1 TG = 256 threads (8 SIMDgroups = all 8 Q heads of KV head hk)
//   - Attends to { sp[idx] : begin <= idx < end, sp[idx] < tm.pos0 }
//     plus (when include_tree == true) { tm.pos0 + j : 0 <= j < tm.B, (tm.anc_mask[bi] >> j) & 1u }
//   - Branchless inner unrolled FP32 dot + FP32 V accumulation (~1e-7 parity vs qsa_attn_tree_sparse!).
// -----------------------------------------------------------------------------
inline void tree_tile_8tok_f32(
    float4 q0, float4 q1,
    thread float4 &o0, thread float4 &o1,
    thread float &m_max, thread float &l_sum,
    uint vmask, uint l2,
    threadgroup const half4 (&shK)[8][64],
    threadgroup const half4 (&shV)[8][64])
{
    if (vmask == 0u) return;
    float sc[8];
    float tile_max = m_max;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float s = simd_sum(dot(q0, float4(shK[k][l2])) + dot(q1, float4(shK[k][l2 + 1u])));
        if (((vmask >> k) & 1u) == 0u) s = -INFINITY;
        sc[k] = s;
        tile_max = max(tile_max, s);
    }
    float exp_old = (l_sum > 0.0f) ? fast::exp2(m_max - tile_max) : 0.0f;
    l_sum *= exp_old;
    o0 *= exp_old;
    o1 *= exp_old;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float w = (((vmask >> k) & 1u) != 0u) ? fast::exp2(sc[k] - tile_max) : 0.0f;
        l_sum = max(l_sum, l_sum + w);
        o0 = fma(float4(w), float4(shV[k][l2]),      o0);
        o1 = fma(float4(w), float4(shV[k][l2 + 1u]), o1);
    }
    m_max = tile_max;
}

template <bool IsQ8>
inline QsaPartial tree_sparse_gqa8_partial(
    device const float4 *qp,
    device const half   *K_f16,
    device const half   *V_f16,
    device const char   *K_q8,
    device const char   *V_q8,
    device const half   *K_sc,
    device const half   *V_sc,
    device const uint   *sp,
    uint begin,
    uint end,
    uint bi,
    uint hk,
    uint sg,
    uint lane,
    bool include_tree,
    constant MalmTreeMeta &tm,
    threadgroup half4 (&shK)[8][64],
    threadgroup half4 (&shV)[8][64],
    threadgroup uchar (&sh_valid)[8])
{
    float4 q0 = qp[0] * kScaleLog2E;
    float4 q1 = qp[1] * kScaleLog2E;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    uint l2  = lane * 2u;
    uint blk = lane >> 2;

    // 1. Selected prefix tokens strictly < tm.pos0 in tiles of 8 (2 barriers/tile, zero atomics!)
    for (uint base = begin; base < end; base += 8u) {
        uint cnt = min(8u, end - base);
        bool ok = false;
        uint t = 0u;
        if (sg < cnt) {
            t = sp[base + sg];
            ok = (t < tm.pos0);
        }
        if (ok) {
            uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
            if (IsQ8) {
                uint sc_off = (t * 2u + hk) * 8u + blk;
                device const char4 *kt = (device const char4 *)(K_q8 + kv_off);
                device const char4 *vt = (device const char4 *)(V_q8 + kv_off);
                half ks = K_sc[sc_off];
                half vs = V_sc[sc_off];
                shK[sg][l2]      = half4(kt[0]) * ks;
                shK[sg][l2 + 1u] = half4(kt[1]) * ks;
                shV[sg][l2]      = half4(vt[0]) * vs;
                shV[sg][l2 + 1u] = half4(vt[1]) * vs;
            } else {
                device const half4 *kt = (device const half4 *)(K_f16 + kv_off);
                device const half4 *vt = (device const half4 *)(V_f16 + kv_off);
                shK[sg][l2]      = kt[0];
                shK[sg][l2 + 1u] = kt[1];
                shV[sg][l2]      = vt[0];
                shV[sg][l2 + 1u] = vt[1];
            }
        } else {
            shK[sg][l2] = shK[sg][l2 + 1u] = half4(0.0h);
            shV[sg][l2] = shV[sg][l2 + 1u] = half4(0.0h);
        }
        if (lane == 0u) sh_valid[sg] = ok ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint vmask = (uint(sh_valid[0]) << 0u) | (uint(sh_valid[1]) << 1u) |
                     (uint(sh_valid[2]) << 2u) | (uint(sh_valid[3]) << 3u) |
                     (uint(sh_valid[4]) << 4u) | (uint(sh_valid[5]) << 5u) |
                     (uint(sh_valid[6]) << 6u) | (uint(sh_valid[7]) << 7u);
        tree_tile_8tok_f32(q0, q1, o0, o1, m_max, l_sum, vmask, l2, shK, shV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Tree ancestor nodes j in [0 .. tm.B - 1] (single 8-token tile since tm.B <= 8)
    if (include_tree) {
        uint mask = tm.anc_mask[bi] & ((1u << tm.B) - 1u);
        bool ok = (sg < tm.B) && (((mask >> sg) & 1u) != 0u);
        if (ok) {
            uint t = tm.pos0 + sg;
            uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
            if (IsQ8) {
                uint sc_off = (t * 2u + hk) * 8u + blk;
                device const char4 *kt = (device const char4 *)(K_q8 + kv_off);
                device const char4 *vt = (device const char4 *)(V_q8 + kv_off);
                half ks = K_sc[sc_off];
                half vs = V_sc[sc_off];
                shK[sg][l2]      = half4(kt[0]) * ks;
                shK[sg][l2 + 1u] = half4(kt[1]) * ks;
                shV[sg][l2]      = half4(vt[0]) * vs;
                shV[sg][l2 + 1u] = half4(vt[1]) * vs;
            } else {
                device const half4 *kt = (device const half4 *)(K_f16 + kv_off);
                device const half4 *vt = (device const half4 *)(V_f16 + kv_off);
                shK[sg][l2]      = kt[0];
                shK[sg][l2 + 1u] = kt[1];
                shV[sg][l2]      = vt[0];
                shV[sg][l2 + 1u] = vt[1];
            }
        } else {
            shK[sg][l2] = shK[sg][l2 + 1u] = half4(0.0h);
            shV[sg][l2] = shV[sg][l2 + 1u] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        tree_tile_8tok_f32(q0, q1, o0, o1, m_max, l_sum, mask, l2, shK, shV);
    }

    return { o0, o1, m_max, l_sum };
}

// -----------------------------------------------------------------------------
// Helper B: Zero-Spill 2-Way D-Split Apple8 MMA Multi-Row Shared-KV FlashAttention-2
//   - 1 TG = 512 threads (16 SIMDgroups = 8 Q heads x 2 D-halves of 128 dims!)
//   - Only 16 half2 q_reg + 16 float2 o_reg per lane -> ZERO register spill, maxThreads = 512!
//   - 16-token tiles (TK = 16): 16 SGs cooperatively load 16 KV tokens ONCE for ALL 8 Q heads x B<=8 rows!
//   - Separate shK[16*264] + shV[16*264] + shS[8][2][128] + sh_rmask[16] = 25,104 B (<= 32 KiB).
//   - 3 barriers per 16 tokens; 1 combined 16-token softmax rescale per tile!
// -----------------------------------------------------------------------------
template <bool IsQ8>
inline void load_kv_token_16(
    uint t,
    uint hk,
    uint sg,
    uint lane,
    bool valid,
    device const half *K_f16,
    device const half *V_f16,
    device const char *K_q8,
    device const char *V_q8,
    device const half *K_sc,
    device const half *V_sc,
    threadgroup half  *shK,
    threadgroup half  *shV)
{
    threadgroup half4 *dk = (threadgroup half4 *)(shK + sg * kKvStride + lane * 8u);
    threadgroup half4 *dv = (threadgroup half4 *)(shV + sg * kKvStride + lane * 8u);
    if (valid) {
        uint kv_off = (t * 2u + hk) * 256u + lane * 8u;
        if (IsQ8) {
            uint sc_off = (t * 2u + hk) * 8u + (lane >> 2);
            device const char4 *kt = (device const char4 *)(K_q8 + kv_off);
            device const char4 *vt = (device const char4 *)(V_q8 + kv_off);
            half ks = K_sc[sc_off];
            half vs = V_sc[sc_off];
            dk[0] = half4(kt[0]) * ks;
            dk[1] = half4(kt[1]) * ks;
            dv[0] = half4(vt[0]) * vs;
            dv[1] = half4(vt[1]) * vs;
        } else {
            device const half4 *kt = (device const half4 *)(K_f16 + kv_off);
            device const half4 *vt = (device const half4 *)(V_f16 + kv_off);
            dk[0] = kt[0];
            dk[1] = kt[1];
            dv[0] = vt[0];
            dv[1] = vt[1];
        }
    } else {
        dk[0] = half4(0.0h);
        dk[1] = half4(0.0h);
        dv[0] = half4(0.0h);
        dv[1] = half4(0.0h);
    }
}

template <bool IsQ8, bool IsSplitK>
inline void verify_shared_dsplit_body(
    device const float  *Q_rot,
    device const float  *G_attn,
    device const half   *K_f16,
    device const half   *V_f16,
    device const char   *K_q8,
    device const char   *V_q8,
    device const half   *K_sc,
    device const half   *V_sc,
    device const uint   *shared_pos,
    device const uint   *shared_len,
    device const uchar  *shared_mask,
    device float        *out_or_part_o,
    device float2       *part_ml,
    constant MalmSharedVerifyParams &params,
    uint hk,
    uint sp_id,
    uint sg,
    uint lane,
    threadgroup half  *shK,
    threadgroup half  *shV,
    threadgroup float (&shS)[8][2][128],
    threadgroup uchar *sh_rmask)
{
    uint B = params.B;
    if (B == 0u || B > 8u) return;
    uint h_loc  = sg & 7u;
    uint d_half = sg >> 3; // 0 = dims 0..127, 1 = dims 128..255
    uint h      = hk * 8u + h_loc;
    uint d_off  = d_half * 128u;
    uint other  = d_half ^ 1u;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint row_bit       = 1u << l.fm;
    uint all_rows_mask = (1u << B) - 1u;
    bool use_union_mask     = (params.flags & 1u) != 0u;
    bool use_tree_tail      = (params.flags & 2u) != 0u;
    bool tail_in_shared     = (params.flags & 4u) != 0u;
    uint s_idx = l.fm * 8u + l.fn;

    // Load 128-dim half of Q[l.fm, h, d_off..d_off+127] * kScaleLog2E into 16 half2 registers
    half2 q_reg[16];
    if (l.fm < B) {
        device const float *qr = Q_rot + l.fm * 4096u + h * 256u + d_off + l.fn;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            q_reg[j] = half2(*(device const float2 *)(qr + 8u * j) * kScaleLog2E);
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) q_reg[j] = half2(0.0h);
    }

    float2 o_reg[16];
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) o_reg[j] = float2(0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    uint n_shared = shared_len[0];
    uint n_splits = IsSplitK ? max(params.n_splits, 1u) : 1u;
    uint n_tiles  = (n_shared + 15u) >> 4;
    uint s_lo     = IsSplitK ? (((n_tiles * sp_id) / n_splits) << 4) : 0u;
    uint s_hi     = IsSplitK ? min(n_shared, ((n_tiles * (sp_id + 1u)) / n_splits) << 4) : n_shared;

    // 1. Shared prefix tokens (< params.pos0), 16 tokens per tile (3 barriers / 16 tokens!)
    for (uint base = s_lo; base < s_hi; base += 16u) {
        uint cnt = min(16u, s_hi - base);
        uint t = 0u;
        uchar rm = 0u;
        if (sg < cnt) {
            t = shared_pos[base + sg];
            if (tail_in_shared || t < params.pos0) {
                rm = use_union_mask ? (shared_mask[base + sg] & uchar(all_rows_mask))
                                    : uchar(all_rows_mask);
            }
        }
        load_kv_token_16<IsQ8>(t, hk, sg, lane, rm != 0u,
                               K_f16, V_f16, K_q8, V_q8, K_sc, V_sc, shK, shV);
        if (lane == 0u) sh_rmask[sg] = rm;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Partial Q @ K^T for both 8-token halves (tokens 0..7 and 8..15)
        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Bk0, Bk1;
            sgmatrix::te(Aq) = q_reg[j];
            simdgroup_load(Bk0, shK + 0u * kKvStride + d_off + 8u * j, kKvStride, ulong2(0u, 0u), true);
            simdgroup_load(Bk1, shK + 8u * kKvStride + d_off + 8u * j, kKvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
            simdgroup_multiply_accumulate(S1, Aq, Bk1, S1);
        }
        float2 s0 = sgmatrix::te(S0);
        float2 s1 = sgmatrix::te(S1);
        shS[h_loc][d_half][s_idx]       = s0.x;
        shS[h_loc][d_half][s_idx + 1u]  = s0.y;
        shS[h_loc][d_half][64u + s_idx] = s1.x;
        shS[h_loc][d_half][65u + s_idx] = s1.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        s0.x += shS[h_loc][other][s_idx];
        s0.y += shS[h_loc][other][s_idx + 1u];
        s1.x += shS[h_loc][other][64u + s_idx];
        s1.y += shS[h_loc][other][65u + s_idx];

        // Combined 16-token per-row masked softmax (NaN-free even if all 16 tokens are masked out!)
        bool v0a = (sh_rmask[l.fn]       & row_bit) != 0u;
        bool v0b = (sh_rmask[l.fn + 1u]  & row_bit) != 0u;
        bool v1a = (sh_rmask[l.fn + 8u]  & row_bit) != 0u;
        bool v1b = (sh_rmask[l.fn + 9u]  & row_bit) != 0u;
        float f0a = v0a ? s0.x : -INFINITY;
        float f0b = v0b ? s0.y : -INFINITY;
        float f1a = v1a ? s1.x : -INFINITY;
        float f1b = v1b ? s1.y : -INFINITY;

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

        // O += P0 @ V0 + P1 @ V1 (0-way bank-conflict direct half2 loads!)
        simdgroup_half8x8 P0, P1;
        sgmatrix::te(P0) = half2(half(w0a), half(w0b));
        sgmatrix::te(P1) = half2(half(w1a), half(w1b));
        threadgroup const half *vr0 = shV + (0u + l.fm) * kKvStride + d_off + l.fn;
        threadgroup const half *vr1 = shV + (8u + l.fm) * kKvStride + d_off + l.fn;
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Newly appended speculative tail [pos0 .. pos0 + B - 1] (single 8-token tile!)
    //    In Split-K mode, only the last split includes the tail tile.
    //    Skipped when tail_in_shared (flags & 4) because exact causal union already covers [pos0..pos0+B-1].
    if (!tail_in_shared && (!IsSplitK || sp_id == (n_splits - 1u))) {
        uchar rm = 0u;
        if (sg < B) {
            if (use_tree_tail) {
                uint m = 0u;
                for (uint bi = 0u; bi < B; ++bi) {
                    if ((params.tail_mask[bi] >> sg) & 1u) m |= (1u << bi);
                }
                rm = uchar(m);
            } else {
                rm = uchar(all_rows_mask & (~((1u << sg) - 1u)));
            }
        }
        if (sg < 8u) {
            load_kv_token_16<IsQ8>(params.pos0 + sg, hk, sg, lane, rm != 0u,
                                   K_f16, V_f16, K_q8, V_q8, K_sc, V_sc, shK, shV);
            if (lane == 0u) sh_rmask[sg] = rm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Aq, Bk0;
            sgmatrix::te(Aq) = q_reg[j];
            simdgroup_load(Bk0, shK + d_off + 8u * j, kKvStride, ulong2(0u, 0u), true);
            simdgroup_multiply_accumulate(S0, Aq, Bk0, S0);
        }
        float2 s0 = sgmatrix::te(S0);
        shS[h_loc][d_half][s_idx]      = s0.x;
        shS[h_loc][d_half][s_idx + 1u] = s0.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        s0.x += shS[h_loc][other][s_idx];
        s0.y += shS[h_loc][other][s_idx + 1u];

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
        half p0a_hi = half(w0a), p0b_hi = half(w0b);
        half p0a_lo = half(w0a - float(p0a_hi)), p0b_lo = half(w0b - float(p0b_hi));
        sgmatrix::te(P0_hi) = half2(p0a_hi, p0b_hi);
        sgmatrix::te(P0_lo) = half2(p0a_lo, p0b_lo);
        threadgroup const half *vr0 = shV + l.fm * kKvStride + d_off + l.fn;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 V0;
            sgmatrix::te(V0) = *(threadgroup const half2 *)(vr0 + 8u * j);
            simdgroup_float8x8 Cj, Dj;
            sgmatrix::te(Cj) = o_reg[j];
            simdgroup_multiply_accumulate(Dj, P0_hi, V0, Cj);
            simdgroup_multiply_accumulate(Dj, P0_lo, V0, Dj);
            o_reg[j] = sgmatrix::te(Dj);
        }
        l_sum = l_sum * exp_old + tsum;
        m_max = tile_max;
    }

    // 3. Epilogue: write Split-K partials OR gated final output
    if (l.fm < B) {
        if (IsSplitK) {
            uint slot = (l.fm * n_splits + sp_id) * 16u + h;
            device float *po = out_or_part_o + slot * 256u + d_off + l.fn;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                *(device float2 *)(po + 8u * j) = o_reg[j];
            }
            if (d_half == 0u && l.fn == 0u) part_ml[slot] = float2(m_max, l_sum);
        } else {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            uint head_off = l.fm * 4096u + h * 256u + d_off + l.fn;
            device const float *gp = G_attn + head_off;
            device float       *op = out_or_part_o + head_off;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                float2 gv = *(device const float2 *)(gp + 8u * j);
                float2 sgv = float2(sigmoid_f(gv.x), sigmoid_f(gv.y));
                *(device float2 *)(op + 8u * j) = (o_reg[j] * inv_l) * sgv;
            }
        }
    }
}

} // namespace ssv

// =============================================================================
// 1. Upgraded GQA-8 Shared-KV + Split-K Branching Tree Sparse Attention
// =============================================================================

// 1A. FP16 KV Single-Pass Tree Sparse Attention (GQA-8 shared KV)
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_tree_sparse_gqa8(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const half     *K_cache [[buffer(2)]],
    device const half     *V_cache [[buffer(3)]],
    device const uint     *sel_pos [[buffer(4)]], // [B, 2056]
    device const uint     *sel_len [[buffer(5)]], // [B]
    device float          *out     [[buffer(6)]],
    constant MalmTreeMeta &tm      [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    threadgroup uchar sh_valid[8];

    uint hk = tg_id.x;
    uint bi = tg_id.y;
    if (bi >= tm.B) return;
    uint h = hk * 8u + sg;
    uint n_sel = sel_len[bi];
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;

    QsaPartial p = ssv::tree_sparse_gqa8_partial<false>(
        qp, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        sp, 0u, n_sel, bi, hk, sg, lane, true, tm, shK, shV, sh_valid);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// 1B. FP16 KV Split-K Tree Sparse Attention (GQA-8 shared KV -> qsa_attn_splitk_reduce)
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_tree_sparse_gqa8_sk(
    device const float    *Q_rot    [[buffer(0)]],
    device const half     *K_cache  [[buffer(1)]],
    device const half     *V_cache  [[buffer(2)]],
    device const uint     *sel_pos  [[buffer(3)]], // [B, 2056]
    device const uint     *sel_len  [[buffer(4)]], // [B]
    device float          *part_o   [[buffer(5)]], // [B, n_splits, 16, 256]
    device float2         *part_ml  [[buffer(6)]], // [B, n_splits, 16]
    constant MalmTreeMeta &tm       [[buffer(7)]],
    constant uint         &n_splits [[buffer(8)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    threadgroup uchar sh_valid[8];

    uint hk    = tg_id.x;
    uint bi    = tg_id.y;
    uint sp_id = tg_id.z;
    if (bi >= tm.B || n_splits == 0u || sp_id >= n_splits) return;
    uint h       = hk * 8u + sg;
    uint n_sel   = sel_len[bi];
    uint n_tiles = (n_sel + 7u) >> 3;
    uint s_lo    = ((n_tiles * sp_id) / n_splits) << 3;
    uint s_hi    = min(n_sel, ((n_tiles * (sp_id + 1u)) / n_splits) << 3);
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;

    QsaPartial p = ssv::tree_sparse_gqa8_partial<false>(
        qp, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        sp, s_lo, s_hi, bi, hk, sg, lane, (sp_id == n_splits - 1u), tm, shK, shV, sh_valid);

    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo;
    po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// 1C. Q8_0 KV Single-Pass Tree Sparse Attention (GQA-8 shared KV)
// Launch: gridTG = (2, B, 1), tg = (256, 1, 1)
kernel void qsa_attn_tree_sparse_gqa8_q8(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const char     *K_q     [[buffer(2)]],
    device const char     *V_q     [[buffer(3)]],
    device const half     *K_sc    [[buffer(4)]],
    device const half     *V_sc    [[buffer(5)]],
    device const uint     *sel_pos [[buffer(6)]], // [B, 2056]
    device const uint     *sel_len [[buffer(7)]], // [B]
    device float          *out     [[buffer(8)]],
    constant MalmTreeMeta &tm      [[buffer(9)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    threadgroup uchar sh_valid[8];

    uint hk = tg_id.x;
    uint bi = tg_id.y;
    if (bi >= tm.B) return;
    uint h = hk * 8u + sg;
    uint n_sel = sel_len[bi];
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;

    QsaPartial p = ssv::tree_sparse_gqa8_partial<true>(
        qp, nullptr, nullptr, K_q, V_q, K_sc, V_sc,
        sp, 0u, n_sel, bi, hk, sg, lane, true, tm, shK, shV, sh_valid);
    qsa_gqa8_store(p, G_attn, out, head_off);
}

// 1D. Q8_0 KV Split-K Tree Sparse Attention (GQA-8 shared KV -> qsa_attn_splitk_reduce)
// Launch: gridTG = (2, B, n_splits), tg = (256, 1, 1)
kernel void qsa_attn_tree_sparse_gqa8_sk_q8(
    device const float    *Q_rot    [[buffer(0)]],
    device const char     *K_q      [[buffer(1)]],
    device const char     *V_q      [[buffer(2)]],
    device const half     *K_sc     [[buffer(3)]],
    device const half     *V_sc     [[buffer(4)]],
    device const uint     *sel_pos  [[buffer(5)]], // [B, 2056]
    device const uint     *sel_len  [[buffer(6)]], // [B]
    device float          *part_o   [[buffer(7)]], // [B, n_splits, 16, 256]
    device float2         *part_ml  [[buffer(8)]], // [B, n_splits, 16]
    constant MalmTreeMeta &tm       [[buffer(9)]],
    constant uint         &n_splits [[buffer(10)]],
    uint3 tg_id                     [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    threadgroup half4 shK[8][64];
    threadgroup half4 shV[8][64];
    threadgroup uchar sh_valid[8];

    uint hk    = tg_id.x;
    uint bi    = tg_id.y;
    uint sp_id = tg_id.z;
    if (bi >= tm.B || n_splits == 0u || sp_id >= n_splits) return;
    uint h       = hk * 8u + sg;
    uint n_sel   = sel_len[bi];
    uint n_tiles = (n_sel + 7u) >> 3;
    uint s_lo    = ((n_tiles * sp_id) / n_splits) << 3;
    uint s_hi    = min(n_sel, ((n_tiles * (sp_id + 1u)) / n_splits) << 3);
    uint head_off = bi * 4096u + h * 256u + lane * 8u;
    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    device const uint   *sp = sel_pos + bi * 2056u;

    QsaPartial p = ssv::tree_sparse_gqa8_partial<true>(
        qp, nullptr, nullptr, K_q, V_q, K_sc, V_sc,
        sp, s_lo, s_hi, bi, hk, sg, lane, (sp_id == n_splits - 1u), tm, shK, shV, sh_valid);

    uint slot = (bi * n_splits + sp_id) * 16u + h;
    device float4 *po = (device float4 *)(part_o + slot * 256u + lane * 8u);
    po[0] = p.lo;
    po[1] = p.hi;
    if (lane == 0u) part_ml[slot] = float2(p.max_log2, p.sum);
}

// =============================================================================
// 2. GPU Union Builder for Exact Per-Row Top-512 Shared-KV Verify (<= 64K ctx)
//    Merges B <= 8 rows' sel_pos[bi, 0..sel_len[bi]-1] (< pos0) into strictly
//    ascending union_pos[0..union_len-1] + 8-bit row bitmask union_mask[] in ~3-5 us!
//    Launch: gridTG = (1, 1, 1), tg = (256, 1, 1)
// =============================================================================
kernel void qsa_indexer_union_topk512_verify(
    device const uint  *sel_pos    [[buffer(0)]], // [B, 2056]
    device const uint  *sel_len    [[buffer(1)]], // [B]
    device uint        *union_pos  [[buffer(2)]], // [<= B * 2056]
    device uchar       *union_mask [[buffer(3)]], // [<= B * 2056]
    device uint        *union_len  [[buffer(4)]], // [1]
    constant uint4     &params     [[buffer(5)]], // (B, pos0, 0, 0)
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint blk_mask[4096]; // 16 KiB: 16,384 4-token blocks = 65,536 tokens!
    threadgroup atomic_uint tail_rmask[12]; // up to 3 unpooled prefix tokens + B<=8 speculative tokens
    threadgroup uint sg_tot[8];
    threadgroup uint sh_total_blks;

    uint B = min(params.x, 8u);
    uint pos0 = params.y;
    uint include_spec_tail = params.z;
    uint n_full_blks  = min(pos0 >> 2, 16384u);
    uint pos0_blk_end = n_full_blks << 2;
    uint tail_limit   = include_spec_tail ? (pos0 + B) : pos0;
    uint n_words      = (n_full_blks + 3u) >> 2;

    for (uint w = tid; w < n_words; w += 256u) {
        atomic_store_explicit(&blk_mask[w], 0u, memory_order_relaxed);
    }
    if (tid < 12u) {
        atomic_store_explicit(&tail_rmask[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = 0u; bi < B; ++bi) {
        uint n_sel = sel_len[bi];
        device const uint *sp = sel_pos + bi * 2056u;
        uint row_bit = 1u << bi;
        for (uint idx = tid; idx < n_sel; idx += 256u) {
            uint t = sp[idx];
            if (t < pos0_blk_end) {
                if ((t & 3u) == 0u) {
                    uint blk = t >> 2;
                    atomic_fetch_or_explicit(&blk_mask[blk >> 2], row_bit << ((blk & 3u) * 8u), memory_order_relaxed);
                }
            } else if (t < tail_limit && (t - pos0_blk_end) < 12u) {
                atomic_fetch_or_explicit(&tail_rmask[t - pos0_blk_end], row_bit, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_blk_base = 0u;
    for (uint w0 = 0u; w0 < n_words; w0 += 256u) {
        uint w_idx = w0 + tid;
        uint w = (w_idx < n_words) ? atomic_load_explicit(&blk_mask[w_idx], memory_order_relaxed) : 0u;
        uint b0 = (w >>  0) & 0xFFu;
        uint b1 = (w >>  8) & 0xFFu;
        uint b2 = (w >> 16) & 0xFFu;
        uint b3 = (w >> 24) & 0xFFu;
        uint cnt = uint(b0 != 0u) + uint(b1 != 0u) + uint(b2 != 0u) + uint(b3 != 0u);

        uint sg_inc = simd_prefix_inclusive_sum(cnt);
        if (lane == 31u) sg_tot[sg] = sg_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            uint v = sg_tot[lane];
            sg_tot[lane] = simd_prefix_exclusive_sum(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_off = out_blk_base + (sg_inc - cnt) + sg_tot[sg];
        if (tid == 255u) sh_total_blks = out_blk_base + sg_inc + sg_tot[7];

        if (w != 0u) {
            uint blk_base = w_idx << 2;
            if (b0 != 0u) {
                uint p0 = (blk_base + 0u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b0 * 0x01010101u;
                my_off++;
            }
            if (b1 != 0u) {
                uint p0 = (blk_base + 1u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b1 * 0x01010101u;
                my_off++;
            }
            if (b2 != 0u) {
                uint p0 = (blk_base + 2u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b2 * 0x01010101u;
                my_off++;
            }
            if (b3 != 0u) {
                uint p0 = (blk_base + 3u) << 2;
                ((device uint4 *)(union_pos + my_off * 4u))[0] = uint4(p0, p0 + 1u, p0 + 2u, p0 + 3u);
                ((device uint  *)(union_mask + my_off * 4u))[0] = b3 * 0x01010101u;
                my_off++;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_blk_base = sh_total_blks;
    }

    if (tid == 0u) {
        uint out_tok = out_blk_base * 4u;
        uint n_ptail = (tail_limit > pos0_blk_end) ? min(tail_limit - pos0_blk_end, 12u) : 0u;
        for (uint k = 0u; k < n_ptail; ++k) {
            uint rm = atomic_load_explicit(&tail_rmask[k], memory_order_relaxed);
            if (rm != 0u) {
                union_pos[out_tok]  = pos0_blk_end + k;
                union_mask[out_tok] = uchar(rm);
                out_tok++;
            }
        }
        union_len[0] = out_tok;
    }
}

// =============================================================================
// 3. Zero-Spill D-Split MMA Shared-KV Multi-Row Speculative Verify (B = 1..8)
// =============================================================================

// 3A. FP16 KV Single-Pass Multi-Row Shared-KV Verify
// Launch: gridTG = (2, 1, 1), tg = (512, 1, 1)
kernel void qsa_attn_sparse_gqa8_verify_shared(
    device const float              *Q_rot       [[buffer(0)]],
    device const float              *G_attn      [[buffer(1)]],
    device const half               *K_cache     [[buffer(2)]],
    device const half               *V_cache     [[buffer(3)]],
    device const uint               *shared_pos  [[buffer(4)]],
    device const uint               *shared_len  [[buffer(5)]],
    device const uchar              *shared_mask [[buffer(6)]], // read only if params.flags & 1
    device float                    *out         [[buffer(7)]],
    constant MalmSharedVerifyParams &params      [[buffer(8)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  shK[16u * ssv::kKvStride];
    threadgroup half  shV[16u * ssv::kKvStride];
    threadgroup float shS[8][2][128];
    threadgroup uchar sh_rmask[16];
    ssv::verify_shared_dsplit_body<false, false>(
        Q_rot, G_attn, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        shared_pos, shared_len, shared_mask, out, nullptr, params,
        tg_id.x, 0u, sg, lane, shK, shV, shS, sh_rmask);
}

// 3B. FP16 KV Split-K Multi-Row Shared-KV Verify (-> qsa_attn_splitk_reduce)
// Launch: gridTG = (2, 1, n_splits), tg = (512, 1, 1)  [recommended n_splits = 16]
kernel void qsa_attn_sparse_gqa8_verify_shared_sk(
    device const float              *Q_rot       [[buffer(0)]],
    device const half               *K_cache     [[buffer(1)]],
    device const half               *V_cache     [[buffer(2)]],
    device const uint               *shared_pos  [[buffer(3)]],
    device const uint               *shared_len  [[buffer(4)]],
    device const uchar              *shared_mask [[buffer(5)]], // read only if params.flags & 1
    device float                    *part_o      [[buffer(6)]], // [B, n_splits, 16, 256]
    device float2                   *part_ml     [[buffer(7)]], // [B, n_splits, 16]
    constant MalmSharedVerifyParams &params      [[buffer(8)]],
    uint3 tg_id                                  [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  shK[16u * ssv::kKvStride];
    threadgroup half  shV[16u * ssv::kKvStride];
    threadgroup float shS[8][2][128];
    threadgroup uchar sh_rmask[16];
    if (tg_id.z >= params.n_splits) return;
    ssv::verify_shared_dsplit_body<false, true>(
        Q_rot, nullptr, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
        shared_pos, shared_len, shared_mask, part_o, part_ml, params,
        tg_id.x, tg_id.z, sg, lane, shK, shV, shS, sh_rmask);
}

// 3C. Q8_0 KV Single-Pass Multi-Row Shared-KV Verify
// Launch: gridTG = (2, 1, 1), tg = (512, 1, 1)
kernel void qsa_attn_sparse_gqa8_verify_shared_q8(
    device const float              *Q_rot       [[buffer(0)]],
    device const float              *G_attn      [[buffer(1)]],
    device const char               *K_q         [[buffer(2)]],
    device const char               *V_q         [[buffer(3)]],
    device const half               *K_sc        [[buffer(4)]],
    device const half               *V_sc        [[buffer(5)]],
    device const uint               *shared_pos  [[buffer(6)]],
    device const uint               *shared_len  [[buffer(7)]],
    device const uchar              *shared_mask [[buffer(8)]], // read only if params.flags & 1
    device float                    *out         [[buffer(9)]],
    constant MalmSharedVerifyParams &params      [[buffer(10)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  shK[16u * ssv::kKvStride];
    threadgroup half  shV[16u * ssv::kKvStride];
    threadgroup float shS[8][2][128];
    threadgroup uchar sh_rmask[16];
    ssv::verify_shared_dsplit_body<true, false>(
        Q_rot, G_attn, nullptr, nullptr, K_q, V_q, K_sc, V_sc,
        shared_pos, shared_len, shared_mask, out, nullptr, params,
        tg_id.x, 0u, sg, lane, shK, shV, shS, sh_rmask);
}

// 3D. Q8_0 KV Split-K Multi-Row Shared-KV Verify (-> qsa_attn_splitk_reduce)
// Launch: gridTG = (2, 1, n_splits), tg = (512, 1, 1)  [recommended n_splits = 16]
kernel void qsa_attn_sparse_gqa8_verify_shared_sk_q8(
    device const float              *Q_rot       [[buffer(0)]],
    device const char               *K_q         [[buffer(1)]],
    device const char               *V_q         [[buffer(2)]],
    device const half               *K_sc        [[buffer(3)]],
    device const half               *V_sc        [[buffer(4)]],
    device const uint               *shared_pos  [[buffer(5)]],
    device const uint               *shared_len  [[buffer(6)]],
    device const uchar              *shared_mask [[buffer(7)]], // read only if params.flags & 1
    device float                    *part_o      [[buffer(8)]], // [B, n_splits, 16, 256]
    device float2                   *part_ml     [[buffer(9)]], // [B, n_splits, 16]
    constant MalmSharedVerifyParams &params      [[buffer(10)]],
    uint3 tg_id                                  [[threadgroup_position_in_grid]],
    uint lane                                    [[thread_index_in_simdgroup]],
    uint sg                                      [[simdgroup_index_in_threadgroup]])
{
    threadgroup half  shK[16u * ssv::kKvStride];
    threadgroup half  shV[16u * ssv::kKvStride];
    threadgroup float shS[8][2][128];
    threadgroup uchar sh_rmask[16];
    if (tg_id.z >= params.n_splits) return;
    ssv::verify_shared_dsplit_body<true, true>(
        Q_rot, nullptr, nullptr, nullptr, K_q, V_q, K_sc, V_sc,
        shared_pos, shared_len, shared_mask, part_o, part_ml, params,
        tg_id.x, tg_id.z, sg, lane, shK, shV, shS, sh_rmask);
}
