// spec_verify.metal — Speculative Tree & Multi-Row Shared-KV Verify Kernels (Q8_0_v2 KV + BF16 GDN)
// Designed to be #include'd at the bottom of metal/kernels.metal.
//
// Kernels:
//   1. Tree-Aware PLE, GDN & Q8_0_v2 Causal QSA Verify + State Compaction:
//      - ple_dilated_conv_inject_tree, ple_hist_advance_path
//      - gdn_conv1d_silu_tree, gdn_conv1d_advance_path_all30, gdn_recurrence_tree_bf16
//      - qsa_qknorm_rope_kvstore_tree_q8, qsa_attn_tree_causal_q8, spec_compact_tree_state_q8
//   2. GQA-8 Shared-KV + Split-K Tree Sparse Verify (Q8_0_v2 KV):
//      - qsa_attn_tree_sparse_gqa8_q8, qsa_attn_tree_sparse_gqa8_sk_q8
//   3. Zero-Spill D-Split MMA Multi-Row Shared-KV Verify (B=1..8, Q8_0_v2 KV):
//      - qsa_indexer_union_topk512_verify, qsa_attn_sparse_gqa8_verify_shared_sk_q8

struct MalmTreeMeta {
    uint B;
    uint pos0;
    uint pend_B;
    uint kv_off;          // KV slot offset from pos0 (0 for full tree verify; wave_kv_base for blk.40 wavefront)
    int  parent[8];       // parent[0] = -1, parent[i] < i
    uint depth[8];        // depth[0] = 0
    uint anc_mask[8];     // bitmask of ancestors including self
    uint gdn_restore[8];  // 0..2 TG snapshot slot or 0xFF
    uint gdn_save[8];     // 0..2 TG snapshot slot or 0xFF
};

struct MalmTreePath {
    uint n_emitted;       // 1..8
    uint pos0;
    uint max_ctx;
    uint pad0;
    uint win_nodes[8];    // strictly increasing DFS indices: win_nodes[k] >= k!
};

inline float ple_tree_anc(
    int node, uint steps,
    constant int *parent,
    device const float *G_hat,
    device const float *hist,
    uint j
) {
    int cur = node;
    for (uint s = 0u; s < steps; ++s) {
        if (cur < 0) {
            uint rem = steps - s; // 1..9 back into hist[0..8] (hist[8] = t-1, hist[0] = t-9)
            return hist[(9u - rem) * 8192u + j];
        }
        cur = parent[cur];
    }
    if (cur < 0) return hist[8u * 8192u + j]; // unreachable for steps>=1 since loop handles cur<0
    return G_hat[uint(cur) * 8192u + j];
}

// 5A. PLE Dilated Conv (dilation=3) over tree (read-only on hist!)
// Launch: threads=(8192, 1, 1), tg=(256, 1, 1)
kernel void ple_dilated_conv_inject_tree(
    device float          *R      [[buffer(0)]],
    device const float    *G      [[buffer(1)]],
    device const float    *G_hat  [[buffer(2)]],
    device const float    *hist   [[buffer(3)]], // [9, 8192] READ-ONLY
    device const half     *w_conv [[buffer(4)]],
    constant MalmTreeMeta &tm     [[buffer(5)]],
    uint j                        [[thread_position_in_grid]])
{
    if (j >= 8192u) return;
    device const half *wc = w_conv + j * 4u;
    float w0 = float(wc[0]), w1 = float(wc[1]), w2 = float(wc[2]), w3 = float(wc[3]);

    for (uint t = 0u; t < tm.B; ++t) {
        // Walk parent pointers: 3, 6, 9 steps back (hist[8] is parent of root!)
        int c = int(t);
        float v3 = 0.0f, v6 = 0.0f, v9 = 0.0f;
        uint back = 0u;
        for (uint s = 1u; s <= 9u; ++s) {
            if (c >= 0) c = tm.parent[c];
            else back++;
            float val = (c >= 0) ? G_hat[uint(c) * 8192u + j] : hist[(8u - back) * 8192u + j];
            if (s == 3u) v3 = val;
            else if (s == 6u) v6 = val;
            else if (s == 9u) v9 = val;
        }
        float cur = G_hat[t * 8192u + j];
        float conv_v = w0 * v9 + w1 * v6 + w2 * v3 + w3 * cur;
        R[t * 8192u + j] += G[t * 8192u + j] + silu_f(conv_v);
    }
}

// 5B. Advance PLE hist[9, 8192] along winning path win_nodes[0..n_emitted-1]
// Launch: threads=(8192, 1, 1), tg=(256, 1, 1)
kernel void ple_hist_advance_path(
    device const float    *G_hat [[buffer(0)]],
    device float          *hist  [[buffer(1)]],
    constant MalmTreePath &tp    [[buffer(2)]],
    uint j                       [[thread_position_in_grid]])
{
    if (j >= 8192u) return;
    float h[9];
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) h[k] = hist[k * 8192u + j];
    for (uint i = 0u; i < tp.n_emitted; ++i) {
        uint node = tp.win_nodes[i];
        float cur = G_hat[node * 8192u + j];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) h[k] = h[k + 1u];
        h[8] = cur;
    }
    #pragma unroll
    for (uint k = 0u; k < 9u; ++k) hist[k * 8192u + j] = h[k];
}

// 5C. GDN Conv1D + SiLU + L2-Norm(Q, K) over tree (read-only on cstate!)
// Launch: gridTG=(64, 1, 1), tg=(32, 1, 1)
kernel void gdn_conv1d_silu_tree(
    device const float    *qkvz    [[buffer(0)]], // [B, 12288]
    device const float    *cstate  [[buffer(1)]], // [3, 8192] READ-ONLY
    device const float    *w_conv  [[buffer(2)]], // [8192, 4]
    device float          *qkv_out [[buffer(3)]], // [B, 8192]
    constant MalmTreeMeta &tm      [[buffer(4)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint h = tg_id;
    if (h >= 64u) return;
    uint base = h * 128u;
    float4 cs0 = ((device const float4 *)(cstate + 0u * 8192u + base))[lane]; // t-3
    float4 cs1 = ((device const float4 *)(cstate + 1u * 8192u + base))[lane]; // t-2
    float4 cs2 = ((device const float4 *)(cstate + 2u * 8192u + base))[lane]; // t-1

    device const float4 *wc = (device const float4 *)(w_conv + (base + lane * 4u) * 4u);
    float4 c0 = wc[0], c1 = wc[1], c2 = wc[2], c3 = wc[3];
    float4 w0 = float4(c0.x, c1.x, c2.x, c3.x);
    float4 w1 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 w2 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 w3 = float4(c0.w, c1.w, c2.w, c3.w);

    for (uint t = 0u; t < tm.B; ++t) {
        int p1 = tm.parent[t];
        int p2 = (p1 >= 0) ? tm.parent[p1] : -2;
        int p3 = (p2 >= 0) ? tm.parent[p2] : ((p1 >= 0) ? -2 : -3);

        float4 s2 = (p1 >= 0) ? ((device const float4 *)(qkvz + uint(p1) * 12288u + base))[lane] : cs2;
        float4 s1 = (p2 >= 0) ? ((device const float4 *)(qkvz + uint(p2) * 12288u + base))[lane]
                              : ((p1 >= 0) ? cs2 : cs1);
        float4 s0;
        if (p3 >= 0)      s0 = ((device const float4 *)(qkvz + uint(p3) * 12288u + base))[lane];
        else if (p2 >= 0) s0 = cs2;
        else if (p1 >= 0) s0 = cs1;
        else              s0 = cs0;

        float4 cur = ((device const float4 *)(qkvz + t * 12288u + base))[lane];
        float4 y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        y = float4(silu_f(y.x), silu_f(y.y), silu_f(y.z), silu_f(y.w));
        if (h < 32u) {
            float inv = rsqrt(simd_sum(dot(y, y)) + 1e-6f);
            y *= inv;
        }
        ((device float4 *)(qkv_out + t * 8192u + base))[lane] = y;
    }
}

// 5D. Advance GDN cstate[3, 8192] along winning path win_nodes[0..n_emitted-1]
// Launch: gridTG=(64, 30, 1), tg=(32, 1, 1) — updates ALL 30 GDN layers in 1 dispatch!
kernel void gdn_conv1d_advance_path_all30(
    device const float    *spec_qkvz [[buffer(0)]], // [30, 8, 12288]
    device float          *cstate    [[buffer(1)]], // [30, 3, 8192]
    constant MalmTreePath &tp        [[buffer(2)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tg_id.x, gdn_idx = tg_id.y;
    if (h >= 64u || gdn_idx >= 30u) return;
    uint base = h * 128u;
    device const float *qkvz = spec_qkvz + ulong(gdn_idx) * 8ULL * 12288ULL;
    device float       *cs   = cstate    + ulong(gdn_idx) * 3ULL * 8192ULL;

    float4 s0 = ((device const float4 *)(cs + 0u * 8192u + base))[lane];
    float4 s1 = ((device const float4 *)(cs + 1u * 8192u + base))[lane];
    float4 s2 = ((device const float4 *)(cs + 2u * 8192u + base))[lane];
    for (uint i = 0u; i < tp.n_emitted; ++i) {
        uint node = tp.win_nodes[i];
        float4 cur = ((device const float4 *)(qkvz + node * 12288u + base))[lane];
        s0 = s1; s1 = s2; s2 = cur;
    }
    ((device float4 *)(cs + 0u * 8192u + base))[lane] = s0;
    ((device float4 *)(cs + 1u * 8192u + base))[lane] = s1;
    ((device float4 *)(cs + 2u * 8192u + base))[lane] = s2;
}

// 5E. GDN BF16 Tree Recurrence with ZERO-DRAM 24 KiB TG-SRAM Branch Snapshots!
//     Each TG owns 32 dv rows x 128 dk = 4,096 elements -> 1 BF16 snapshot = 8 KiB -> 3 slots = 24 KiB!
//     Launch: gridTG=(4, 32, 1), tg=(128, 1, 1)
kernel void gdn_recurrence_tree_bf16(
    device const float    *qkv        [[buffer(0)]],
    device const float    *beta_alpha [[buffer(1)]],
    device const float    *ssm_a      [[buffer(2)]],
    device const float    *dt_bias    [[buffer(3)]],
    device ushort         *S          [[buffer(4)]], // [32, 128, 128] BF16
    device float          *o_out      [[buffer(5)]],
    constant MalmTreeMeta &tm         [[buffer(6)]],
    device const float    *pend_qkv   [[buffer(7)]],
    device const float    *pend_ba    [[buffer(8)]],
    uint3 tg_id                       [[threadgroup_position_in_grid]],
    uint simd_gid                     [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float2 tg_bd[8];
    threadgroup ushort snap[3][4096]; // 24 KiB TG SRAM (3 branch-point snapshots, ZERO DRAM!)

    uint hv = tg_id.y;
    uint hk = hv & 15u;
    uint dv0 = tg_id.x * 32u + simd_gid * 8u;
    uint tid = simd_gid * 32u + lane;
    float a_val = ssm_a[hv];
    float dt_b  = dt_bias[hv];
    const float inv_sqrt_d = 0.08838834764831845f;

    float4 sv[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        sv[r] = bf16x4_to_f32(((device const ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane]);
    }

    // 1. Fold any lazy pending accepted tape from previous step directly into BF16 S!
    if (tm.pend_B > 0u) {
        if (tid < tm.pend_B) {
            device const float *bat = pend_ba + tid * 64u;
            tg_bd[tid] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ti = 0u; ti < tm.pend_B; ++ti) {
            device const float *qkvt = pend_qkv + ti * 8192u;
            float2 bd = tg_bd[ti];
            float4 kv = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
            float4 v4a = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
            float4 v4b = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
            float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
            float pm[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { sv[r] *= bd.y; pm[r] = dot(sv[r], kv); }
            float m[8];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(bd.x * (vv[r] - m[r]), kv, sv[r]); }
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            ((device ushort4 *)(S + (hv * 128u + dv0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Precompute beta & decay for all B <= 8 tree nodes
    if (tid < tm.B) {
        device const float *bat = beta_alpha + tid * 64u;
        tg_bd[tid] = float2(sigmoid_f(bat[hv]), exp(a_val * softplus_f(bat[32u + hv] + dt_b)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. DFS pre-order tree walk with thread-local BF16 TG-SRAM branch restore/save (NO barrier needed per node!)
    uint tg_row0 = simd_gid * 8u;
    for (uint t = 0u; t < tm.B; ++t) {
        uint rslot = tm.gdn_restore[t];
        if (rslot < 3u) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                sv[r] = bf16x4_to_f32(((threadgroup const ushort4 *)(snap[rslot] + (tg_row0 + r) * 128u))[lane]);
            }
        }
        device const float *qkvt = qkv + t * 8192u;
        float2 bd = tg_bd[t];
        float4 kv = ((device const float4 *)(qkvt + 2048u + hk * 128u))[lane];
        float4 v4a = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[0];
        float4 v4b = ((device const float4 *)(qkvt + 4096u + hv * 128u + dv0))[1];
        float vv[8] = { v4a.x, v4a.y, v4a.z, v4a.w, v4b.x, v4b.y, v4b.z, v4b.w };
        float pm[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { sv[r] *= bd.y; pm[r] = dot(sv[r], kv); }
        float m[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { m[r] = simd_sum(pm[r]); }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { sv[r] = fma(bd.x * (vv[r] - m[r]), kv, sv[r]); }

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

        uint sslot = tm.gdn_save[t];
        if (sslot < 3u) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                ((threadgroup ushort4 *)(snap[sslot] + (tg_row0 + r) * 128u))[lane] = f32x4_to_bf16_rne(sv[r]);
            }
        }
    }
}


// 5J. Sprint S: Q8_0 KV Tree QK-Norm + RoPE + KV-Store (enables --dflash branching tree with Q8_0 KV!)
// Launch: gridTG=(5, B, 1), tg=(128, 1, 1)
kernel void qsa_qknorm_rope_kvstore_tree_q8(
    device const float    *Q_full  [[buffer(0)]],
    device const float    *K_raw   [[buffer(1)]],
    device const float    *V_raw   [[buffer(2)]],
    device const float    *w_qnorm [[buffer(3)]],
    device const float    *w_knorm [[buffer(4)]],
    device float          *Q_out   [[buffer(5)]],
    device float          *G_out   [[buffer(6)]],
    device char           *K_q     [[buffer(7)]],
    device char           *V_q     [[buffer(8)]],
    device half           *K_sc    [[buffer(9)]],
    device half           *V_sc    [[buffer(10)]],
    constant MalmTreeMeta &tm      [[buffer(11)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint idx = tg_id.x * 4u + simd_gid;
    uint bi  = tg_id.y;
    if (idx >= 18u || bi >= tm.B) return;
    uint rope_pos = tm.pos0 + tm.depth[bi];
    uint kv_pos   = tm.pos0 + tm.kv_off + bi;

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
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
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
        float freq = fast::exp2(-0.72667177f * float(lane));
        float theta = float(rope_pos) * freq;
        float c = cos(theta), s = sin(theta);
        qsa_quant_store_q8_blk32(x0 * c - x1 * s, kq, ksc, 0u, lane);
        qsa_quant_store_q8_blk32(x0 * s + x1 * c, kq, ksc, 1u, lane);
        for (uint blk = 2u; blk < 8u; ++blk) {
            uint i = blk * 32u + lane;
            qsa_quant_store_q8_blk32(kh[i] * inv * w_knorm[i], kq, ksc, blk, lane);
        }
    }
}

// 5K. Sprint S: Q8_0 KV Tree Causal Attention (dense <=2051 ctx)
// Launch: gridTG=(16, B, 1), tg=(128, 1, 1)
kernel void qsa_attn_tree_causal_q8(
    device const float    *Q_rot   [[buffer(0)]],
    device const float    *G_attn  [[buffer(1)]],
    device const char     *K_q     [[buffer(2)]],
    device const char     *V_q     [[buffer(3)]],
    device const half     *K_sc    [[buffer(4)]],
    device const half     *V_sc    [[buffer(5)]],
    device float          *out     [[buffer(6)]],
    constant MalmTreeMeta &tm      [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint simd_gid                  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float  sh_m[4];
    threadgroup float  sh_l[4];
    threadgroup float4 sh_o0[128];
    threadgroup float4 sh_o1[128];

    uint h   = tg_id.x;
    uint bi  = tg_id.y;
    uint hk  = h >> 3;
    uint blk = lane >> 2;
    uint head_off = bi * 4096u + h * 256u + lane * 8u;

    device const float4 *qp = (device const float4 *)(Q_rot + head_off);
    float4 q0 = qp[0], q1 = qp[1];
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -INFINITY, l_sum = 0.0f;
    const float scale = 0.0625f;

    for (uint t = simd_gid; t < tm.pos0; t += 4u) {
        uint kv_q_off  = (t * 2u + hk) * 256u + lane * 8u;
        uint kv_sc_off = (t * 2u + hk) * 8u + blk;
        device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
        device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
        half ks = K_sc[kv_sc_off];
        half vs = V_sc[kv_sc_off];
        half4 k0 = half4(kt[0]) * ks, k1 = half4(kt[1]) * ks;
        half4 v0 = half4(vt[0]) * vs, v1 = half4(vt[1]) * vs;
        float score = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1))) * scale;
        float new_max = max(m_max, score);
        float exp_old = (l_sum > 0.0f) ? exp(m_max - new_max) : 0.0f;
        float exp_cur = exp(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        o0 = o0 * exp_old + exp_cur * float4(v0);
        o1 = o1 * exp_old + exp_cur * float4(v1);
        m_max = new_max;
    }

    uint mask = tm.anc_mask[bi];
    for (uint j = simd_gid; j < tm.B; j += 4u) {
        if (((mask >> j) & 1u) == 0u) continue;
        uint t = tm.pos0 + j;
        uint kv_q_off  = (t * 2u + hk) * 256u + lane * 8u;
        uint kv_sc_off = (t * 2u + hk) * 8u + blk;
        device const char4 *kt = (device const char4 *)(K_q + kv_q_off);
        device const char4 *vt = (device const char4 *)(V_q + kv_q_off);
        half ks = K_sc[kv_sc_off];
        half vs = V_sc[kv_sc_off];
        half4 k0 = half4(kt[0]) * ks, k1 = half4(kt[1]) * ks;
        half4 v0 = half4(vt[0]) * vs, v1 = half4(vt[1]) * vs;
        float score = simd_sum(dot(q0, float4(k0)) + dot(q1, float4(k1))) * scale;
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
        float4 f0 = (sh_o0[lane] * w0 + sh_o0[32u + lane] * w1 + sh_o0[64u + lane] * w2 + sh_o0[96u + lane] * w3) * inv_l;
        float4 f1 = (sh_o1[lane] * w0 + sh_o1[32u + lane] * w1 + sh_o1[64u + lane] * w2 + sh_o1[96u + lane] * w3) * inv_l;

        device const float4 *gp = (device const float4 *)(G_attn + head_off);
        float4 g0 = gp[0], g1 = gp[1];
        g0 = float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
        g1 = float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
        device float4 *op = (device float4 *)(out + head_off);
        op[0] = f0 * g0;
        op[1] = f1 * g1;
    }
}

// 5L. Sprint S: Q8_0 KV In-place Winning-Path Compaction
// Launch: gridTG=(50, 1, 1), tg=(256, 1, 1)
kernel void spec_compact_tree_state_q8(
    device char           *K_q        [[buffer(0)]], // [10, max_ctx, 2, 256]
    device char           *V_q        [[buffer(1)]], // [10, max_ctx, 2, 256]
    device half           *K_sc       [[buffer(2)]], // [10, max_ctx, 2, 8]
    device half           *V_sc       [[buffer(3)]], // [10, max_ctx, 2, 8]
    device float          *idx_k_raw  [[buffer(4)]], // [10, 2048, 128]
    device float          *pend_conv  [[buffer(5)]], // [30, 8, 8192]
    device float          *pend_ba    [[buffer(6)]], // [30, 8, 64]
    device float          *df_tap     [[buffer(7)]], // [8, 10240]
    constant MalmTreePath &tp         [[buffer(8)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint n = tp.n_emitted;
    if (tg_id < 10u) {
        uint l = tg_id;
        ulong layer_kv = ulong(l) * ulong(tp.max_ctx) * 512ULL;
        ulong layer_sc = ulong(l) * ulong(tp.max_ctx) * 16ULL;
        device char  *kl  = K_q  + layer_kv;
        device char  *vl  = V_q  + layer_kv;
        device half  *ksl = K_sc + layer_sc;
        device half  *vsl = V_sc + layer_sc;
        device float *ik  = idx_k_raw + ulong(l) * 2048ULL * 128ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            uint s_pos = tp.pos0 + src, d_pos = tp.pos0 + k;
            // 512 bytes = 256 threads x 2 bytes
            ((device char2 *)(kl + ulong(d_pos) * 512ULL))[tid] = ((device const char2 *)(kl + ulong(s_pos) * 512ULL))[tid];
            ((device char2 *)(vl + ulong(d_pos) * 512ULL))[tid] = ((device const char2 *)(vl + ulong(s_pos) * 512ULL))[tid];
            if (tid < 16u) {
                ksl[ulong(d_pos) * 16ULL + tid] = ksl[ulong(s_pos) * 16ULL + tid];
                vsl[ulong(d_pos) * 16ULL + tid] = vsl[ulong(s_pos) * 16ULL + tid];
            }
            if (tid < 128u && tp.max_ctx > 2051u) {
                ik[(d_pos & 2047u) * 128u + tid] = ik[(s_pos & 2047u) * 128u + tid];
            }
        }
    } else if (tg_id < 40u) {
        uint g = tg_id - 10u;
        device float *cv = pend_conv + ulong(g) * 8ULL * 8192ULL;
        device float *ba = pend_ba   + ulong(g) * 8ULL * 64ULL;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            for (uint j = tid; j < 2048u; j += 256u) {
                ((device float4 *)(cv + ulong(k) * 8192ULL))[j] = ((device const float4 *)(cv + ulong(src) * 8192ULL))[j];
            }
            if (tid < 64u) {
                ba[k * 64u + tid] = ba[src * 64u + tid];
            }
        }
    } else if (tg_id < 50u) {
        uint chunk = tg_id - 40u;
        uint off4 = chunk * 256u + tid;
        for (uint k = 0u; k < n; ++k) {
            uint src = tp.win_nodes[k];
            if (src == k) continue;
            ((device float4 *)(df_tap + ulong(k) * 10240ULL))[off4] = ((device const float4 *)(df_tap + ulong(src) * 10240ULL))[off4];
        }
    }
}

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

// =============================================================================
// GQA-8 Shared-KV + Split-K Branching Tree Sparse Attention (Q8_0_v2 KV)
// =============================================================================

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
// Zero-Spill D-Split MMA Shared-KV Multi-Row Speculative Verify (Q8_0_v2 KV)
// =============================================================================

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
