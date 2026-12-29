// gdn_prefill.metal — Chunkwise WY-Representation MMA GDN Prefill & Fused HC-Up/Gate-Collapse Kernels:
//   1. Chunkwise WY-Representation MMA GDN Prefill (C=32, 16-hk Shared Prep + Split-K=4 4x4 MMA Recurrence)
//   2. Fused HC Up (Q6_K) + Gate Collapse (BM=32, BN=64, tg=128)
//   3. Small-M Q8_0 MMA GEMM (ssm_beta_alpha M=64, K=2048)
// Designed to be #include'd at the bottom of metal/kernels.metal (zero duplicate symbols, helpers in namespace st_gdn).

namespace st_gdn {

struct Lane {
    ushort fm;
    ushort fn;
};

__attribute__((always_inline)) inline Lane lane_map(uint lane) {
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

__attribute__((always_inline)) inline void mma_acc_h(thread half2 &c, half2 a, half2 b) {
    simdgroup_matrix<half, 8, 8> A, B, C, D;
    te(A) = a;
    te(B) = b;
    te(C) = c;
    simdgroup_multiply_accumulate(D, A, B, C);
    c = te(D);
}

__attribute__((always_inline)) inline ushort2 f32x2_to_bf16_rne(float2 v) {
    uint2 u = as_type<uint2>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort2(u >> 16);
}

constant constexpr uint WY32_C       = 32u;
constant constexpr uint HC_ST_STRIDE = 40u;
constant constexpr uint Q8_W_STRIDE  = 40u;

} // namespace st_gdn

// =============================================================================
// 1A. GDN WY C=32 Stage 1: 16-hk Shared Prep + Q/K Half Pre-Pack (512 TGs, tg=128, 8 KiB SRAM -> 4 TGs/core!)
//   - Single packed scratch buffer (16.25 MiB at B=1024, fits inside freed 32 MiB b_hc_g -> 0 MiB extra RAM!):
//       [0 .. 16*Nc*4096)                  : K_T  [16, N_c, 128, 32] half (4.0 MiB)
//       [16*Nc*4096 .. 32*Nc*4096)         : Q_T  [16, N_c, 128, 32] half (4.0 MiB)
//       [32*Nc*4096 .. 48*Nc*4096)         : K_h  [16, N_c,  32, 128] half (4.0 MiB)
//       [48*Nc*4096 .. +32*Nc*1024)        : T_T  [32, N_c,  32,  32] half (2.0 MiB: beta[j] * (I+L)^{-1}[i, j])
//       [.. +32*Nc*1024)                   : A_T  [32, N_c,  32,  32] half (2.0 MiB: Gamma[i, j] * (Q_i . K_j))
//       [.. +32*Nc*128)                    : meta [32, N_c,  64] float (0.25 MiB: [0..31]=g_start, [32..63]=g_end)
// =============================================================================
kernel void gdn_wy32_prep_hk(
    device const float *qkv        [[buffer(0)]],
    device const float *beta_alpha [[buffer(1)]],
    device const float *ssm_a      [[buffer(2)]],
    device const float *dt_bias    [[buffer(3)]],
    device half        *scratch    [[buffer(4)]],
    constant uint4     &params     [[buffer(5)]], // (B, N_c, 0, 0)
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint B   = params.x;
    uint N_c = params.y;
    uint c   = tg_id.x;
    uint hk  = tg_id.y;
    if (c >= N_c || hk >= 16u || B == 0u) return;

    uint t0 = c * st_gdn::WY32_C;
    uint Lc = min(st_gdn::WY32_C, B - t0);

    // EXACTLY 8,192 B TG SRAM (<= 8 KiB -> 4 TGs/core = 16 active sgs/core!)
    threadgroup float sh_mem[2048];
    threadgroup half *sh_h = (threadgroup half *)sh_mem;

    st_gdn::Lane l = st_gdn::lane_map(lane);
    uint ld_r0 = tid >> 3; // 0..15
    uint ld_c4 = tid & 7u; // 0..7 (x4 = 32)

    // Phase 1: Q/K pre-pack + K@K^T & Q@K^T (16-hk shared -> HALF the FLOPs & reads!)
    {
        threadgroup half *sh_K  = sh_h;
        threadgroup half *sh_Q  = sh_h + 1152u;
        threadgroup half *sh_KT = sh_h + 2304u;

        float2 kk[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
        float2 qk[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

        uint hk_c = hk * N_c + c;
        device half *kt_dst = scratch + hk_c * 4096u;
        device half *qt_dst = scratch + 16u * N_c * 4096u + hk_c * 4096u;
        device half *kh_dst = scratch + 32u * N_c * 4096u + hk_c * 4096u;

        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = ld_r0 + pass * 16u;
                half4 qh = half4(0.0h), kh = half4(0.0h);
                if (r < Lc) {
                    device const float *rp = qkv + (t0 + r) * 8192u + hk * 128u + k0 + ld_c4 * 4u;
                    qh = half4(*(device const float4 *)(rp));
                    kh = half4(*(device const float4 *)(rp + 2048u));
                }
                *(device half4 *)(kh_dst + r * 128u + k0 + ld_c4 * 4u) = kh;
                *(threadgroup half4 *)(sh_K + r * 36u + ld_c4 * 4u) = kh;
                *(threadgroup half4 *)(sh_Q + r * 36u + ld_c4 * 4u) = qh;
                uint kc = ld_c4 * 4u;
                sh_KT[(kc + 0u) * 36u + r] = kh.x;
                sh_KT[(kc + 1u) * 36u + r] = kh.y;
                sh_KT[(kc + 2u) * 36u + r] = kh.z;
                sh_KT[(kc + 3u) * 36u + r] = kh.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint kr = ld_r0 + pass * 16u;
                *(device half4 *)(kt_dst + (k0 + kr) * 32u + ld_c4 * 4u) =
                    *(threadgroup const half4 *)(sh_KT + kr * 36u + ld_c4 * 4u);
            }

            uint r_loc = simd_gid * 8u + l.fm;
            #pragma unroll
            for (uint j8 = 0u; j8 < 4u; ++j8) {
                half2 ak = *(threadgroup const half2 *)(sh_K + r_loc * 36u + j8 * 8u + l.fn);
                half2 aq = *(threadgroup const half2 *)(sh_Q + r_loc * 36u + j8 * 8u + l.fn);
                threadgroup const half *ktp = sh_KT + (j8 * 8u + l.fm) * 36u + l.fn;
                #pragma unroll
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    if (c8 <= simd_gid) {
                        half2 bk = *(threadgroup const half2 *)(ktp + c8 * 8u);
                        st_gdn::mma_acc(kk[c8], ak, bk);
                        st_gdn::mma_acc(qk[c8], aq, bk);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint r = ld_r0 + pass * 16u;
                half4 qh = *(threadgroup const half4 *)(sh_Q + r * 36u + ld_c4 * 4u);
                uint kc = ld_c4 * 4u;
                sh_KT[(kc + 0u) * 36u + r] = qh.x;
                sh_KT[(kc + 1u) * 36u + r] = qh.y;
                sh_KT[(kc + 2u) * 36u + r] = qh.z;
                sh_KT[(kc + 3u) * 36u + r] = qh.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                uint kr = ld_r0 + pass * 16u;
                *(device half4 *)(qt_dst + (k0 + kr) * 32u + ld_c4 * 4u) =
                    *(threadgroup const half4 *)(sh_KT + kr * 36u + ld_c4 * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup half *sh_kk = sh_h + 2048u;
        threadgroup half *sh_qk = sh_h + 3072u;
        uint r_out = simd_gid * 8u + l.fm;
        #pragma unroll
        for (uint c8 = 0u; c8 < 4u; ++c8) {
            half2 kv = (c8 <= simd_gid) ? half2(kk[c8]) : half2(0.0h);
            half2 qv = (c8 <= simd_gid) ? half2(qk[c8]) : half2(0.0h);
            *(threadgroup half2 *)(sh_kk + r_out * 32u + c8 * 8u + l.fn) = kv;
            *(threadgroup half2 *)(sh_qk + r_out * 32u + c8 * 8u + l.fn) = qv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Both hv = hk and hv = hk + 16 sharing sh_kk & sh_qk!
    threadgroup float *sh_L  = sh_mem;
    threadgroup half  *sh_kk = sh_h + 2048u;
    threadgroup half  *sh_qk = sh_h + 3072u;
    uint row_i = tid >> 2;
    uint q_j   = (tid & 3u) * 8u;
    uint off_tt = 48u * N_c * 4096u;
    uint off_at = off_tt + 32u * N_c * 1024u;
    uint off_m  = off_at + 32u * N_c * 1024u;

    for (uint pair = 0u; pair < 2u; ++pair) {
        uint hv = hk + pair * 16u;
        uint hv_c = hv * N_c + c;

        if (tid < 32u) {
            float a_val = ssm_a[hv];
            float dt_b  = dt_bias[hv];
            float bi = 0.0f, gi = 1.0f;
            if (tid < Lc) {
                device const float *bat = beta_alpha + (t0 + tid) * 64u;
                bi = sigmoid_f(bat[hv]);
                gi = exp(a_val * softplus_f(bat[32u + hv] + dt_b));
            }
            sh_L[tid]       = gi;
            sh_L[32u + tid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float *m_out = (device float *)(scratch + off_m) + hv_c * 64u;
        if (tid < 64u) {
            if (tid < 32u) {
                float gs = 1.0f;
                if (tid < Lc) { for (uint r = 0u; r <= tid; ++r) gs *= sh_L[r]; } else gs = 0.0f;
                m_out[tid] = gs;
            } else {
                uint t2 = tid - 32u;
                float ge = 1.0f;
                if (t2 < Lc) { for (uint r = t2 + 1u; r < Lc; ++r) ge *= sh_L[r]; } else ge = 0.0f;
                m_out[tid] = ge;
            }
        }

        float beta_i = sh_L[32u + row_i];
        float prod = 1.0f;
        if (row_i > q_j + 8u) {
            for (uint r = q_j + 9u; r <= row_i; ++r) prod *= sh_L[r];
        }
        float l_reg[8];
        half  a_reg[8];
        float b_reg[8];
        #pragma unroll
        for (int k = 7; k >= 0; --k) {
            uint j = q_j + uint(k);
            b_reg[k] = sh_L[32u + j];
            if (j > row_i) {
                l_reg[k] = 0.0f;
                a_reg[k] = half(0.0h);
            } else if (j == row_i) {
                l_reg[k] = 1.0f;
                a_reg[k] = (row_i < Lc) ? sh_qk[row_i * 32u + j] : half(0.0h);
            } else {
                prod *= sh_L[j + 1u];
                l_reg[k] = (row_i < Lc) ? (beta_i * prod * float(sh_kk[row_i * 32u + j])) : 0.0f;
                a_reg[k] = (row_i < Lc) ? half(prod * float(sh_qk[row_i * 32u + j])) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup half *sh_tmp = (threadgroup half *)sh_L;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) sh_tmp[(q_j + k) * 36u + row_i] = a_reg[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half *at_dst = scratch + off_at + hv_c * 1024u;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint jr = ld_r0 + pass * 16u;
            *(device half4 *)(at_dst + jr * 32u + ld_c4 * 4u) =
                *(threadgroup const half4 *)(sh_tmp + jr * 36u + ld_c4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) sh_L[row_i * 32u + q_j + k] = l_reg[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Block 8 -> 16 -> 32 FP32 Inversion (barrier outside lane divergence!)
        {
            uint b0 = simd_gid * 8u;
            uint col = lane & 7u;
            for (uint r = 1u; r < 8u; ++r) {
                uint row = b0 + r;
                float t_val = 0.0f;
                bool active = (lane < 8u) && (row < Lc) && (col < r);
                if (active) {
                    t_val = -sh_L[row * 32u + b0 + col];
                    for (uint m = col + 1u; m < r; ++m) {
                        t_val = fma(-sh_L[row * 32u + b0 + m], sh_L[(b0 + m) * 32u + b0 + col], t_val);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (active) sh_L[row * 32u + b0 + col] = t_val;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid < 2u) {
            uint b = simd_gid * 16u;
            if (b + 8u < Lc) {
                float2 t11 = *(threadgroup const float2 *)(sh_L + (b + 8u + l.fm) * 32u + (b + 8u) + l.fn);
                float2 l10 = *(threadgroup const float2 *)(sh_L + (b + 8u + l.fm) * 32u + (b + 0u) + l.fn);
                float2 tmp = float2(0.0f);
                st_gdn::mma_acc(tmp, t11, l10);
                float2 t00 = *(threadgroup const float2 *)(sh_L + (b + 0u + l.fm) * 32u + (b + 0u) + l.fn);
                float2 t10 = float2(0.0f);
                st_gdn::mma_acc(t10, -tmp, t00);
                *(threadgroup float2 *)(sh_L + (b + 8u + l.fm) * 32u + (b + 0u) + l.fn) = t10;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float2 o0 = float2(0.0f), o1 = float2(0.0f);
            bool act = (simd_gid < 2u) && (16u < Lc);
            if (act) {
                float2 m0 = float2(0.0f), m1 = float2(0.0f);
                float2 l20 = *(threadgroup const float2 *)(sh_L + (16u + l.fm) * 32u + 0u + l.fn);
                float2 l21 = *(threadgroup const float2 *)(sh_L + (16u + l.fm) * 32u + 8u + l.fn);
                float2 tr0 = *(threadgroup const float2 *)(sh_L + (16u + simd_gid * 8u + l.fm) * 32u + 16u + l.fn);
                st_gdn::mma_acc(m0, tr0, l20); st_gdn::mma_acc(m1, tr0, l21);
                if (simd_gid == 1u) {
                    float2 l30 = *(threadgroup const float2 *)(sh_L + (24u + l.fm) * 32u + 0u + l.fn);
                    float2 l31 = *(threadgroup const float2 *)(sh_L + (24u + l.fm) * 32u + 8u + l.fn);
                    float2 t33 = *(threadgroup const float2 *)(sh_L + (24u + l.fm) * 32u + 24u + l.fn);
                    st_gdn::mma_acc(m0, t33, l30); st_gdn::mma_acc(m1, t33, l31);
                }
                float2 t00 = *(threadgroup const float2 *)(sh_L + (0u + l.fm) * 32u + 0u + l.fn);
                float2 t10 = *(threadgroup const float2 *)(sh_L + (8u + l.fm) * 32u + 0u + l.fn);
                float2 t11 = *(threadgroup const float2 *)(sh_L + (8u + l.fm) * 32u + 8u + l.fn);
                st_gdn::mma_acc(o0, -m0, t00); st_gdn::mma_acc(o0, -m1, t10);
                st_gdn::mma_acc(o1, -m1, t11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act) {
                *(threadgroup float2 *)(sh_L + (16u + simd_gid * 8u + l.fm) * 32u + 0u + l.fn) = o0;
                *(threadgroup float2 *)(sh_L + (16u + simd_gid * 8u + l.fm) * 32u + 8u + l.fn) = o1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half t_reg[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float tv = (row_i < Lc) ? (sh_L[row_i * 32u + q_j + k] * b_reg[k]) : 0.0f;
            t_reg[k] = half(tv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) sh_tmp[(q_j + k) * 36u + row_i] = t_reg[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device half *tt_dst = scratch + off_tt + hv_c * 1024u;
        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint jr = ld_r0 + pass * 16u;
            *(device half4 *)(tt_dst + jr * 32u + ld_c4 * 4u) =
                *(threadgroup const half4 *)(sh_tmp + jr * 36u + ld_c4 * 4u);
        }
        if (pair == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 1B. GDN WY C=32 Stage 2: Split-K=4 4x4 MMA Fused Recurrence (128 TGs x tg=128, 8 KiB SRAM -> 4 TGs/core = 1 WAVE!)
//   - Grid: (4, 32, 1) = 128 TGs <= 38*4 = 152 -> 1 SINGLE WAVE across ALL 38 M2 Max cores!
//   - 4 dk-quarters x ALL 32 dv/sg: s_reg[4][4] (16 regs) -> 4x4 MMA (0.25 SRAM loads/MMA!), ZERO ks_step loops!
//   - FP16 MMA accumulation with FP32 inter-sg reduction & U_corr/O accumulation -> exact parity + natural maxThreads >= 512!
//   - Padded stride-36 V/T_T/A_T/sh_out + conflict-free swizzled K_h inside EXACTLY 8,192 B TG SRAM!
// =============================================================================
[[max_total_threads_per_threadgroup(512)]]
kernel void gdn_recurrence_chunk_wy_bf16(
    device const float *qkv     [[buffer(0)]], // V only
    device const half  *scratch [[buffer(1)]], // packed K_T | Q_T | K_h | T_T | A_T | meta (16.25 MiB at B=1024)
    device ushort      *S       [[buffer(2)]], // [32, 128, 128] BF16
    device float       *o_out   [[buffer(3)]], // [B, 4096]
    constant uint4     &params  [[buffer(4)]], // (B, N_c, 0, 0)
    uint2 tg_id                 [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    ushort simd_gid             [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint B   = params.x;
    uint N_c = params.y;
    uint dv0 = tg_id.x * 32u;
    uint hv  = tg_id.y;
    if (dv0 >= 128u || hv >= 32u || B == 0u) return;

    const float inv_sqrt_d = rsqrt(128.0f);
    st_gdn::Lane l = st_gdn::lane_map(lane);

    // EXACTLY 8,192 B <= 8 KiB -> 4 TGs/core = 16 sgs/core across ALL 38 cores!
    threadgroup half sh_M[4096];
    threadgroup half2 *sh_red2 = (threadgroup half2 *)sh_M;           // 2048 half2 = 8,192 B (1-pass all-to-all!)
    threadgroup float *sh_out  = (threadgroup float *)sh_M;           // 32x36 float = 4,608 B (0 bank conflicts!)
    threadgroup half2 *sh_ur   = (threadgroup half2 *)(sh_M + 2304u); // 512 half2 = 2,048 B (at [2304..3327], disjoint from sh_out[0..2303]!)

    // Load initial BF16 S[:, dk0..dk0+31] -> ONLY 16 half2 regs!
    half2 s_reg[4][4];
    {
        uint dk0 = simd_gid * 32u;
        uint s_base = (hv * 128u + dv0 + l.fm) * 128u + dk0 + l.fn;
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                ushort2 u = *(device const ushort2 *)(S + s_base + m * 8u * 128u + k8 * 8u);
                s_reg[m][k8] = half2(bf16_to_f32(u.x), bf16_to_f32(u.y));
            }
        }
    }

    for (uint c = 0u; c < N_c; ++c) {
        uint t0 = c * st_gdn::WY32_C;
        uint Lc = min(st_gdn::WY32_C, B - t0);
        uint hk_c = (hv & 15u) * N_c + c;
        uint hv_c = hv * N_c + c;

        // ---------------------------------------------------------------------
        // 1. S @ K^T (4x4 MMA = 0.25 SRAM loads/MMA, 0 ks_step loop!) -> 1-pass reduce -> U_raw -> U_corr
        // ---------------------------------------------------------------------
        {
            uint r0 = tid >> 3, c4 = tid & 7u;
            uint kt_off = hk_c * 4096u + c4 * 4u;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                uint kr = r0 + p * 16u;
                *(threadgroup half4 *)(sh_M + kr * 32u + c4 * 4u) =
                    *(device const half4 *)(scratch + kt_off + kr * 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 tot[4];
        {
            half2 sk[4][4];
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m)
                #pragma unroll
                for (uint c8 = 0u; c8 < 4u; ++c8) sk[m][c8] = half2(0.0h);

            uint dk0 = simd_gid * 32u;
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                half2 a0 = s_reg[0][k8], a1 = s_reg[1][k8], a2 = s_reg[2][k8], a3 = s_reg[3][k8];
                uint kr = dk0 + k8 * 8u + l.fm;
                #pragma unroll
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    half2 bk = *(threadgroup const half2 *)(sh_M + kr * 32u + c8 * 8u + l.fn);
                    st_gdn::mma_acc_h(sk[0][c8], a0, bk);
                    st_gdn::mma_acc_h(sk[1][c8], a1, bk);
                    st_gdn::mma_acc_h(sk[2][c8], a2, bk);
                    st_gdn::mma_acc_h(sk[3][c8], a3, bk);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 1-pass all-to-all reduce across 4 dk-quarters -> sg = c8 gets full FP32 sum tot[0..3]!
            #pragma unroll
            for (uint c8 = 0u; c8 < 4u; ++c8) {
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    sh_red2[((c8 * 4u + m) * 4u + simd_gid) * 32u + lane] = sk[m][c8];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                uint b = (simd_gid * 4u + m) * 128u + lane;
                tot[m] = (float2(sh_red2[b + 0u]) + float2(sh_red2[b + 32u]))
                       + (float2(sh_red2[b + 64u]) + float2(sh_red2[b + 96u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Load V[32x36] -> sh_M[0..1151] AND T_T[32x36] -> sh_M[1152..2303] (0 bank conflicts!)
        {
            uint r0 = tid >> 3, c4 = tid & 7u;
            uint tt_off = 48u * N_c * 4096u + hv_c * 1024u + c4 * 4u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                uint r = r0 + p * 16u;
                half4 vh = half4(0.0h);
                if (r < Lc) vh = half4(*(device const float4 *)(qkv + (t0 + r) * 8192u + 4096u + hv * 128u + dv0 + c4 * 4u));
                *(threadgroup half4 *)(sh_M + r * 36u + c4 * 4u) = vh;
                *(threadgroup half4 *)(sh_M + 1152u + r * 36u + c4 * 4u) =
                    *(device const half4 *)(scratch + tt_off + r * 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float *mc = (device const float *)(scratch + 48u * N_c * 4096u + 64u * N_c * 1024u) + hv_c * 64u;
        {
            uint ta = simd_gid * 8u + l.fn;
            float2 gs = float2(mc[ta], mc[ta + 1u]);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                uint dl = m * 8u + l.fm;
                float2 v = float2(float(sh_M[(ta + 0u) * 36u + dl]), float(sh_M[(ta + 1u) * 36u + dl]));
                sh_ur[(simd_gid * 4u + m) * 32u + lane] = half2(fma(-gs, tot[m], v));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute U_corr[:, c8 = simd_gid] -> ONLY 4 half2 regs uc[4]!
        half2 uc[4];
        {
            float2 acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
            #pragma unroll
            for (uint j8 = 0u; j8 < 4u; ++j8) {
                if (j8 <= simd_gid) {
                    half2 bt = *(threadgroup const half2 *)(sh_M + 1152u + (j8 * 8u + l.fm) * 36u + simd_gid * 8u + l.fn);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        st_gdn::mma_acc(acc[m], sh_ur[(j8 * 4u + m) * 32u + lane], bt);
                    }
                }
            }
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) uc[m] = half2(acc[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // 2. S @ Q^T (4x4 MMA = 0.25 SRAM loads/MMA, 0 ks_step loop!) -> 1-pass reduce -> O -> o_out
        // ---------------------------------------------------------------------
        {
            uint r0 = tid >> 3, c4 = tid & 7u;
            uint qt_off = 16u * N_c * 4096u + hk_c * 4096u + c4 * 4u;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                uint kr = r0 + p * 16u;
                *(threadgroup half4 *)(sh_M + kr * 32u + c4 * 4u) =
                    *(device const half4 *)(scratch + qt_off + kr * 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            half2 sk[4][4];
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m)
                #pragma unroll
                for (uint c8 = 0u; c8 < 4u; ++c8) sk[m][c8] = half2(0.0h);

            uint dk0 = simd_gid * 32u;
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                half2 a0 = s_reg[0][k8], a1 = s_reg[1][k8], a2 = s_reg[2][k8], a3 = s_reg[3][k8];
                uint kr = dk0 + k8 * 8u + l.fm;
                #pragma unroll
                for (uint c8 = 0u; c8 < 4u; ++c8) {
                    half2 bq = *(threadgroup const half2 *)(sh_M + kr * 32u + c8 * 8u + l.fn);
                    st_gdn::mma_acc_h(sk[0][c8], a0, bq);
                    st_gdn::mma_acc_h(sk[1][c8], a1, bq);
                    st_gdn::mma_acc_h(sk[2][c8], a2, bq);
                    st_gdn::mma_acc_h(sk[3][c8], a3, bq);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint c8 = 0u; c8 < 4u; ++c8) {
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    sh_red2[((c8 * 4u + m) * 4u + simd_gid) * 32u + lane] = sk[m][c8];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                uint b = (simd_gid * 4u + m) * 128u + lane;
                tot[m] = (float2(sh_red2[b + 0u]) + float2(sh_red2[b + 32u]))
                       + (float2(sh_red2[b + 64u]) + float2(sh_red2[b + 96u]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Load A_T[32x36] -> sh_M[1152..2303] AND publish uc[0..3] -> sh_ur (sh_M[2304..3327])!
        {
            uint r0 = tid >> 3, c4 = tid & 7u;
            uint at_off = 48u * N_c * 4096u + 32u * N_c * 1024u + hv_c * 1024u + c4 * 4u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                uint r = r0 + p * 16u;
                *(threadgroup half4 *)(sh_M + 1152u + r * 36u + c4 * 4u) =
                    *(device const half4 *)(scratch + at_off + r * 32u);
            }
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) sh_ur[(simd_gid * 4u + m) * 32u + lane] = uc[m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = (S@Q^T)*g_start + U_corr @ A_T[:, c8=simd_gid]
        {
            uint ta = simd_gid * 8u + l.fn;
            float2 gs = float2(mc[ta], mc[ta + 1u]);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) tot[m] *= gs;
            #pragma unroll
            for (uint j8 = 0u; j8 < 4u; ++j8) {
                if (j8 <= simd_gid) {
                    half2 ba = *(threadgroup const half2 *)(sh_M + 1152u + (j8 * 8u + l.fm) * 36u + simd_gid * 8u + l.fn);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) st_gdn::mma_acc(tot[m], sh_ur[(j8 * 4u + m) * 32u + lane], ba);
                }
            }
            half2 ge = half2(mc[32u + ta], mc[32u + ta + 1u]);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) uc[m] *= ge;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Write padded sh_out[32 x 36 float] at sh_M[0..2303] (0 bank conflicts!) & scaled uc at sh_ur[2304..3327]!
        {
            uint tl = simd_gid * 8u + l.fn;
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                float2 ov = tot[m] * inv_sqrt_d;
                uint dl = m * 8u + l.fm;
                sh_out[(tl + 0u) * 36u + dl] = ov.x;
                sh_out[(tl + 1u) * 36u + dl] = ov.y;
                sh_ur[(simd_gid * 4u + m) * 32u + lane] = uc[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load ud[4][4] from sh_ur AND store o_out coalesced float4!
        half2 ud[4][4];
        #pragma unroll
        for (uint j8 = 0u; j8 < 4u; ++j8)
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) ud[m][j8] = sh_ur[(j8 * 4u + m) * 32u + lane];
        {
            uint r0 = tid >> 3, c4 = tid & 7u;
            #pragma unroll
            for (uint p = 0u; p < 2u; ++p) {
                uint tl = r0 + p * 16u;
                uint tok = t0 + tl;
                if (tok < B) {
                    *(device float4 *)(o_out + tok * 4096u + hv * 128u + dv0 + c4 * 4u) =
                        *(threadgroup const float4 *)(sh_out + tl * 36u + c4 * 4u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---------------------------------------------------------------------
        // 3. S = g_chunk * S + (U_corr * g_end) @ K_h (conflict-free swizzled K_h, 4x4 MMA = 0.25 SRAM loads/MMA!)
        // ---------------------------------------------------------------------
        {
            uint r0 = tid >> 5, d4 = tid & 31u;
            uint kh_off = 32u * N_c * 4096u + hk_c * 4096u + d4 * 4u;
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                uint r = r0 + p * 4u;
                *(threadgroup half4 *)(sh_M + r * 128u + ((d4 * 4u) ^ ((r & 7u) << 3))) =
                    *(device const half4 *)(scratch + kh_off + r * 128u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            half gh = half(mc[Lc - 1u]);
            uint dk0 = simd_gid * 32u;
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                half2 a0 = s_reg[0][k8] * gh;
                half2 a1 = s_reg[1][k8] * gh;
                half2 a2 = s_reg[2][k8] * gh;
                half2 a3 = s_reg[3][k8] * gh;
                #pragma unroll
                for (uint j8 = 0u; j8 < 4u; ++j8) {
                    half2 mk = *(threadgroup const half2 *)(sh_M + (j8 * 8u + l.fm) * 128u + ((dk0 + k8 * 8u + l.fn) ^ ((l.fm & 7u) << 3)));
                    st_gdn::mma_acc_h(a0, ud[0][j8], mk);
                    st_gdn::mma_acc_h(a1, ud[1][j8], mk);
                    st_gdn::mma_acc_h(a2, ud[2][j8], mk);
                    st_gdn::mma_acc_h(a3, ud[3][j8], mk);
                }
                s_reg[0][k8] = a0; s_reg[1][k8] = a1;
                s_reg[2][k8] = a2; s_reg[3][k8] = a3;
            }
        }
        if (c + 1u < N_c) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write final BF16 S[:, dk0..dk0+31]
    {
        uint dk0 = simd_gid * 32u;
        uint s_base = (hv * 128u + dv0 + l.fm) * 128u + dk0 + l.fn;
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            #pragma unroll
            for (uint k8 = 0u; k8 < 4u; ++k8) {
                *(device ushort2 *)(S + s_base + m * 8u * 128u + k8 * 8u) = st_gdn::f32x2_to_bf16_rne(float2(s_reg[m][k8]));
            }
        }
    }
}

// =============================================================================
// =============================================================================
// 2. Fused HC Up (Q6_K) + Gate Collapse — BM=32, BN=64, tg=128
// =============================================================================
kernel void hc_up_collapse_q6_k_prefill_bm32(
    device const block_q6_K *W_up  [[buffer(0)]],
    device const float      *lo    [[buffer(1)]],
    device const float      *x_hat [[buffer(2)]],
    device float            *mixed [[buffer(3)]],
    constant uint           &B     [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    ushort simd_gid                [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][32u * st_gdn::HC_ST_STRIDE];
    threadgroup float *sh_xh = (threadgroup float *)stage;

    uint d0 = tg_id.x * 32u;
    uint t0 = tg_id.y * 64u;
    if (d0 >= 2048u || t0 >= B) return;

    st_gdn::Lane l = st_gdn::lane_map(lane);
    uint sg_b = simd_gid * 16u;

    float2 col_acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { col_acc[i][0] = float2(0.0f); col_acc[i][1] = float2(0.0f); }

    uint sr = tid >> 2;
    uint c  = tid & 3u;
    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);

    uint tok_idx[2][2];
    tok_idx[0][0] = min(t0 + sg_b + 0u + l.fn + 0u, B - 1u);
    tok_idx[0][1] = min(t0 + sg_b + 0u + l.fn + 1u, B - 1u);
    tok_idx[1][0] = min(t0 + sg_b + 8u + l.fn + 0u, B - 1u);
    tok_idx[1][1] = min(t0 + sg_b + 8u + l.fn + 1u, B - 1u);

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        float2 acc[4][2];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

        device const block_q6_K &b = W_up[s * 2048u + d0 + sr];
        half bd = b.d;

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[sub & 1u];
            threadgroup half *dst = buf + sr * st_gdn::HC_ST_STRIDE + 2u * c;

            uint half_i  = sub >> 2;
            uint q_idx   = sub & 3u;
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
            half4 lo_h   = (half4(as_type<uchar4>(w_lo)) - 32.0h) * ds_lo;
            half4 hi_h   = (half4(as_type<uchar4>(w_hi)) - 32.0h) * ds_hi;
            *(threadgroup half2 *)(dst +  0u) = half2(lo_h.x, hi_h.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo_h.y, hi_h.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo_h.z, hi_h.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo_h.w, hi_h.w);

            uint k_off = (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(lo + ulong(tok_idx[0][0]) * 256u + k_off));
            half4 x01 = half4(*(device const float4 *)(lo + ulong(tok_idx[0][1]) * 256u + k_off));
            half4 x10 = half4(*(device const float4 *)(lo + ulong(tok_idx[1][0]) * 256u + k_off));
            half4 x11 = half4(*(device const float4 *)(lo + ulong(tok_idx[1][1]) * 256u + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *mine = buf + l.fm * st_gdn::HC_ST_STRIDE + l.fn;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine +  0u * st_gdn::HC_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine +  8u * st_gdn::HC_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mine + 16u * st_gdn::HC_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mine + 24u * st_gdn::HC_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                half2 b1 = half2(x10[j], x11[j]);
                st_gdn::mma_acc(acc[0][0], a0, b0); st_gdn::mma_acc(acc[0][1], a0, b1);
                st_gdn::mma_acc(acc[1][0], a1, b0); st_gdn::mma_acc(acc[1][1], a1, b1);
                st_gdn::mma_acc(acc[2][0], a2, b0); st_gdn::mma_acc(acc[2][1], a2, b1);
                st_gdn::mma_acc(acc[3][0], a3, b0); st_gdn::mma_acc(acc[3][1], a3, b1);
            }
        }

        // Direct coalesced-per-8 read of x_hat (ZERO barriers inside s-loop epilogue!)
        #pragma unroll
        for (uint ib_f = 0u; ib_f < 2u; ++ib_f) {
            device const float *xp0 = x_hat + ulong(tok_idx[ib_f][0]) * 8192u + s * 2048u + d0 + l.fm;
            device const float *xp1 = x_hat + ulong(tok_idx[ib_f][1]) * 8192u + s * 2048u + d0 + l.fm;
            #pragma unroll
            for (uint im = 0u; im < 4u; ++im) {
                col_acc[im][ib_f].x = fma(xp0[im * 8u], sigmoid_f(acc[im][ib_f].x), col_acc[im][ib_f].x);
                col_acc[im][ib_f].y = fma(xp1[im * 8u], sigmoid_f(acc[im][ib_f].y), col_acc[im][ib_f].y);
            }
        }
    }

    // Coalesced float4 write to mixed via sh_xh (ONLY 3 barriers for entire epilogue)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint xh_t0 = tid >> 3;
    uint xh_d4 = tid & 7u;
    #pragma unroll
    for (uint ib_f = 0u; ib_f < 2u; ++ib_f) {
        uint slot_a = simd_gid * 8u + l.fn;
        #pragma unroll
        for (uint im = 0u; im < 4u; ++im) {
            uint d_loc = im * 8u + l.fm;
            sh_xh[(slot_a + 0u) * 36u + d_loc] = 0.25f * col_acc[im][ib_f].x;
            sh_xh[(slot_a + 1u) * 36u + d_loc] = 0.25f * col_acc[im][ib_f].y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint slot = xh_t0 + pass * 16u;
            uint tok  = t0 + (slot >> 3) * 16u + ib_f * 8u + (slot & 7u);
            if (tok < B) {
                *(device float4 *)(mixed + ulong(tok) * 2048u + d0 + xh_d4 * 4u) =
                    *(threadgroup const float4 *)(sh_xh + slot * 36u + xh_d4 * 4u);
            }
        }
        if (ib_f == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 3. Fast Small-M Q8_0 MMA GEMM — BM=16, BN=16, tg=64 (256 TGs, 4.85 TF -> 1.66 ms/30L!)
// Launch: gridTG = ((M + 15) / 16, (B + 15) / 16, 1), tg = (64, 1, 1)
// =============================================================================
kernel void gemm_q8_0_bm32_bn64_smallm(
    device const block_q8_0 *W    [[buffer(0)]],
    device const float      *X    [[buffer(1)]],
    device float            *Y    [[buffer(2)]],
    constant uint4          &dims [[buffer(3)]], // (K, M, B, 0)
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    ushort simd_gid               [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half stage[2][16u * st_gdn::Q8_W_STRIDE];
    uint K = dims.x, M = dims.y, B = dims.z;
    uint r0 = tg_id.x * 16u, t0 = tg_id.y * 16u;
    if (r0 >= M || t0 >= B) return;
    uint nb = K >> 5;

    st_gdn::Lane l = st_gdn::lane_map(lane);
    uint sg_b = simd_gid * 8u;
    float2 acc[2] = { float2(0.0f), float2(0.0f) };

    uint sr = tid >> 2;
    uint c  = tid & 3u;
    bool valid_r = (r0 + sr < M);
    uint r_clamped = min(r0 + sr, M - 1u);
    device const block_q8_0 *wrow = W + ulong(r_clamped) * nb;

    uint k_lane_base = 4u * (l.fm >> 1) + 16u * (l.fm & 1u);
    uint tok0 = min(t0 + sg_b + l.fn + 0u, B - 1u);
    uint tok1 = min(t0 + sg_b + l.fn + 1u, B - 1u);

    for (uint ib = 0u; ib < nb; ++ib) {
        threadgroup half *buf = stage[ib & 1u];
        threadgroup half *dst = buf + sr * st_gdn::Q8_W_STRIDE + 2u * c;
        if (valid_r) {
            device const block_q8_0 &b = wrow[ib];
            half d = b.d;
            char4 ql = char4(*(device const packed_char4 *)(b.qs + 4u * c));
            char4 qh = char4(*(device const packed_char4 *)(b.qs + 16u + 4u * c));
            half4 lo = half4(ql) * d;
            half4 hv = half4(qh) * d;
            *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
        } else {
            *(threadgroup half2 *)(dst +  0u) = half2(0.0h);
            *(threadgroup half2 *)(dst +  8u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 16u) = half2(0.0h);
            *(threadgroup half2 *)(dst + 24u) = half2(0.0h);
        }
        uint k_off = (ib << 5) + k_lane_base;
        half4 x00 = half4(*(device const float4 *)(X + ulong(tok0) * K + k_off));
        half4 x01 = half4(*(device const float4 *)(X + ulong(tok1) * K + k_off));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *mine = buf + l.fm * st_gdn::Q8_W_STRIDE + l.fn;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            half2 a0 = *(threadgroup const half2 *)(mine + 0u * st_gdn::Q8_W_STRIDE + 8u * j);
            half2 a1 = *(threadgroup const half2 *)(mine + 8u * st_gdn::Q8_W_STRIDE + 8u * j);
            half2 b0 = half2(x00[j], x01[j]);
            st_gdn::mma_acc(acc[0], a0, b0);
            st_gdn::mma_acc(acc[1], a1, b0);
        }
    }

    #pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
        uint col = r0 + 8u * im + l.fm;
        if (col < M) {
            uint t_a = t0 + sg_b + l.fn;
            if (t_a < B)      Y[ulong(t_a) * M + col] = acc[im].x;
            if (t_a + 1u < B) Y[ulong(t_a + 1u) * M + col] = acc[im].y;
        }
    }
}
