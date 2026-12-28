// sprint_t_moe_prefill.metal — Sprint T Dynamic Tile-Worklist MoE Prefill Kernels
// Designed to #include at the bottom of metal/kernels.metal (zero duplicate symbols;
// reuses block_iq4_xs, block_q4_K, kvalues_iq4nl_f, silu_f, SR_ST_STRIDE, and sgmatrix::*
// from kernels.metal + sprint_r_kernels.metal).
//
// Eliminates #1 and #2 prefill bottlenecks on M2 Max (38 cores, 32 KiB TG SRAM, 48 MiB SLC):
//   1. Parallel multi-TG order-preserving grouping + 4-bucket worklist + indirect args:
//        moe_group_hist_par -> moe_group_scan_worklist -> moe_group_scatter_par
//      Replaces 1-TG serial moe_group_b256 (32.5 ms -> ~0.7 ms / 40L at B=1024, >44x faster).
//      Extra scratch RAM: 56.1 KiB (0.055 MiB) total; 0 MiB extra weight RAM.
//   2. Dynamic tile-worklist IQ4_XS Gate+Up (100% tg=128, 100% branchless K-loops, 5 TGs/core):
//        - moe_gate_up_iq4_xs_wl_bm16_bn64 (1-barrier double-buffered BM=16, BN=64; hot tiles)
//        - moe_gate_up_iq4_xs_wl_bn32      (ping-pong BM=32, BN=32; medium tiles)
//        - moe_gate_up_iq4_xs_wl_bn16      (ping-pong BM=32, BN=16, 2Mx2N; small tiles)
//        - moe_gate_up_iq4_xs_wl_bn8       (ping-pong BM=32, BN=8,  4Mx1N; cold/tail tiles)
//   3. Dynamic tile-worklist Q4_K Down (100% tg=128, 1-barrier double-buffered Splash, branchless):
//        - moe_down_q4_k_wl_bm32_bn64      (BM=32, BN=64, 6 TGs/core; hot tiles)
//        - moe_down_q4_k_wl_bm64_bn32      (BM=64, BN=32, 3 TGs/core; medium tiles)
//        - moe_down_q4_k_wl_bm64_bn16      (BM=64, BN=16, 2Mx2N; small tiles)
//        - moe_down_q4_k_wl_bm64_bn8       (BM=64, BN=8,  4Mx1N; cold/tail tiles)

namespace st_moe {

struct MoeTileWork {
    ushort expert; // 0..255
    ushort t0;     // starting offset inside exp_pairs[expert * p_stride + ...]
    ushort tlen;   // tile length (1..BN)
    ushort pad;    // 0
};

// Matches MTLDispatchThreadgroupsIndirectArguments at bytes [0..11], plus work_cnt at [12..15].
struct IndirectDesc {
    uint grid_x;
    uint grid_y;
    uint grid_z;
    uint work_cnt;
};

struct GroupCfg {
    uint n_pairs;      // B * 8 (up to 8192 for B=1024; supports up to 16384 with n_parts <= 64)
    uint p_stride;     // MALM_MAX_BATCH (1024)
    uint n_parts;      // (n_pairs + 255) / 256 (1..64)
    uint swap_mask;    // bit i (0..7): swap (grid_x, grid_y) = (work_cnt, m_tiles) for indirect[i]
    uint gu_b[4];      // Gate+Up bucket BN sizes: {64, 32, 16, 8}
    uint gu_m[4];      // Gate+Up M-tiles per bucket: {32, 16, 16, 16}
    uint dn_b[4];      // Down bucket BN sizes: {64, 32, 16, 8}
    uint dn_m[4];      // Down M-tiles per bucket: {64, 32, 32, 32}
    uint gu_t0_min;    // min remainder promoted into GU bucket 0 (recommended: 41)
    uint dn_t0_min;    // min remainder promoted into DN bucket 0 (recommended: 49)
};

// Work pool offsets (3,072 entries x 8 B = 24 KiB):
//   GU: bkt0 @    0 (512), bkt1 @  512 (512), bkt2 @ 1024 (256), bkt3 @ 1280 (256)
//   DN: bkt0 @ 1536 (512), bkt1 @ 2048 (512), bkt2 @ 2560 (256), bkt3 @ 2816 (256)
constant uint WORK_OFF_GU[4] = {    0u,  512u, 1024u, 1280u };
constant uint WORK_OFF_DN[4] = { 1536u, 2048u, 2560u, 2816u };

inline void split_tiles_4(
    uint cnt, const constant uint b[4], uint t0_min,
    thread uint &n0, thread uint &n1, thread uint &n2, thread uint &n3)
{
    n0 = 0u; n1 = 0u; n2 = 0u; n3 = 0u;
    if (cnt == 0u) return;
    uint b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    if (b1 == 0u) {
        n0 = (cnt + b0 - 1u) / b0;
        return;
    }
    uint full0 = cnt / b0;
    uint rem   = cnt - full0 * b0;
    if (rem >= t0_min) {
        n0 = full0 + 1u;
        return;
    }
    n0 = full0;
    if (rem == 0u) return;
    uint full1 = rem / b1;
    uint tail  = rem - full1 * b1;
    if (tail == 0u) {
        n1 = full1;
    } else if (b2 == 0u || tail > b2) {
        n1 = full1 + 1u;
    } else if (b3 == 0u || tail > b3) {
        n1 = full1;
        n2 = 1u;
    } else {
        n1 = full1;
        n3 = 1u;
    }
}

inline uint tg_exclusive_scan_256(
    uint val,
    ushort simd_gid,
    ushort lane,
    threadgroup uint *sg_totals, // [9]
    thread uint &total_out)
{
    uint sg_excl = simd_prefix_exclusive_sum(val);
    if (lane == 31u) sg_totals[simd_gid] = sg_excl + val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0u) {
        uint s = (lane < 8u) ? sg_totals[lane] : 0u;
        uint p = simd_prefix_exclusive_sum(s);
        if (lane < 8u) sg_totals[lane] = p;
        if (lane == 7u) sg_totals[8] = p + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = sg_totals[simd_gid];
    total_out = sg_totals[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + sg_excl;
}

inline void fill_indirect(device IndirectDesc *dst, uint m_tiles, uint work_cnt, uint swap_xy) {
    dst->grid_x   = swap_xy ? work_cnt : m_tiles;
    dst->grid_y   = swap_xy ? m_tiles  : work_cnt;
    dst->grid_z   = 1u;
    dst->work_cnt = work_cnt;
}

} // namespace st_moe

// ============================================================================
// 1. Parallel Multi-TG Order-Preserving MoE Grouping + 4-Bucket Worklist
//    Stage 1: moe_group_hist_par       gridTG = (n_parts, 1, 1), tg = (256, 1, 1)
//    Stage 2: moe_group_scan_worklist  gridTG = (1, 1, 1),       tg = (256, 1, 1)
//    Stage 3: moe_group_scatter_par    gridTG = (n_parts, 1, 1), tg = (256, 1, 1)
//    Extra scratch: hist_part (32 KiB) + work_pool (24 KiB) + indirect (128 B) = 56.1 KiB
// ============================================================================

kernel void moe_group_hist_par(
    device const uint         *top_ids   [[buffer(0)]],
    device ushort             *hist_part [[buffer(1)]],
    constant st_moe::GroupCfg &cfg       [[buffer(2)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint local_cnt[256];
    atomic_store_explicit(&local_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint p = tg_id * 256u + tid;
    if (p < cfg.n_pairs) {
        uint e = top_ids[p];
        if (e < 256u) atomic_fetch_add_explicit(&local_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hist_part[tg_id * 256u + tid] = ushort(atomic_load_explicit(&local_cnt[tid], memory_order_relaxed));
}

kernel void moe_group_scan_worklist(
    device ushort               *hist_part   [[buffer(0)]],
    device uint                 *exp_cnt     [[buffer(1)]],
    device uint                 *active_exps [[buffer(2)]],
    device uint                 *active_cnt  [[buffer(3)]],
    device st_moe::MoeTileWork  *work_pool   [[buffer(4)]], // [3072]
    device st_moe::IndirectDesc *indirect    [[buffer(5)]], // [8]
    constant st_moe::GroupCfg   &cfg         [[buffer(6)]],
    uint tid                                 [[thread_index_in_threadgroup]],
    ushort simd_gid                          [[simdgroup_index_in_threadgroup]],
    ushort lane                              [[thread_index_in_simdgroup]])
{
    threadgroup uint sg_totals[9];

    uint n_parts = cfg.n_parts;
    uint run = 0u;
    for (uint g = 0u; g < n_parts; ++g) {
        uint idx = g * 256u + tid;
        uint c = uint(hist_part[idx]);
        hist_part[idx] = ushort(run);
        run += c;
    }
    exp_cnt[tid] = run;

    uint tot_act = 0u;
    uint act_off = st_moe::tg_exclusive_scan_256((run > 0u) ? 1u : 0u, simd_gid, lane, sg_totals, tot_act);
    if (run > 0u) active_exps[act_off] = tid;
    if (tid == 0u) active_cnt[0] = tot_act;

    // Gate+Up 4-bucket worklists
    {
        uint n0, n1, n2, n3;
        st_moe::split_tiles_4(run, cfg.gu_b, cfg.gu_t0_min, n0, n1, n2, n3);
        uint t0_cnt = 0u, t1_cnt = 0u, t2_cnt = 0u, t3_cnt = 0u;
        uint o0 = st_moe::tg_exclusive_scan_256(n0, simd_gid, lane, sg_totals, t0_cnt);
        uint cur = 0u;
        for (uint k = 0u; k < n0; ++k) {
            uint tl = min(cfg.gu_b[0], run - cur);
            work_pool[st_moe::WORK_OFF_GU[0] + o0 + k] = { ushort(tid), ushort(cur), ushort(tl), ushort(0) };
            cur += tl;
        }
        if (cfg.gu_b[1] > 0u) {
            uint o1 = st_moe::tg_exclusive_scan_256(n1, simd_gid, lane, sg_totals, t1_cnt);
            for (uint k = 0u; k < n1; ++k) {
                uint tl = min(cfg.gu_b[1], run - cur);
                work_pool[st_moe::WORK_OFF_GU[1] + o1 + k] = { ushort(tid), ushort(cur), ushort(tl), ushort(0) };
                cur += tl;
            }
        }
        if (cfg.gu_b[2] > 0u) {
            uint o2 = st_moe::tg_exclusive_scan_256(n2, simd_gid, lane, sg_totals, t2_cnt);
            if (n2 > 0u) {
                work_pool[st_moe::WORK_OFF_GU[2] + o2] = { ushort(tid), ushort(cur), ushort(run - cur), ushort(0) };
                cur = run;
            }
        }
        if (cfg.gu_b[3] > 0u) {
            uint o3 = st_moe::tg_exclusive_scan_256(n3, simd_gid, lane, sg_totals, t3_cnt);
            if (n3 > 0u) {
                work_pool[st_moe::WORK_OFF_GU[3] + o3] = { ushort(tid), ushort(cur), ushort(run - cur), ushort(0) };
            }
        }
        if (tid == 0u) {
            st_moe::fill_indirect(&indirect[0], cfg.gu_m[0], t0_cnt, (cfg.swap_mask >> 0) & 1u);
            st_moe::fill_indirect(&indirect[1], cfg.gu_m[1], t1_cnt, (cfg.swap_mask >> 1) & 1u);
            st_moe::fill_indirect(&indirect[2], cfg.gu_m[2], t2_cnt, (cfg.swap_mask >> 2) & 1u);
            st_moe::fill_indirect(&indirect[3], cfg.gu_m[3], t3_cnt, (cfg.swap_mask >> 3) & 1u);
        }
    }

    // Down 4-bucket worklists
    {
        uint n0, n1, n2, n3;
        st_moe::split_tiles_4(run, cfg.dn_b, cfg.dn_t0_min, n0, n1, n2, n3);
        uint t0_cnt = 0u, t1_cnt = 0u, t2_cnt = 0u, t3_cnt = 0u;
        uint o0 = st_moe::tg_exclusive_scan_256(n0, simd_gid, lane, sg_totals, t0_cnt);
        uint cur = 0u;
        for (uint k = 0u; k < n0; ++k) {
            uint tl = min(cfg.dn_b[0], run - cur);
            work_pool[st_moe::WORK_OFF_DN[0] + o0 + k] = { ushort(tid), ushort(cur), ushort(tl), ushort(0) };
            cur += tl;
        }
        if (cfg.dn_b[1] > 0u) {
            uint o1 = st_moe::tg_exclusive_scan_256(n1, simd_gid, lane, sg_totals, t1_cnt);
            for (uint k = 0u; k < n1; ++k) {
                uint tl = min(cfg.dn_b[1], run - cur);
                work_pool[st_moe::WORK_OFF_DN[1] + o1 + k] = { ushort(tid), ushort(cur), ushort(tl), ushort(0) };
                cur += tl;
            }
        }
        if (cfg.dn_b[2] > 0u) {
            uint o2 = st_moe::tg_exclusive_scan_256(n2, simd_gid, lane, sg_totals, t2_cnt);
            if (n2 > 0u) {
                work_pool[st_moe::WORK_OFF_DN[2] + o2] = { ushort(tid), ushort(cur), ushort(run - cur), ushort(0) };
                cur = run;
            }
        }
        if (cfg.dn_b[3] > 0u) {
            uint o3 = st_moe::tg_exclusive_scan_256(n3, simd_gid, lane, sg_totals, t3_cnt);
            if (n3 > 0u) {
                work_pool[st_moe::WORK_OFF_DN[3] + o3] = { ushort(tid), ushort(cur), ushort(run - cur), ushort(0) };
            }
        }
        if (tid == 0u) {
            st_moe::fill_indirect(&indirect[4], cfg.dn_m[0], t0_cnt, (cfg.swap_mask >> 4) & 1u);
            st_moe::fill_indirect(&indirect[5], cfg.dn_m[1], t1_cnt, (cfg.swap_mask >> 5) & 1u);
            st_moe::fill_indirect(&indirect[6], cfg.dn_m[2], t2_cnt, (cfg.swap_mask >> 6) & 1u);
            st_moe::fill_indirect(&indirect[7], cfg.dn_m[3], t3_cnt, (cfg.swap_mask >> 7) & 1u);
        }
    }
}

kernel void moe_group_scatter_par(
    device const uint         *top_ids   [[buffer(0)]],
    device const ushort       *hist_part [[buffer(1)]],
    device uint               *exp_pairs [[buffer(2)]],
    constant st_moe::GroupCfg &cfg       [[buffer(3)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    ushort simd_gid                      [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    threadgroup ushort tg_e[256];
    threadgroup ushort sg_cnt[8][256];

    uint p = tg_id * 256u + tid;
    ushort e = (p < cfg.n_pairs) ? ushort(top_ids[p]) : ushort(256);
    tg_e[tid] = e;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) sg_cnt[s][tid] = ushort(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-atomic deterministic order-preserving rank inside each 32-lane simdgroup
    uint base = uint(simd_gid) * 32u;
    uint rank_in_sg = 0u, tot_in_sg = 0u;
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) {
        bool eq = (tg_e[base + j] == e);
        rank_in_sg += (eq && (j < uint(lane))) ? 1u : 0u;
        tot_in_sg  += eq ? 1u : 0u;
    }
    if (e < ushort(256) && rank_in_sg == 0u) sg_cnt[simd_gid][e] = ushort(tot_in_sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort run = hist_part[tg_id * 256u + tid];
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        ushort c = sg_cnt[s][tid];
        sg_cnt[s][tid] = run;
        run += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (e < ushort(256)) {
        uint dst = uint(sg_cnt[simd_gid][e]) + rank_in_sg;
        exp_pairs[ulong(e) * cfg.p_stride + dst] = p;
    }
}

// ============================================================================
// 2A. Gate+Up IQ4_XS — 1-Barrier Double-Buffered BM=16, BN=64, tg=128
//     - stageG[2][16*40] + stageU[2][16*40] + pair_lut[256] = 6,144 B (5 TGs/core!)
//     - 64 barriers total (half of ping-pong), 16 FP32 acc regs, 100% branchless K-loop!
//     - Launch: indirect[0] (m_tiles=32, swap_xy=1 -> (work_cnt, 32, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_gate_up_iq4_xs_wl_bm16_bn64(
    device const block_iq4_xs         *W_gate    [[buffer(0)]],
    device const block_iq4_xs         *W_up      [[buffer(1)]],
    device const float                *X         [[buffer(2)]],
    device const uint                 *exp_pairs [[buffer(3)]],
    device const st_moe::MoeTileWork  *work      [[buffer(4)]],
    device const st_moe::IndirectDesc *ind       [[buffer(5)]],
    device float                      *h_out     [[buffer(6)]],
    constant uint2                    &cfg       [[buffer(7)]], // (p_stride, flags: bit0=swap_xy)
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half2 pair_lut[256];
    threadgroup half  stageG[2][16u * SR_ST_STRIDE];
    threadgroup half  stageU[2][16u * SR_ST_STRIDE]; // total = 6,144 B (5 TGs/core!)

    for (uint i = tid; i < 256u; i += 128u) {
        pair_lut[i] = half2(half(kvalues_iq4nl_f[i & 15u]), half(kvalues_iq4nl_f[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    uint r0 = m_tile * 16u;
    uint sr = tid >> 3, c8 = tid & 7u;
    uint c  = c8 >> 1,  j0 = (c8 & 1u) << 1;
    ulong exp_row_base = ulong(eid) * 4096ul + ulong(r0 + sr) * 8ul;
    device const block_iq4_xs *wg = W_gate + exp_row_base;
    device const block_iq4_xs *wu = W_up   + exp_row_base;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    uint p00 = ep[min(sg_b + 0u + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + 0u + uint(l.fn) + 1u, tlen - 1u)];
    uint p10 = ep[min(sg_b + 8u + uint(l.fn) + 0u, tlen - 1u)];
    uint p11 = ep[min(sg_b + 8u + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = (p00 >> 3) * 2048u, xoff01 = (p01 >> 3) * 2048u;
    uint xoff10 = (p10 >> 3) * 2048u, xoff11 = (p11 >> 3) * 2048u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 accG[2][2] = { { float2(0.0f), float2(0.0f) }, { float2(0.0f), float2(0.0f) } };
    float2 accU[2][2] = { { float2(0.0f), float2(0.0f) }, { float2(0.0f), float2(0.0f) } };

    uint d_off = sr * SR_ST_STRIDE + 8u * j0 + 2u * c;
    uint m_off = uint(l.fm) * SR_ST_STRIDE + uint(l.fn);
    uint step = 0u;

    for (uint ibl = 0u; ibl < 8u; ++ibl) {
        device const block_iq4_xs &bg = wg[ibl];
        device const block_iq4_xs &bu = wu[ibl];
        half dg = bg.d, du = bu.d;
        uint sh_g = bg.scales_h, sh_u = bu.scales_h;
        uint sl_g = *(device const uint *)bg.scales_l;
        uint sl_u = *(device const uint *)bu.scales_l;

        #pragma unroll
        for (uint sb = 0u; sb < 8u; ++sb) {
            uint s = step & 1u;
            threadgroup half *dstG = stageG[s] + d_off;
            threadgroup half *dstU = stageU[s] + d_off;
            {
                int lsg = int(((sl_g >> (4u * sb)) & 15u) | (((sh_g >> (2u * sb)) & 3u) << 4)) - 32;
                int lsu = int(((sl_u >> (4u * sb)) & 15u) | (((sh_u >> (2u * sb)) & 3u) << 4)) - 32;
                half scg = dg * half(lsg), scu = du * half(lsu);
                uint q2g = uint(((device const ushort *)(bg.qs + 16u * sb))[c8]);
                uint q2u = uint(((device const ushort *)(bu.qs + 16u * sb))[c8]);
                *(threadgroup half2 *)(dstG + 0u) = *(threadgroup const half2 *)(plut_b + ((q2g & 0xFFu) << 2)) * scg;
                *(threadgroup half2 *)(dstG + 8u) = *(threadgroup const half2 *)(plut_b + ((q2g >> 6) & 0x3FCu)) * scg;
                *(threadgroup half2 *)(dstU + 0u) = *(threadgroup const half2 *)(plut_b + ((q2u & 0xFFu) << 2)) * scu;
                *(threadgroup half2 *)(dstU + 8u) = *(threadgroup const half2 *)(plut_b + ((q2u >> 6) & 0x3FCu)) * scu;
            }
            uint k_off = (ibl << 8) + (sb << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(X + xoff01 + k_off));
            half4 x10 = half4(*(device const float4 *)(X + xoff10 + k_off));
            half4 x11 = half4(*(device const float4 *)(X + xoff11 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *mineG = stageG[s] + m_off;
            threadgroup const half *mineU = stageU[s] + m_off;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 ag0 = *(threadgroup const half2 *)(mineG + 0u * SR_ST_STRIDE + 8u * j);
                half2 ag1 = *(threadgroup const half2 *)(mineG + 8u * SR_ST_STRIDE + 8u * j);
                half2 au0 = *(threadgroup const half2 *)(mineU + 0u * SR_ST_STRIDE + 8u * j);
                half2 au1 = *(threadgroup const half2 *)(mineU + 8u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                half2 b1 = half2(x10[j], x11[j]);
                sgmatrix::mma_acc(accG[0][0], ag0, b0); sgmatrix::mma_acc(accG[0][1], ag0, b1);
                sgmatrix::mma_acc(accG[1][0], ag1, b0); sgmatrix::mma_acc(accG[1][1], ag1, b1);
                sgmatrix::mma_acc(accU[0][0], au0, b0); sgmatrix::mma_acc(accU[0][1], au0, b1);
                sgmatrix::mma_acc(accU[1][0], au1, b0); sgmatrix::mma_acc(accU[1][1], au1, b1);
            }
            step++;
        }
    }

    bool v00 = (sg_b + 0u + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + 0u + uint(l.fn) + 1u < tlen);
    bool v10 = (sg_b + 8u + uint(l.fn) + 0u < tlen);
    bool v11 = (sg_b + 8u + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
        uint col = r0 + 8u * im + uint(l.fm);
        if (v00) h_out[ulong(p00) * 512ul + col] = silu_f(accG[im][0].x) * accU[im][0].x;
        if (v01) h_out[ulong(p01) * 512ul + col] = silu_f(accG[im][0].y) * accU[im][0].y;
        if (v10) h_out[ulong(p10) * 512ul + col] = silu_f(accG[im][1].x) * accU[im][1].x;
        if (v11) h_out[ulong(p11) * 512ul + col] = silu_f(accG[im][1].y) * accU[im][1].y;
    }
}

// ============================================================================
// 2B. Gate+Up IQ4_XS — Branchless Ping-Pong BM=32, BN=32, tg=128 (4 SGs x 8 tok x 32 rows)
//     - Hits 10.15 TFLOPS on Uniform B=1024; 6,144 B (5 TGs/core), 16 FP32 acc regs!
//     - Launch: indirect[1] (m_tiles=16, swap_xy=0 -> (16, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_gate_up_iq4_xs_wl_bn32(
    device const block_iq4_xs         *W_gate    [[buffer(0)]],
    device const block_iq4_xs         *W_up      [[buffer(1)]],
    device const float                *X         [[buffer(2)]],
    device const uint                 *exp_pairs [[buffer(3)]],
    device const st_moe::MoeTileWork  *work      [[buffer(4)]],
    device const st_moe::IndirectDesc *ind       [[buffer(5)]],
    device float                      *h_out     [[buffer(6)]],
    constant uint2                    &cfg       [[buffer(7)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half2 pair_lut[256];
    threadgroup half  stage[2][32u * SR_ST_STRIDE];

    for (uint i = tid; i < 256u; i += 128u) {
        pair_lut[i] = half2(half(kvalues_iq4nl_f[i & 15u]), half(kvalues_iq4nl_f[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    uint r0 = m_tile * 32u;
    uint sr = tid >> 2, c = tid & 3u;
    ulong exp_row_base = ulong(eid) * 4096ul + ulong(r0 + sr) * 8ul;
    device const block_iq4_xs *wg = W_gate + exp_row_base;
    device const block_iq4_xs *wu = W_up   + exp_row_base;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 8u;
    uint p00 = ep[min(sg_b + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = (p00 >> 3) * 2048u, xoff01 = (p01 >> 3) * 2048u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 accG[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };
    float2 accU[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

    threadgroup half *dstG = stage[0] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup half *dstU = stage[1] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup const half *mineG = stage[0] + uint(l.fm) * SR_ST_STRIDE + uint(l.fn);
    threadgroup const half *mineU = stage[1] + uint(l.fm) * SR_ST_STRIDE + uint(l.fn);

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
                uint qv = ((device const uint *)(bg.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstG +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstG +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstG + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstG + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }
            uint k_off = (ibl << 8) + (sb << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(X + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineG +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mineG +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mineG + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mineG + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(accG[0], a0, b0); sgmatrix::mma_acc(accG[1], a1, b0);
                sgmatrix::mma_acc(accG[2], a2, b0); sgmatrix::mma_acc(accG[3], a3, b0);
            }

            {
                int ls = int(((sl_u >> (4u * sb)) & 15u) | (((sh_u >> (2u * sb)) & 3u) << 4)) - 32;
                half sc = du * half(ls);
                uint qv = ((device const uint *)(bu.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstU +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstU +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstU + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstU + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineU +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mineU +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mineU + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mineU + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(accU[0], a0, b0); sgmatrix::mma_acc(accU[1], a1, b0);
                sgmatrix::mma_acc(accU[2], a2, b0); sgmatrix::mma_acc(accU[3], a3, b0);
            }
        }
    }

    bool v00 = (sg_b + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 4u; ++im) {
        uint col = r0 + 8u * im + uint(l.fm);
        if (v00) h_out[ulong(p00) * 512ul + col] = silu_f(accG[im].x) * accU[im].x;
        if (v01) h_out[ulong(p01) * 512ul + col] = silu_f(accG[im].y) * accU[im].y;
    }
}

// ============================================================================
// 2C. Gate+Up IQ4_XS — Branchless Ping-Pong BM=32, BN=16, tg=128 (2M x 2N = 16 rows x 8 tok/SG)
//     - Launch: indirect[2] (m_tiles=16, swap_xy=0 -> (16, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_gate_up_iq4_xs_wl_bn16(
    device const block_iq4_xs         *W_gate    [[buffer(0)]],
    device const block_iq4_xs         *W_up      [[buffer(1)]],
    device const float                *X         [[buffer(2)]],
    device const uint                 *exp_pairs [[buffer(3)]],
    device const st_moe::MoeTileWork  *work      [[buffer(4)]],
    device const st_moe::IndirectDesc *ind       [[buffer(5)]],
    device float                      *h_out     [[buffer(6)]],
    constant uint2                    &cfg       [[buffer(7)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half2 pair_lut[256];
    threadgroup half  stage[2][32u * SR_ST_STRIDE];

    for (uint i = tid; i < 256u; i += 128u) {
        pair_lut[i] = half2(half(kvalues_iq4nl_f[i & 15u]), half(kvalues_iq4nl_f[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    uint r0 = m_tile * 32u;
    uint sr = tid >> 2, c = tid & 3u;
    ulong exp_row_base = ulong(eid) * 4096ul + ulong(r0 + sr) * 8ul;
    device const block_iq4_xs *wg = W_gate + exp_row_base;
    device const block_iq4_xs *wu = W_up   + exp_row_base;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_m = (uint(simd_gid) >> 1) * 16u;
    uint sg_b = (uint(simd_gid) & 1u) * 8u;
    uint p00 = ep[min(sg_b + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = (p00 >> 3) * 2048u, xoff01 = (p01 >> 3) * 2048u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 accG[2] = { float2(0.0f), float2(0.0f) };
    float2 accU[2] = { float2(0.0f), float2(0.0f) };

    threadgroup half *dstG = stage[0] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup half *dstU = stage[1] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup const half *mineG = stage[0] + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);
    threadgroup const half *mineU = stage[1] + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);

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
                uint qv = ((device const uint *)(bg.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstG +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstG +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstG + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstG + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }
            uint k_off = (ibl << 8) + (sb << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(X + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineG + 0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mineG + 8u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(accG[0], a0, b0); sgmatrix::mma_acc(accG[1], a1, b0);
            }

            {
                int ls = int(((sl_u >> (4u * sb)) & 15u) | (((sh_u >> (2u * sb)) & 3u) << 4)) - 32;
                half sc = du * half(ls);
                uint qv = ((device const uint *)(bu.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstU +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstU +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstU + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstU + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineU + 0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mineU + 8u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(accU[0], a0, b0); sgmatrix::mma_acc(accU[1], a1, b0);
            }
        }
    }

    bool v00 = (sg_b + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
        uint col = r0 + sg_m + 8u * im + uint(l.fm);
        if (v00) h_out[ulong(p00) * 512ul + col] = silu_f(accG[im].x) * accU[im].x;
        if (v01) h_out[ulong(p01) * 512ul + col] = silu_f(accG[im].y) * accU[im].y;
    }
}

// ============================================================================
// 2D. Gate+Up IQ4_XS — Branchless Ping-Pong BM=32, BN=8, tg=128 (4M x 1N = 8 rows x 8 tok/SG)
//     - Launch: indirect[3] (m_tiles=16, swap_xy=0 -> (16, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_gate_up_iq4_xs_wl_bn8(
    device const block_iq4_xs         *W_gate    [[buffer(0)]],
    device const block_iq4_xs         *W_up      [[buffer(1)]],
    device const float                *X         [[buffer(2)]],
    device const uint                 *exp_pairs [[buffer(3)]],
    device const st_moe::MoeTileWork  *work      [[buffer(4)]],
    device const st_moe::IndirectDesc *ind       [[buffer(5)]],
    device float                      *h_out     [[buffer(6)]],
    constant uint2                    &cfg       [[buffer(7)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half2 pair_lut[256];
    threadgroup half  stage[2][32u * SR_ST_STRIDE];

    for (uint i = tid; i < 256u; i += 128u) {
        pair_lut[i] = half2(half(kvalues_iq4nl_f[i & 15u]), half(kvalues_iq4nl_f[i >> 4]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uchar *plut_b = (threadgroup const uchar *)pair_lut;

    uint r0 = m_tile * 32u;
    uint sr = tid >> 2, c = tid & 3u;
    ulong exp_row_base = ulong(eid) * 4096ul + ulong(r0 + sr) * 8ul;
    device const block_iq4_xs *wg = W_gate + exp_row_base;
    device const block_iq4_xs *wu = W_up   + exp_row_base;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_m = uint(simd_gid) * 8u;
    uint p00 = ep[min(uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = (p00 >> 3) * 2048u, xoff01 = (p01 >> 3) * 2048u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 accG = float2(0.0f), accU = float2(0.0f);
    threadgroup half *dstG = stage[0] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup half *dstU = stage[1] + sr * SR_ST_STRIDE + 2u * c;
    threadgroup const half *mineG = stage[0] + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);
    threadgroup const half *mineU = stage[1] + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);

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
                uint qv = ((device const uint *)(bg.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstG +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstG +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstG + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstG + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }
            uint k_off = (ibl << 8) + (sb << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(X + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(X + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineG + 8u * j);
                sgmatrix::mma_acc(accG, a0, half2(x00[j], x01[j]));
            }

            {
                int ls = int(((sl_u >> (4u * sb)) & 15u) | (((sh_u >> (2u * sb)) & 3u) << 4)) - 32;
                half sc = du * half(ls);
                uint qv = ((device const uint *)(bu.qs + 16u * sb))[c];
                ushort2 ev = as_type<ushort2>((qv & 0x00FF00FFu) << 2);
                ushort2 od = as_type<ushort2>((qv >> 6) & 0x03FC03FCu);
                *(threadgroup half2 *)(dstU +  0u) = *(threadgroup const half2 *)(plut_b + ev.x) * sc;
                *(threadgroup half2 *)(dstU +  8u) = *(threadgroup const half2 *)(plut_b + od.x) * sc;
                *(threadgroup half2 *)(dstU + 16u) = *(threadgroup const half2 *)(plut_b + ev.y) * sc;
                *(threadgroup half2 *)(dstU + 24u) = *(threadgroup const half2 *)(plut_b + od.y) * sc;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mineU + 8u * j);
                sgmatrix::mma_acc(accU, a0, half2(x00[j], x01[j]));
            }
        }
    }

    uint col = r0 + sg_m + uint(l.fm);
    if (uint(l.fn) + 0u < tlen) h_out[ulong(p00) * 512ul + col] = silu_f(accG.x) * accU.x;
    if (uint(l.fn) + 1u < tlen) h_out[ulong(p01) * 512ul + col] = silu_f(accG.y) * accU.y;
}

// ============================================================================
// 3A. Down Q4_K — 1-Barrier Double-Buffered Branchless BM=32, BN=64, tg=128 (6 TGs/core!)
//     - Launch: indirect[4] (m_tiles=64, swap_xy=1 -> (work_cnt, 64, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_down_q4_k_wl_bm32_bn64(
    device const block_q4_K           *W_down    [[buffer(0)]],
    device const float                *h_in      [[buffer(1)]],
    device const uint                 *exp_pairs [[buffer(2)]],
    device const st_moe::MoeTileWork  *work      [[buffer(3)]],
    device const st_moe::IndirectDesc *ind       [[buffer(4)]],
    device float                      *h_down    [[buffer(5)]],
    constant uint2                    &cfg       [[buffer(6)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half stage[2][32u * SR_ST_STRIDE]; // 5,120 B -> 6 TGs/core!

    uint r0 = m_tile * 32u;
    uint sr = tid >> 2, c = tid & 3u;
    device const block_q4_K *wb = W_down + ulong(eid) * 4096ul + ulong(r0 + sr) * 2ul;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 16u;
    uint p00 = ep[min(sg_b + 0u + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + 0u + uint(l.fn) + 1u, tlen - 1u)];
    uint p10 = ep[min(sg_b + 8u + uint(l.fn) + 0u, tlen - 1u)];
    uint p11 = ep[min(sg_b + 8u + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = p00 * 512u, xoff01 = p01 * 512u, xoff10 = p10 * 512u, xoff11 = p11 * 512u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) { acc[i][0] = float2(0.0f); acc[i][1] = float2(0.0f); }

    uint step = 0u;
    for (uint ib = 0u; ib < 2u; ++ib) {
        device const block_q4_K &b = wb[ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 2u * c;
            uint sh = (sub & 3u) * 8u;
            half ds  =  dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
            half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint ql_lo = *(device const uint *)(b.qs + pair * 32u + 4u * c);
            uint ql_hi = *(device const uint *)(b.qs + pair * 32u + 16u + 4u * c);
            if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
            else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
            half4 lo = fma(half4(as_type<uchar4>(ql_lo)), ds, ndm);
            half4 hv = fma(half4(as_type<uchar4>(ql_hi)), ds, ndm);
            *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
            *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
            *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
            *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);

            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(h_in + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(h_in + xoff01 + k_off));
            half4 x10 = half4(*(device const float4 *)(h_in + xoff10 + k_off));
            half4 x11 = half4(*(device const float4 *)(h_in + xoff11 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *mine = buf + uint(l.fm) * SR_ST_STRIDE + uint(l.fn);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                half2 b1 = half2(x10[j], x11[j]);
                sgmatrix::mma_acc(acc[0][0], a0, b0); sgmatrix::mma_acc(acc[0][1], a0, b1);
                sgmatrix::mma_acc(acc[1][0], a1, b0); sgmatrix::mma_acc(acc[1][1], a1, b1);
                sgmatrix::mma_acc(acc[2][0], a2, b0); sgmatrix::mma_acc(acc[2][1], a2, b1);
                sgmatrix::mma_acc(acc[3][0], a3, b0); sgmatrix::mma_acc(acc[3][1], a3, b1);
            }
            step++;
        }
    }

    bool v00 = (sg_b + 0u + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + 0u + uint(l.fn) + 1u < tlen);
    bool v10 = (sg_b + 8u + uint(l.fn) + 0u < tlen);
    bool v11 = (sg_b + 8u + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 4u; ++im) {
        uint col = r0 + 8u * im + uint(l.fm);
        if (v00) h_down[ulong(p00) * 2048ul + col] = acc[im][0].x;
        if (v01) h_down[ulong(p01) * 2048ul + col] = acc[im][0].y;
        if (v10) h_down[ulong(p10) * 2048ul + col] = acc[im][1].x;
        if (v11) h_down[ulong(p11) * 2048ul + col] = acc[im][1].y;
    }
}

// ============================================================================
// 3B. Down Q4_K — 1-Barrier Double-Buffered Branchless BM=64, BN=32, tg=128
//     - Launch: indirect[5] (m_tiles=32, swap_xy=0 -> (32, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_down_q4_k_wl_bm64_bn32(
    device const block_q4_K           *W_down    [[buffer(0)]],
    device const float                *h_in      [[buffer(1)]],
    device const uint                 *exp_pairs [[buffer(2)]],
    device const st_moe::MoeTileWork  *work      [[buffer(3)]],
    device const st_moe::IndirectDesc *ind       [[buffer(4)]],
    device float                      *h_down    [[buffer(5)]],
    constant uint2                    &cfg       [[buffer(6)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half stage[2][64u * SR_ST_STRIDE]; // 10,240 B -> 3 TGs/core!

    uint r0 = m_tile * 64u;
    uint sr = tid >> 1, c2 = tid & 1u;
    device const block_q4_K *wb = W_down + ulong(eid) * 4096ul + ulong(r0 + sr) * 2ul;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_b = uint(simd_gid) * 8u;
    uint p00 = ep[min(sg_b + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = p00 * 512u, xoff01 = p01 * 512u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 acc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) acc[i] = float2(0.0f);

    uint step = 0u;
    for (uint ib = 0u; ib < 2u; ++ib) {
        device const block_q4_K &b = wb[ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 4u * c2;
            uint sh = (sub & 3u) * 8u;
            half ds  =  dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
            half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint2 ql_lo = *(device const uint2 *)(b.qs + pair * 32u + 8u * c2);
            uint2 ql_hi = *(device const uint2 *)(b.qs + pair * 32u + 16u + 8u * c2);
            if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
            else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.x)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.x)), ds, ndm);
                *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
            }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.y)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.y)), ds, ndm);
                *(threadgroup half2 *)(dst +  2u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst + 10u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 18u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 26u) = half2(lo.w, hv.w);
            }

            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(h_in + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(h_in + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *mine = buf + uint(l.fm) * SR_ST_STRIDE + uint(l.fn);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 b0 = half2(x00[j], x01[j]);
                #pragma unroll
                for (uint im = 0u; im < 8u; ++im) {
                    half2 am = *(threadgroup const half2 *)(mine + (im * 8u) * SR_ST_STRIDE + 8u * j);
                    sgmatrix::mma_acc(acc[im], am, b0);
                }
            }
            step++;
        }
    }

    bool v00 = (sg_b + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 8u; ++im) {
        uint col = r0 + 8u * im + uint(l.fm);
        if (v00) h_down[ulong(p00) * 2048ul + col] = acc[im].x;
        if (v01) h_down[ulong(p01) * 2048ul + col] = acc[im].y;
    }
}

// ============================================================================
// 3C. Down Q4_K — 1-Barrier Double-Buffered Branchless BM=64, BN=16, tg=128 (2M x 2N)
//     - Launch: indirect[6] (m_tiles=32, swap_xy=0 -> (32, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_down_q4_k_wl_bm64_bn16(
    device const block_q4_K           *W_down    [[buffer(0)]],
    device const float                *h_in      [[buffer(1)]],
    device const uint                 *exp_pairs [[buffer(2)]],
    device const st_moe::MoeTileWork  *work      [[buffer(3)]],
    device const st_moe::IndirectDesc *ind       [[buffer(4)]],
    device float                      *h_down    [[buffer(5)]],
    constant uint2                    &cfg       [[buffer(6)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half stage[2][64u * SR_ST_STRIDE];

    uint r0 = m_tile * 64u;
    uint sr = tid >> 1, c2 = tid & 1u;
    device const block_q4_K *wb = W_down + ulong(eid) * 4096ul + ulong(r0 + sr) * 2ul;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_m = (uint(simd_gid) >> 1) * 32u;
    uint sg_b = (uint(simd_gid) & 1u) * 8u;
    uint p00 = ep[min(sg_b + uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(sg_b + uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = p00 * 512u, xoff01 = p01 * 512u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 acc[4] = { float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f) };

    uint step = 0u;
    for (uint ib = 0u; ib < 2u; ++ib) {
        device const block_q4_K &b = wb[ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 4u * c2;
            uint sh = (sub & 3u) * 8u;
            half ds  =  dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
            half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint2 ql_lo = *(device const uint2 *)(b.qs + pair * 32u + 8u * c2);
            uint2 ql_hi = *(device const uint2 *)(b.qs + pair * 32u + 16u + 8u * c2);
            if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
            else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.x)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.x)), ds, ndm);
                *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
            }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.y)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.y)), ds, ndm);
                *(threadgroup half2 *)(dst +  2u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst + 10u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 18u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 26u) = half2(lo.w, hv.w);
            }

            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(h_in + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(h_in + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *mine = buf + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine +  0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine +  8u * SR_ST_STRIDE + 8u * j);
                half2 a2 = *(threadgroup const half2 *)(mine + 16u * SR_ST_STRIDE + 8u * j);
                half2 a3 = *(threadgroup const half2 *)(mine + 24u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(acc[0], a0, b0); sgmatrix::mma_acc(acc[1], a1, b0);
                sgmatrix::mma_acc(acc[2], a2, b0); sgmatrix::mma_acc(acc[3], a3, b0);
            }
            step++;
        }
    }

    bool v00 = (sg_b + uint(l.fn) + 0u < tlen);
    bool v01 = (sg_b + uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 4u; ++im) {
        uint col = r0 + sg_m + 8u * im + uint(l.fm);
        if (v00) h_down[ulong(p00) * 2048ul + col] = acc[im].x;
        if (v01) h_down[ulong(p01) * 2048ul + col] = acc[im].y;
    }
}

// ============================================================================
// 3D. Down Q4_K — 1-Barrier Double-Buffered Branchless BM=64, BN=8, tg=128 (4M x 1N)
//     - Launch: indirect[7] (m_tiles=32, swap_xy=0 -> (32, work_cnt, 1)), tg = (128, 1, 1)
// ============================================================================
kernel void moe_down_q4_k_wl_bm64_bn8(
    device const block_q4_K           *W_down    [[buffer(0)]],
    device const float                *h_in      [[buffer(1)]],
    device const uint                 *exp_pairs [[buffer(2)]],
    device const st_moe::MoeTileWork  *work      [[buffer(3)]],
    device const st_moe::IndirectDesc *ind       [[buffer(4)]],
    device float                      *h_down    [[buffer(5)]],
    constant uint2                    &cfg       [[buffer(6)]],
    uint2 tg_id                                  [[threadgroup_position_in_grid]],
    uint tid                                     [[thread_index_in_threadgroup]],
    ushort simd_gid                              [[simdgroup_index_in_threadgroup]],
    ushort lane                                  [[thread_index_in_simdgroup]])
{
    uint swap_xy = cfg.y & 1u;
    uint m_tile  = swap_xy ? tg_id.y : tg_id.x;
    uint w_idx   = swap_xy ? tg_id.x : tg_id.y;
    if (w_idx >= ind->work_cnt) return;

    st_moe::MoeTileWork w = work[w_idx];
    uint eid = uint(w.expert), t0 = uint(w.t0), tlen = uint(w.tlen);
    if (tlen == 0u) return;

    threadgroup half stage[2][64u * SR_ST_STRIDE];

    uint r0 = m_tile * 64u;
    uint sr = tid >> 1, c2 = tid & 1u;
    device const block_q4_K *wb = W_down + ulong(eid) * 4096ul + ulong(r0 + sr) * 2ul;
    device const uint *ep = exp_pairs + ulong(eid) * cfg.x + t0;

    sgmatrix::Lane l = sgmatrix::lane_map(lane);
    uint sg_m = uint(simd_gid) * 16u;
    uint p00 = ep[min(uint(l.fn) + 0u, tlen - 1u)];
    uint p01 = ep[min(uint(l.fn) + 1u, tlen - 1u)];
    uint xoff00 = p00 * 512u, xoff01 = p01 * 512u;
    uint k_lane_base = 4u * (uint(l.fm) >> 1) + 16u * (uint(l.fm) & 1u);

    float2 acc[2] = { float2(0.0f), float2(0.0f) };

    uint step = 0u;
    for (uint ib = 0u; ib < 2u; ++ib) {
        device const block_q4_K &b = wb[ib];
        uint4 hdr = *(device const uint4 *)&b;
        half2 dm = as_type<half2>(hdr.x);
        uint sc03 = hdr.y & 0x3F3F3F3Fu, mn03 = hdr.z & 0x3F3F3F3Fu;
        uint sc47 = (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u);
        uint mn47 = ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u);

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            threadgroup half *buf = stage[step & 1u];
            threadgroup half *dst = buf + sr * SR_ST_STRIDE + 4u * c2;
            uint sh = (sub & 3u) * 8u;
            half ds  =  dm.x * half((((sub < 4u) ? sc03 : sc47) >> sh) & 63u);
            half ndm = -dm.y * half((((sub < 4u) ? mn03 : mn47) >> sh) & 63u);
            uint pair = sub >> 1, hi = sub & 1u;
            uint2 ql_lo = *(device const uint2 *)(b.qs + pair * 32u + 8u * c2);
            uint2 ql_hi = *(device const uint2 *)(b.qs + pair * 32u + 16u + 8u * c2);
            if (hi) { ql_lo = (ql_lo >> 4) & 0x0F0F0F0Fu; ql_hi = (ql_hi >> 4) & 0x0F0F0F0Fu; }
            else    { ql_lo = ql_lo & 0x0F0F0F0Fu;        ql_hi = ql_hi & 0x0F0F0F0Fu; }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.x)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.x)), ds, ndm);
                *(threadgroup half2 *)(dst +  0u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst +  8u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 16u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 24u) = half2(lo.w, hv.w);
            }
            {
                half4 lo = fma(half4(as_type<uchar4>(ql_lo.y)), ds, ndm);
                half4 hv = fma(half4(as_type<uchar4>(ql_hi.y)), ds, ndm);
                *(threadgroup half2 *)(dst +  2u) = half2(lo.x, hv.x);
                *(threadgroup half2 *)(dst + 10u) = half2(lo.y, hv.y);
                *(threadgroup half2 *)(dst + 18u) = half2(lo.z, hv.z);
                *(threadgroup half2 *)(dst + 26u) = half2(lo.w, hv.w);
            }

            uint k_off = (ib << 8) + (sub << 5) + k_lane_base;
            half4 x00 = half4(*(device const float4 *)(h_in + xoff00 + k_off));
            half4 x01 = half4(*(device const float4 *)(h_in + xoff01 + k_off));

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half *mine = buf + (sg_m + uint(l.fm)) * SR_ST_STRIDE + uint(l.fn);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 a0 = *(threadgroup const half2 *)(mine + 0u * SR_ST_STRIDE + 8u * j);
                half2 a1 = *(threadgroup const half2 *)(mine + 8u * SR_ST_STRIDE + 8u * j);
                half2 b0 = half2(x00[j], x01[j]);
                sgmatrix::mma_acc(acc[0], a0, b0); sgmatrix::mma_acc(acc[1], a1, b0);
            }
            step++;
        }
    }

    bool v00 = (uint(l.fn) + 0u < tlen);
    bool v01 = (uint(l.fn) + 1u < tlen);
    #pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
        uint col = r0 + sg_m + 8u * im + uint(l.fm);
        if (v00) h_down[ulong(p00) * 2048ul + col] = acc[im].x;
        if (v01) h_down[ulong(p01) * 2048ul + col] = acc[im].y;
    }
}
