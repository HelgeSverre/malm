// ============================================================================
// Sprint U: Adaptive Branching blk.40 MTP Speculative Tree Drafter (B <= 8)
// Header-only, zero-allocation, deterministic C99/C11 tree builder + exact
// lossless greedy & stochastic (temp > 0) tree rejection sampling.
//
// Design:
//   - Wavefront (breadth-first) expansion tailored to blk.40 MTP, where
//     batching B=2..3 sibling/frontier nodes in ONE GPU pass costs nearly the
//     same bandwidth as B=1 (all dense + LM head weights are read once).
//   - Probability / margin / entropy gating:
//       * High confidence (p1 >= 0.85 or logit margin >= 2.3): pure linear
//         continuation (K=5..6, depth <= 6, zero compaction overhead).
//       * Uncertain & competitive (p1 < 0.75 and p2 >= 0.14 with p2/p1 >= 0.22):
//         branch top-2 (or top-3 at high-entropy root) into a batched B=2..3
//         blk.40 wave, continuing high-reach branches up to B <= 8 total nodes.
//       * Diffuse noise: cost-optimal tok/ms stopping avoids wasted waves.
//   - Hard hardware invariants enforced by construction:
//       * Total nodes N <= max_nodes <= 8, depth <= max_depth <= 6.
//       * <= 3 branch points -> fits 3x 8 KiB = 24 KiB GDN TG-SRAM snapshots.
//       * Contiguous kv_slot assignment per wave (<= 7 evaluated internal nodes)
//         for exact RoPE & causal ancestor masks in blk.40 QSA.
//       * Strict sibling prefix order (rank 0, then 1, then 2) so without-
//         replacement stochastic sampling (q^(0), q^(1), q^(2)) is 100% exact
//         with zero distribution bias!
// ============================================================================

#ifndef MALM_MTP_TREE_H
#define MALM_MTP_TREE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MALM_MTP_TREE_MAX_NODES    8u
#define MALM_MTP_TREE_MAX_DEPTH    6u
#define MALM_MTP_TREE_MAX_BRANCHES 3u
#define MALM_MTP_TREE_MAX_WAVE     3u
#define MALM_MTP_TREE_DIST_CAP     256u
#define MALM_MTP_TREE_TOPK_SCAN    32u

// Narrow Q4_0 SoA vocab matching DF2_NARROW_SPEC_BASE (248000):
//   [0 .. 81919] -> token IDs 0 .. 81919
//   [81920 .. 82239] -> special token IDs 248000 .. 248319 (all 320 special tokens!)
#define MALM_MTP_TREE_NARROW_BASE  81920u
#define MALM_MTP_TREE_NARROW_SPEC  248000u
#define MALM_MTP_TREE_NARROW_VOCAB 82240u

#define MALM_MTP_TREE_TOK_EOS      248046u
#define MALM_MTP_TREE_TOK_PAD      248044u

typedef struct {
    float verify_ms[MALM_MTP_TREE_MAX_NODES];       // M2 Max 40-layer verify latency for B=1..8
    float draft_wave_ms[MALM_MTP_TREE_MAX_WAVE];    // M2 Max blk.40 wave latency for B=1..3
    float p1_linear_thresh;                         // p1 >= this -> stay linear (default 0.85)
    float margin_linear_thresh;                     // z1 - z2 >= this -> stay linear (default 2.30)
    float p1_branch_max;                            // p1 < this -> eligible to branch (default 0.75)
    float p2_branch_min;                            // p2 >= this -> competitive runner-up (default 0.14)
    float p2_ratio_min;                             // p2 >= p1 * this -> competitive (default 0.22)
    float p1_branch3_max;                           // root p1 < this -> eligible for 3-way (default 0.48)
    float p3_root_min;                              // root p3 >= this -> 3-way tie (default 0.17)
    float entropy_branch3_min;                      // root H >= this -> 3-way tie (default 1.15 nats)
    float primary_calib;                            // acceptance calibration on rank 0 (default 0.95)
    float side_calib;                               // acceptance calibration on rank >= 1 (default 0.88)
    float min_child_reach;                          // minimum reach prob to add child (default 0.12)
    float min_expand_reach;                         // minimum reach prob to expand leaf (default 0.18)
    float expand_prior_p;                           // expected next-step cond prob for wave gate (default 0.78)
    float leaf_lookahead;                           // continuation lookahead factor for depth 0..1 (default 0.35)
    float tps_keep_ratio;                           // cost-optimal threshold vs current tok/ms (default 0.98)
} MalmMtpTreeConfig;

typedef struct {
    uint32_t n_cands;    // 0..3 distinct candidate tokens
    uint32_t tok[3];     // rank 0, 1, 2 (strict sampling order in stochastic mode!)
    float    prob[3];    // q_u(tok[r]) probability of each candidate
    float    dist_p1;    // sorted top-1 probability of q_u (used for confidence gating)
    float    dist_p2;    // sorted top-2 probability of q_u (used for branching gating)
    float    dist_p3;    // sorted top-3 probability of q_u (used for 3-way root gating)
    float    margin12;   // z1 - z2 logit margin (greedy) or log(dist_p1 / dist_p2) (stochastic)
    float    entropy;    // Shannon entropy H = -sum p_i ln(p_i) in nats
} MalmMtpNodeCands;

typedef struct {
    uint32_t keep;
    uint32_t ids[MALM_MTP_TREE_DIST_CAP];
    float    probs[MALM_MTP_TREE_DIST_CAP];
} MalmMtpStochDist;

typedef struct {
    uint32_t tok;
    int32_t  parent;         // raw parent index (-1 for root)
    uint32_t depth;          // 0..6
    uint32_t branch_rank;    // 0, 1, 2 among siblings of parent
    uint32_t n_children;
    uint32_t kv_slot;        // 0..6 if evaluated in blk.40; 0xFFu if unevaluated leaf
    uint32_t eval_anc_mask;  // bitmask over kv_slot bits 0..6
    float    reach_prob;
    float    cond_prob;
} MalmMtpRawNode;

typedef struct {
    uint32_t count;                            // 0..3 (0 = finished drafting)
    uint32_t wave_kv_base;                     // contiguous kv_slot base for this wave
    uint32_t total_kv_slots;                   // wave_kv_base + count (tm_attn.B)
    uint32_t raw_idx[MALM_MTP_TREE_MAX_WAVE];
    uint32_t tok[MALM_MTP_TREE_MAX_WAVE];
    uint32_t parent_kv_slot[MALM_MTP_TREE_MAX_WAVE]; // 0xFFu for root -> b_mtp_h_pending
    uint32_t depth[MALM_MTP_TREE_MAX_WAVE];
    uint32_t eval_anc_mask[MALM_MTP_TREE_MAX_WAVE];
} MalmMtpWavePlan;

typedef struct {
    MalmMtpTreeConfig cfg;
    uint32_t max_nodes;      // 2..8
    uint32_t max_depth;      // 1..6
    uint32_t n_nodes;        // 1..max_nodes
    uint32_t n_branch_pts;   // 0..3
    uint32_t next_kv_slot;   // 0..7
    uint32_t n_waves;
    float    draft_ms;
    float    exp_tokens;
    MalmMtpRawNode  nodes[MALM_MTP_TREE_MAX_NODES];
    MalmMtpWavePlan cur_wave;
} MalmMtpTreeBuilder;

typedef struct {
    uint32_t N;
    uint32_t is_branched;
    uint32_t tokens[MALM_MTP_TREE_MAX_NODES];
    int32_t  parent[MALM_MTP_TREE_MAX_NODES];
    uint32_t depth[MALM_MTP_TREE_MAX_NODES];
    uint32_t anc_mask[MALM_MTP_TREE_MAX_NODES];
    uint32_t gdn_restore[MALM_MTP_TREE_MAX_NODES];
    uint32_t gdn_save[MALM_MTP_TREE_MAX_NODES];
    uint32_t dfs_to_raw[MALM_MTP_TREE_MAX_NODES];
    int32_t  raw_to_dfs[MALM_MTP_TREE_MAX_NODES];
    uint32_t max_depth_reached;
    uint32_t n_branch_pts;
} MalmMtpTreeFinal;

typedef struct {
    uint32_t n_emitted;                             // 1..7
    uint32_t accepted;                              // n_emitted - 1
    uint32_t need_compact;                          // 1 iff any k has win_nodes[k] != k
    uint32_t win_nodes[MALM_MTP_TREE_MAX_NODES];    // strictly increasing DFS indices
    uint32_t win_in_toks[MALM_MTP_TREE_MAX_NODES];  // tree->tokens[win_nodes[k]]
    uint32_t out_tokens[MALM_MTP_TREE_MAX_NODES];   // emitted tokens
} MalmMtpTreeVerifyOut;

// Default-on MALM_MTP_TREE parser: "0" disables (legacy linear chain); unset or non-zero enables.
static inline uint32_t malm_mtp_tree_env_enabled(const char *env_val) {
    if (!env_val || env_val[0] == '\0') return 1u;
    return (atoi(env_val) == 0) ? 0u : 1u;
}

static inline uint32_t malm_mtp_tree_remap_tok(uint32_t idx, uint32_t n_base, uint32_t spec_base) {
    return (idx < n_base) ? idx : (spec_base + (idx - n_base));
}

static inline uint32_t malm_mtp_tree_is_stop_tok(uint32_t tok) {
    return (tok == MALM_MTP_TREE_TOK_EOS || tok == MALM_MTP_TREE_TOK_PAD) ? 1u : 0u;
}

static inline MalmMtpTreeConfig malm_mtp_tree_default_config(void) {
    MalmMtpTreeConfig c;
    // Calibrated to empirical M2 Max Sprint U 40L verify & blk.40 narrow-LM wave timings:
    c.verify_ms[0]       = 14.2f;
    c.verify_ms[1]       = 15.4f;
    c.verify_ms[2]       = 16.9f;
    c.verify_ms[3]       = 18.3f;
    c.verify_ms[4]       = 19.4f;
    c.verify_ms[5]       = 20.4f;
    c.verify_ms[6]       = 21.4f;
    c.verify_ms[7]       = 22.3f;
    c.draft_wave_ms[0]   = 0.95f;
    c.draft_wave_ms[1]   = 1.25f;
    c.draft_wave_ms[2]   = 1.50f;
    c.p1_linear_thresh     = 0.85f;
    c.margin_linear_thresh = 2.30f;
    c.p1_branch_max        = 0.75f;
    c.p2_branch_min        = 0.18f;
    c.p2_ratio_min         = 0.25f;
    c.p1_branch3_max       = 0.48f;
    c.p3_root_min          = 0.17f;
    c.entropy_branch3_min  = 1.15f;
    c.primary_calib        = 0.94f;
    c.side_calib           = 0.82f;
    c.min_child_reach      = 0.14f;
    c.min_expand_reach     = 0.19f;
    c.expand_prior_p       = 0.72f;
    c.leaf_lookahead       = 0.25f;
    c.tps_keep_ratio       = 0.98f;
    return c;
}

static inline float malm_mtp_tree_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline void malm_mtp_tree_init(
    MalmMtpTreeBuilder *b,
    uint32_t root_tok,
    uint32_t max_nodes,
    uint32_t max_depth,
    const MalmMtpTreeConfig *cfg
) {
    memset(b, 0, sizeof(*b));
    b->cfg = cfg ? *cfg : malm_mtp_tree_default_config();
    if (max_nodes < 2u) max_nodes = 2u;
    if (max_nodes > MALM_MTP_TREE_MAX_NODES) max_nodes = MALM_MTP_TREE_MAX_NODES;
    if (max_depth < 1u) max_depth = 1u;
    if (max_depth > MALM_MTP_TREE_MAX_DEPTH) max_depth = MALM_MTP_TREE_MAX_DEPTH;
    b->max_nodes    = max_nodes;
    b->max_depth    = max_depth;
    b->n_nodes      = 1u;
    b->n_branch_pts = 0u;
    b->next_kv_slot = 1u; // root gets kv_slot 0
    b->n_waves      = 0u;
    b->draft_ms     = 0.0f;
    b->exp_tokens   = 1.0f;

    for (uint32_t i = 0u; i < MALM_MTP_TREE_MAX_NODES; ++i) {
        b->nodes[i].parent  = -1;
        b->nodes[i].kv_slot = 0xFFu;
    }

    b->nodes[0].tok           = root_tok;
    b->nodes[0].parent        = -1;
    b->nodes[0].depth         = 0u;
    b->nodes[0].branch_rank   = 0u;
    b->nodes[0].n_children    = 0u;
    b->nodes[0].kv_slot       = 0u;
    b->nodes[0].eval_anc_mask = 1u;
    b->nodes[0].reach_prob    = 1.0f;
    b->nodes[0].cond_prob     = 1.0f;

    b->cur_wave.count             = 1u;
    b->cur_wave.wave_kv_base      = 0u;
    b->cur_wave.total_kv_slots    = 1u;
    b->cur_wave.raw_idx[0]        = 0u;
    b->cur_wave.tok[0]            = root_tok;
    b->cur_wave.parent_kv_slot[0] = 0xFFu;
    b->cur_wave.depth[0]          = 0u;
    b->cur_wave.eval_anc_mask[0]  = 1u;
}

// Compute desired fanout (1, 2, or 3) for a node given its candidate distribution stats.
static inline uint32_t malm_mtp_tree_desired_fanout(
    const MalmMtpTreeConfig *cfg,
    const MalmMtpNodeCands *c,
    uint32_t depth,
    uint32_t branch_pts_used,
    uint32_t is_stochastic
) {
    if (!c || c->n_cands == 0u) return 0u;
    if (c->n_cands == 1u) return 1u;

    float p1 = c->dist_p1;
    float p2 = c->dist_p2;
    float p3 = c->dist_p3;

    // High-confidence regime: stay strictly linear (go deep K=5..6, zero branching overhead).
    if (p1 >= cfg->p1_linear_thresh) return 1u;
    if (!is_stochastic && c->margin12 >= cfg->margin_linear_thresh) return 1u;

    // Uncertain & competitive runner-up: branch top-2 (if TG-SRAM branch slot available).
    if (branch_pts_used < MALM_MTP_TREE_MAX_BRANCHES &&
        p1 < cfg->p1_branch_max &&
        p2 >= cfg->p2_branch_min &&
        p2 >= p1 * cfg->p2_ratio_min) {
        // Optional 3-way tie at root on high-entropy distribution.
        if (depth == 0u &&
            c->n_cands >= 3u &&
            p1 < cfg->p1_branch3_max &&
            p3 >= cfg->p3_root_min &&
            c->entropy >= cfg->entropy_branch3_min) {
            return 3u;
        }
        return 2u;
    }
    return 1u;
}

// Advance the wavefront builder after evaluating `b->cur_wave` in blk.40.
// `wave_cands[0 .. b->cur_wave.count - 1]` contains the extracted candidates for each wave node.
// Returns the next wave count (0 = stop drafting and proceed to finalize + trunk verify).
static inline uint32_t malm_mtp_tree_step_wave(
    MalmMtpTreeBuilder *b,
    const MalmMtpNodeCands *wave_cands,
    uint32_t is_stochastic
) {
    const uint32_t wc = b->cur_wave.count;
    if (wc == 0u || !wave_cands) {
        b->cur_wave.count = 0u;
        return 0u;
    }

    const MalmMtpTreeConfig *cfg = &b->cfg;
    uint32_t wave_idx_cost = (wc <= MALM_MTP_TREE_MAX_WAVE) ? (wc - 1u) : (MALM_MTP_TREE_MAX_WAVE - 1u);
    b->draft_ms += cfg->draft_wave_ms[wave_idx_cost];
    b->n_waves++;

    // Per-parent next eligible rank (strict prefix invariant: rank 1 only after rank 0, rank 2 only after rank 1!)
    uint32_t want_k[MALM_MTP_TREE_MAX_WAVE] = { 0u, 0u, 0u };
    uint32_t next_r[MALM_MTP_TREE_MAX_WAVE] = { 0u, 0u, 0u };

    for (uint32_t w = 0u; w < wc; ++w) {
        uint32_t u = b->cur_wave.raw_idx[w];
        if (b->nodes[u].depth >= b->max_depth || malm_mtp_tree_is_stop_tok(b->nodes[u].tok)) {
            want_k[w] = 0u;
            continue;
        }
        uint32_t fk = malm_mtp_tree_desired_fanout(cfg, &wave_cands[w], b->nodes[u].depth, b->n_branch_pts, is_stochastic);
        if (fk > wave_cands[w].n_cands) fk = wave_cands[w].n_cands;
        want_k[w] = fk;
    }

    uint32_t added_raw[MALM_MTP_TREE_MAX_NODES];
    uint32_t n_added = 0u;

    // Best-first selection among eligible next-rank edges from this wave, preserving strict rank prefix order.
    while (b->n_nodes < b->max_nodes) {
        int32_t  best_w = -1;
        uint32_t best_r = 0u;
        uint32_t best_tok = 0u;
        float    best_cond = 0.0f;
        float    best_reach = -1.0f;
        float    best_score = -1.0f;

        for (uint32_t w = 0u; w < wc; ++w) {
            uint32_t r = next_r[w];
            if (r >= want_k[w]) continue;
            uint32_t u = b->cur_wave.raw_idx[w];
            if (b->nodes[u].n_children == 1u && b->n_branch_pts >= MALM_MTP_TREE_MAX_BRANCHES) continue;

            uint32_t ctok = wave_cands[w].tok[r];
            // Enforce distinct sibling tokens under parent u
            int dup = 0;
            for (uint32_t j = 1u; j < b->n_nodes; ++j) {
                if (b->nodes[j].parent == (int32_t)u && b->nodes[j].tok == ctok) { dup = 1; break; }
            }
            if (dup) {
                next_r[w]++;
                continue;
            }

            float calib = (r == 0u) ? cfg->primary_calib : cfg->side_calib;
            float cond_p = malm_mtp_tree_clampf(wave_cands[w].prob[r] * calib, 0.0f, 0.96f);
            float reach_p = b->nodes[u].reach_prob * cond_p;

            // Lookahead credit for depth 0..1 edges that can unlock deeper continuations if budget remains
            float score = reach_p;
            if (b->nodes[u].depth <= 1u && b->nodes[u].depth + 1u < b->max_depth &&
                b->n_nodes + 1u < b->max_nodes && !malm_mtp_tree_is_stop_tok(ctok)) {
                score *= (1.0f + cfg->leaf_lookahead);
            }

            // Always prefer rank 0 of root if tree still only has root
            if (b->n_nodes == 1u && u == 0u && r == 0u) {
                score = 1e9f;
            }
            if (score > best_score) {
                best_score = score;
                best_w     = (int32_t)w;
                best_r     = r;
                best_tok   = ctok;
                best_cond  = cond_p;
                best_reach = reach_p;
            }
        }
        if (best_w < 0) break;

        // Cost-optimal acceptance test for already-evaluated wave outputs (draft cost is sunk;
        // only marginal verify cost verify_ms[N]-verify_ms[N-1] applies!). Always keep root rank 0.
        if (b->n_nodes > 1u) {
            if (best_reach < cfg->min_child_reach) break;
            float cur_tps = b->exp_tokens / (b->draft_ms + cfg->verify_ms[b->n_nodes - 1u]);
            float next_E  = b->exp_tokens + best_reach;
            float next_T  = b->draft_ms + cfg->verify_ms[b->n_nodes];
            float next_tps = next_E / next_T;

            // Allow modest lookahead when adding a competitive depth-1 branch (free in draft time!)
            uint32_t u_best = b->cur_wave.raw_idx[(uint32_t)best_w];
            float eff_next_tps = next_tps;
            if (b->nodes[u_best].depth <= 1u && b->nodes[u_best].depth + 1u < b->max_depth &&
                b->n_nodes + 1u < b->max_nodes && !malm_mtp_tree_is_stop_tok(best_tok) &&
                best_reach >= cfg->min_expand_reach) {
                float la_E = b->exp_tokens + best_reach * (1.0f + cfg->leaf_lookahead);
                eff_next_tps = la_E / next_T;
            }
            // Never discard a wave's own rank-0 top-1 child unless its reach is tiny (prevents wasted waves!)
            if (best_r > 0u && eff_next_tps < cur_tps * cfg->tps_keep_ratio) {
                break;
            }
            if (best_r == 0u && eff_next_tps < cur_tps * 0.92f) {
                break;
            }
        }

        uint32_t u = b->cur_wave.raw_idx[(uint32_t)best_w];
        if (b->nodes[u].n_children == 1u) b->n_branch_pts++;
        b->nodes[u].n_children++;
        next_r[(uint32_t)best_w] = best_r + 1u;

        uint32_t idx = b->n_nodes++;
        MalmMtpRawNode *cn = &b->nodes[idx];
        cn->tok           = best_tok;
        cn->parent        = (int32_t)u;
        cn->depth         = b->nodes[u].depth + 1u;
        cn->branch_rank   = best_r;
        cn->n_children    = 0u;
        cn->kv_slot       = 0xFFu;
        cn->eval_anc_mask = 0u;
        cn->reach_prob    = best_reach;
        cn->cond_prob     = best_cond;

        b->exp_tokens += best_reach;
        added_raw[n_added++] = idx;
    }

    // Plan the NEXT blk.40 wave from the newly added expandable leaves!
    memset(&b->cur_wave, 0, sizeof(b->cur_wave));
    uint32_t rem_budget = (b->max_nodes > b->n_nodes) ? (b->max_nodes - b->n_nodes) : 0u;
    if (rem_budget == 0u || n_added == 0u || b->next_kv_slot >= MALM_MTP_TREE_MAX_NODES - 1u) {
        return 0u;
    }

    // Collect expandable candidates from newly added leaves, sorted by descending reach_prob
    uint32_t cand_leaves[MALM_MTP_TREE_MAX_NODES];
    uint32_t n_cands = 0u;
    for (uint32_t i = 0u; i < n_added; ++i) {
        uint32_t v = added_raw[i];
        if (b->nodes[v].depth >= b->max_depth) continue;
        if (malm_mtp_tree_is_stop_tok(b->nodes[v].tok)) continue;
        if (b->nodes[v].reach_prob < cfg->min_expand_reach) continue;
        // Do not launch a new linear wave from an uncertain non-branching leaf (diffuse noise);
        // matches legacy margin early-stop while still allowing branched sibling waves!
        if (!is_stochastic && n_added == 1u && b->n_branch_pts == 0u && b->nodes[v].cond_prob < 0.72f) continue;
        cand_leaves[n_cands++] = v;
    }
    if (n_cands == 0u) return 0u;

    for (uint32_t i = 0u; i < n_cands; ++i) {
        for (uint32_t j = i + 1u; j < n_cands; ++j) {
            if (b->nodes[cand_leaves[j]].reach_prob > b->nodes[cand_leaves[i]].reach_prob) {
                uint32_t tmp = cand_leaves[i];
                cand_leaves[i] = cand_leaves[j];
                cand_leaves[j] = tmp;
            }
        }
    }

    uint32_t kv_avail = (MALM_MTP_TREE_MAX_NODES - 1u) - b->next_kv_slot;
    uint32_t max_w = rem_budget;
    if (max_w > MALM_MTP_TREE_MAX_WAVE) max_w = MALM_MTP_TREE_MAX_WAVE;
    if (max_w > kv_avail) max_w = kv_avail;
    if (max_w > n_cands) max_w = n_cands;
    if (max_w == 0u) return 0u;

    // Choose optimal wave size nw in 1..max_w maximizing predicted tok/ms
    float cur_tps = b->exp_tokens / (b->draft_ms + cfg->verify_ms[b->n_nodes - 1u]);
    uint32_t best_nw = 0u;
    float best_pred_tps = cur_tps * cfg->tps_keep_ratio;
    float reach_sum = 0.0f;
    for (uint32_t nw = 1u; nw <= max_w; ++nw) {
        reach_sum += b->nodes[cand_leaves[nw - 1u]].reach_prob;
        float est_gain = reach_sum * cfg->expand_prior_p;
        uint32_t pred_n = b->n_nodes + nw;
        if (pred_n > b->max_nodes) pred_n = b->max_nodes;
        float pred_T = b->draft_ms + cfg->draft_wave_ms[nw - 1u] + cfg->verify_ms[pred_n - 1u];
        float pred_tps = (b->exp_tokens + est_gain) / pred_T;
        if (pred_tps >= best_pred_tps) {
            best_pred_tps = pred_tps;
            best_nw = nw;
        }
    }
    if (best_nw == 0u) return 0u;

    // Assign contiguous kv_slots for the chosen wave nodes!
    uint32_t kv_base = b->next_kv_slot;
    b->cur_wave.count          = best_nw;
    b->cur_wave.wave_kv_base   = kv_base;
    b->cur_wave.total_kv_slots = kv_base + best_nw;
    for (uint32_t w = 0u; w < best_nw; ++w) {
        uint32_t v = cand_leaves[w];
        uint32_t p = (uint32_t)b->nodes[v].parent;
        uint32_t kvs = kv_base + w;
        b->nodes[v].kv_slot       = kvs;
        b->nodes[v].eval_anc_mask = b->nodes[p].eval_anc_mask | (1u << kvs);

        b->cur_wave.raw_idx[w]        = v;
        b->cur_wave.tok[w]            = b->nodes[v].tok;
        b->cur_wave.parent_kv_slot[w] = b->nodes[p].kv_slot;
        b->cur_wave.depth[w]          = b->nodes[v].depth;
        b->cur_wave.eval_anc_mask[w]  = b->nodes[v].eval_anc_mask;
    }
    b->next_kv_slot = kv_base + best_nw;
    return best_nw;
}

// Finalize raw BFS tree into DFS pre-order MalmMtpTreeFinal with exact causal anc_mask
// and 3-slot GDN TG-SRAM branch snapshot allocation (children ordered by ascending branch_rank).
static inline void malm_mtp_tree_finalize(
    const MalmMtpTreeBuilder *b,
    MalmMtpTreeFinal *out
) {
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < MALM_MTP_TREE_MAX_NODES; ++i) {
        out->parent[i]      = -1;
        out->gdn_restore[i] = 0xFFu;
        out->gdn_save[i]    = 0xFFu;
        out->raw_to_dfs[i]  = -1;
    }
    if (!b || b->n_nodes == 0u) return;

    uint32_t stack[MALM_MTP_TREE_MAX_NODES];
    uint32_t sp = 0u;
    stack[sp++] = 0u;
    uint32_t n_dfs = 0u;

    while (sp > 0u) {
        uint32_t ri = stack[--sp];
        out->raw_to_dfs[ri] = (int32_t)n_dfs;
        out->dfs_to_raw[n_dfs++] = ri;

        uint32_t kids[MALM_MTP_TREE_MAX_NODES];
        uint32_t nk = 0u;
        for (uint32_t j = 1u; j < b->n_nodes; ++j) {
            if (b->nodes[j].parent == (int32_t)ri) kids[nk++] = j;
        }
        // Sort children by ascending branch_rank (rank 0 = primary/first-sampled child first!).
        for (uint32_t a = 0u; a < nk; ++a) {
            for (uint32_t c = a + 1u; c < nk; ++c) {
                if (b->nodes[kids[c]].branch_rank < b->nodes[kids[a]].branch_rank) {
                    uint32_t tmp = kids[a];
                    kids[a] = kids[c];
                    kids[c] = tmp;
                }
            }
        }
        for (int32_t k = (int32_t)nk - 1; k >= 0; --k) {
            stack[sp++] = kids[k];
        }
    }

    out->N = n_dfs;
    out->is_branched = 0u;
    out->max_depth_reached = 0u;
    uint32_t child_cnt[MALM_MTP_TREE_MAX_NODES] = { 0u };

    for (uint32_t i = 0u; i < n_dfs; ++i) {
        uint32_t ri = out->dfs_to_raw[i];
        out->tokens[i]   = b->nodes[ri].tok;
        out->parent[i]   = (b->nodes[ri].parent < 0) ? -1 : out->raw_to_dfs[b->nodes[ri].parent];
        out->depth[i]    = b->nodes[ri].depth;
        out->anc_mask[i] = (out->parent[i] < 0)
            ? (1u << i)
            : (out->anc_mask[out->parent[i]] | (1u << i));
        if (out->depth[i] > out->max_depth_reached) out->max_depth_reached = out->depth[i];
        if (i > 0u) {
            if (out->parent[i] != (int32_t)(i - 1u)) out->is_branched = 1u;
            child_cnt[out->parent[i]]++;
        }
    }

    uint32_t bpts = 0u;
    for (uint32_t i = 0u; i < n_dfs; ++i) {
        if (child_cnt[i] >= 2u) bpts++;
    }
    out->n_branch_pts = bpts;

    if (out->is_branched) {
        uint32_t slot_free[MALM_MTP_TREE_MAX_BRANCHES] = { 1u, 1u, 1u };
        uint32_t par_slot[MALM_MTP_TREE_MAX_NODES];
        uint32_t par_rem[MALM_MTP_TREE_MAX_NODES];
        for (uint32_t i = 0u; i < MALM_MTP_TREE_MAX_NODES; ++i) {
            par_slot[i] = 0xFFu;
            par_rem[i]  = child_cnt[i];
        }
        for (uint32_t i = 0u; i < n_dfs; ++i) {
            if (i > 0u) {
                uint32_t p = (uint32_t)out->parent[i];
                if (p != i - 1u && par_slot[p] < MALM_MTP_TREE_MAX_BRANCHES) {
                    out->gdn_restore[i] = par_slot[p];
                }
                if (par_rem[p] > 0u) {
                    par_rem[p]--;
                    if (par_rem[p] == 0u && par_slot[p] < MALM_MTP_TREE_MAX_BRANCHES) {
                        slot_free[par_slot[p]] = 1u;
                    }
                }
            }
            if (child_cnt[i] >= 2u) {
                uint32_t chosen = 0xFFu;
                for (uint32_t s = 0u; s < MALM_MTP_TREE_MAX_BRANCHES; ++s) {
                    if (slot_free[s]) {
                        chosen = s;
                        slot_free[s] = 0u;
                        break;
                    }
                }
                if (chosen < MALM_MTP_TREE_MAX_BRANCHES) {
                    out->gdn_save[i] = chosen;
                    par_slot[i] = chosen;
                } else {
                    // Should never happen because builder caps n_branch_pts <= 3.
                    out->is_branched = 0u;
                    break;
                }
            }
        }
    }
}

// ============================================================================
// Candidate Extraction Helpers (Greedy Top-32 Softmax & Stochastic Sampling)
// ============================================================================

static inline uint64_t malm_mtp_xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline float malm_mtp_rng_f32(uint64_t *s) {
    return (float)((double)(malm_mtp_xorshift64(s) >> 11) * (1.0 / 9007199254740992.0));
}

static inline float malm_mtp_dist_lookup(const uint32_t *ids, const float *probs, uint32_t n, uint32_t tok) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (ids[i] == tok) return probs[i];
    }
    return 0.0f;
}

static inline uint32_t malm_mtp_dist_draw(
    uint64_t *rng_state,
    const uint32_t *ids,
    const float *probs,
    uint32_t n,
    float *prob_out
) {
    if (!ids || !probs || n == 0u) {
        if (prob_out) *prob_out = 0.0f;
        return 0u;
    }
    float target = malm_mtp_rng_f32(rng_state);
    float acc = 0.0f;
    uint32_t last_pos = 0u;
    int has_pos = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        float p = probs[i];
        if (p > 0.0f && isfinite(p)) {
            last_pos = i;
            has_pos = 1;
            acc += p;
            if (acc >= target) {
                if (prob_out) *prob_out = p;
                return ids[i];
            }
        }
    }
    uint32_t fb = has_pos ? last_pos : 0u;
    if (prob_out) *prob_out = (has_pos ? probs[fb] : 0.0f);
    return ids[fb];
}

// Extract top-3 greedy candidates + calibrated top-32 softmax probs, logit margin, and entropy
// directly from raw logits (uses ARM64 NEON 32-float scan when available!).
static inline void malm_mtp_tree_extract_greedy_cands(
    const float *logits,
    uint32_t vocab,
    uint32_t n_base,
    uint32_t spec_base,
    MalmMtpNodeCands *out
) {
    memset(out, 0, sizeof(*out));
    if (!logits || vocab == 0u) return;

    const uint32_t K = (vocab < MALM_MTP_TREE_TOPK_SCAN) ? vocab : MALM_MTP_TREE_TOPK_SCAN;
    float    h_val[MALM_MTP_TREE_TOPK_SCAN];
    uint32_t h_idx[MALM_MTP_TREE_TOPK_SCAN];
    for (uint32_t i = 0u; i < K; ++i) { h_val[i] = -INFINITY; h_idx[i] = 0u; }

    float min_top = -INFINITY;
    uint32_t i = 0u;
    for (; i < K; ++i) {
        float v = logits[i];
        if (v > min_top) {
            h_val[0] = v; h_idx[0] = i;
            uint32_t pos = 0u;
            for (;;) {
                uint32_t l = pos * 2u + 1u;
                if (l >= K) break;
                uint32_t r = l + 1u;
                uint32_t sm = (r < K && h_val[r] < h_val[l]) ? r : l;
                if (h_val[sm] < h_val[pos]) {
                    float tv = h_val[pos]; h_val[pos] = h_val[sm]; h_val[sm] = tv;
                    uint32_t ti = h_idx[pos]; h_idx[pos] = h_idx[sm]; h_idx[sm] = ti;
                    pos = sm;
                } else break;
            }
            min_top = h_val[0];
        }
    }

#if defined(__aarch64__)
    uint32_t end32 = i + ((vocab - i) & ~31u);
    while (i < end32) {
        const float *p = logits + i;
        const float *p_end = logits + end32;
        __asm__ volatile(
            "cmp   %[p], %[end]\n\t"
            "b.hs  2f\n\t"
            "1:\n\t"
            "ldp   q0, q1, [%[p]]\n\t"
            "ldp   q2, q3, [%[p], #32]\n\t"
            "ldp   q4, q5, [%[p], #64]\n\t"
            "ldp   q6, q7, [%[p], #96]\n\t"
            "fmaxnm v0.4s, v0.4s, v1.4s\n\t"
            "fmaxnm v2.4s, v2.4s, v3.4s\n\t"
            "fmaxnm v4.4s, v4.4s, v5.4s\n\t"
            "fmaxnm v6.4s, v6.4s, v7.4s\n\t"
            "fmaxnm v0.4s, v0.4s, v2.4s\n\t"
            "fmaxnm v4.4s, v4.4s, v6.4s\n\t"
            "fmaxnm v0.4s, v0.4s, v4.4s\n\t"
            "fmaxnmv s0, v0.4s\n\t"
            "fcmp  s0, %s[thr]\n\t"
            "b.gt  2f\n\t"
            "add   %[p], %[p], #128\n\t"
            "cmp   %[p], %[end]\n\t"
            "b.lo  1b\n\t"
            "2:\n\t"
            : [p] "+r" (p)
            : [end] "r" (p_end), [thr] "w" (min_top)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc"
        );
        i = (uint32_t)(p - logits);
        if (i >= end32) break;
        for (uint32_t j = 0u; j < 32u; ++j) {
            float v = logits[i + j];
            if (v > min_top) {
                h_val[0] = v; h_idx[0] = i + j;
                uint32_t pos = 0u;
                for (;;) {
                    uint32_t l = pos * 2u + 1u;
                    if (l >= K) break;
                    uint32_t r = l + 1u;
                    uint32_t sm = (r < K && h_val[r] < h_val[l]) ? r : l;
                    if (h_val[sm] < h_val[pos]) {
                        float tv = h_val[pos]; h_val[pos] = h_val[sm]; h_val[sm] = tv;
                        uint32_t ti = h_idx[pos]; h_idx[pos] = h_idx[sm]; h_idx[sm] = ti;
                        pos = sm;
                    } else break;
                }
                min_top = h_val[0];
            }
        }
        i += 32u;
    }
#endif
    for (; i < vocab; ++i) {
        float v = logits[i];
        if (v > min_top) {
            h_val[0] = v; h_idx[0] = i;
            uint32_t pos = 0u;
            for (;;) {
                uint32_t l = pos * 2u + 1u;
                if (l >= K) break;
                uint32_t r = l + 1u;
                uint32_t sm = (r < K && h_val[r] < h_val[l]) ? r : l;
                if (h_val[sm] < h_val[pos]) {
                    float tv = h_val[pos]; h_val[pos] = h_val[sm]; h_val[sm] = tv;
                    uint32_t ti = h_idx[pos]; h_idx[pos] = h_idx[sm]; h_idx[sm] = ti;
                    pos = sm;
                } else break;
            }
            min_top = h_val[0];
        }
    }

    // Sort top-K descending (break ties deterministically by smallest token ID!)
    for (uint32_t a = 0u; a < K; ++a) {
        for (uint32_t b = a + 1u; b < K; ++b) {
            if (h_val[b] > h_val[a] || (h_val[b] == h_val[a] && h_idx[b] < h_idx[a])) {
                float tv = h_val[a]; h_val[a] = h_val[b]; h_val[b] = tv;
                uint32_t ti = h_idx[a]; h_idx[a] = h_idx[b]; h_idx[b] = ti;
            }
        }
    }

    float max_l = h_val[0];
    float probs[MALM_MTP_TREE_TOPK_SCAN];
    float sum = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        probs[k] = expf(h_val[k] - max_l);
        sum += probs[k];
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    float ent = 0.0f;
    for (uint32_t k = 0u; k < K; ++k) {
        probs[k] *= inv_s;
        if (probs[k] > 1e-12f) ent -= probs[k] * logf(probs[k]);
    }

    uint32_t nc = (K < 3u) ? K : 3u;
    out->n_cands  = nc;
    for (uint32_t r = 0u; r < nc; ++r) {
        out->tok[r]  = malm_mtp_tree_remap_tok(h_idx[r], n_base, spec_base);
        out->prob[r] = probs[r];
    }
    out->dist_p1  = (K >= 1u) ? probs[0] : 0.0f;
    out->dist_p2  = (K >= 2u) ? probs[1] : 0.0f;
    out->dist_p3  = (K >= 3u) ? probs[2] : 0.0f;
    out->margin12 = (K >= 2u) ? (h_val[0] - h_val[1]) : 99.0f;
    out->entropy  = ent;
}

// Sample up to 3 distinct without-replacement stochastic candidates (x_0 ~ q^(0),
// x_1 ~ renorm(q \ {x_0}), x_2 ~ renorm(q \ {x_0, x_1})) from a normalized truncated
// draft distribution `q` (sorted descending by probability).
static inline void malm_mtp_tree_sample_stoch_cands(
    const MalmMtpStochDist *q,
    uint64_t *rng_state,
    MalmMtpNodeCands *out
) {
    memset(out, 0, sizeof(*out));
    if (!q || q->keep == 0u) return;

    float ent = 0.0f;
    for (uint32_t i = 0u; i < q->keep; ++i) {
        if (q->probs[i] > 1e-12f) ent -= q->probs[i] * logf(q->probs[i]);
    }
    out->dist_p1  = q->probs[0];
    out->dist_p2  = (q->keep >= 2u) ? q->probs[1] : 0.0f;
    out->dist_p3  = (q->keep >= 3u) ? q->probs[2] : 0.0f;
    out->margin12 = (q->keep >= 2u && q->probs[1] > 1e-12f)
        ? logf(q->probs[0] / q->probs[1]) : 99.0f;
    out->entropy  = ent;

    float cur_p[MALM_MTP_TREE_DIST_CAP];
    for (uint32_t i = 0u; i < q->keep; ++i) cur_p[i] = q->probs[i];

    uint32_t max_draw = (q->keep < 3u) ? q->keep : 3u;
    for (uint32_t r = 0u; r < max_draw; ++r) {
        float sum = 0.0f;
        for (uint32_t i = 0u; i < q->keep; ++i) {
            float p = cur_p[i];
            if (p > 0.0f && isfinite(p)) sum += p;
        }
        if (!(sum > 1e-6f) || !isfinite(sum)) break;
        float inv_s = 1.0f / sum;
        float norm_p[MALM_MTP_TREE_DIST_CAP];
        for (uint32_t i = 0u; i < q->keep; ++i) {
            float p = cur_p[i];
            norm_p[i] = (p > 0.0f && isfinite(p)) ? (p * inv_s) : 0.0f;
        }

        uint32_t tok = malm_mtp_dist_draw(rng_state, q->ids, norm_p, q->keep, NULL);
        out->tok[r]  = tok;
        out->prob[r] = malm_mtp_dist_lookup(q->ids, q->probs, q->keep, tok);
        out->n_cands = r + 1u;

        // Zero sampled token for without-replacement next sibling draw!
        for (uint32_t i = 0u; i < q->keep; ++i) {
            if (q->ids[i] == tok) {
                cur_p[i] = 0.0f;
                break;
            }
        }
    }
}

// ============================================================================
// Exact Lossless Greedy & Stochastic Tree Verification
// ============================================================================

// Exact greedy tree verification against target argmax `target_preds[0 .. tr->N - 1]`.
static inline void malm_mtp_tree_verify_greedy(
    const MalmMtpTreeFinal *tr,
    const uint32_t *target_preds,
    MalmMtpTreeVerifyOut *out
) {
    memset(out, 0, sizeof(*out));
    if (!tr || tr->N == 0u || !target_preds) return;

    uint32_t u = 0u;
    while (out->n_emitted < MALM_MTP_TREE_MAX_NODES) {
        uint32_t pred = target_preds[u];
        uint32_t k = out->n_emitted;
        out->win_nodes[k]   = u;
        out->win_in_toks[k] = tr->tokens[u];
        out->out_tokens[k]  = pred;
        if (u != k) out->need_compact = 1u;
        out->n_emitted++;
        if (malm_mtp_tree_is_stop_tok(pred)) break;

        int32_t found = -1;
        for (uint32_t v = u + 1u; v < tr->N; ++v) {
            if (tr->parent[v] == (int32_t)u && tr->tokens[v] == pred) {
                found = (int32_t)v;
                break;
            }
        }
        if (found < 0) break;
        u = (uint32_t)found;
    }
    out->accepted = (out->n_emitted > 0u) ? (out->n_emitted - 1u) : 0u;
}

// Exact lossless multi-branch without-replacement stochastic tree rejection sampling
// (SpecInfer / Sequoia Theorem 4.1 — mathematically 0-bias equivalence to target p_u!).
//
// Parameters:
//   - tr: finalized DFS pre-order tree (children of each node u appear in ascending branch_rank!)
//   - target_p[0 .. tr->N - 1]: exact target truncated distribution at each DFS node u
//   - draft_q_by_dfs[0 .. tr->N - 1]: draft distribution q_u at each DFS node u (used when u has children)
//   - rng_state: engine RNG state pointer
static inline void malm_mtp_tree_verify_stochastic(
    const MalmMtpTreeFinal *tr,
    const MalmMtpStochDist *target_p,
    const MalmMtpStochDist *draft_q_by_dfs,
    uint64_t *rng_state,
    MalmMtpTreeVerifyOut *out
) {
    memset(out, 0, sizeof(*out));
    if (!tr || tr->N == 0u || !target_p || !draft_q_by_dfs || !rng_state) return;

    uint32_t u = 0u;
    while (out->n_emitted < MALM_MTP_TREE_MAX_NODES) {
        uint32_t k = out->n_emitted;
        out->win_nodes[k]   = u;
        out->win_in_toks[k] = tr->tokens[u];
        if (u != k) out->need_compact = 1u;

        // Collect children of DFS node u in DFS order (= ascending branch_rank!)
        uint32_t kids[MALM_MTP_TREE_MAX_NODES];
        uint32_t nk = 0u;
        for (uint32_t v = u + 1u; v < tr->N; ++v) {
            if (tr->parent[v] == (int32_t)u) kids[nk++] = v;
        }

        const MalmMtpStochDist *pu = &target_p[u];
        if (nk == 0u || draft_q_by_dfs[u].keep == 0u) {
            // Leaf node: draw exact bonus token from target distribution p_u
            out->out_tokens[k] = malm_mtp_dist_draw(rng_state, pu->ids, pu->probs, pu->keep, NULL);
            out->n_emitted++;
            break;
        }

        // Sequential exact residual rejection over siblings r = 0 .. nk - 1:
        //   r = 0: test x_0 against (p^(0) = p_u, q^(0) = q_u)
        //   r = 1: test x_1 against (p^(1) = norm(max(0, p^(0) - q^(0))), q^(1) = renorm(q_u \ {x_0}))
        //   r = 2: test x_2 against (p^(2) = norm(max(0, p^(1) - q^(1))), q^(2) = renorm(q_u \ {x_0, x_1}))
        //   all rejected: draw corrected token from p^(nk) = norm(max(0, p^(nk-1) - q^(nk-1)))!
        float p_cur[MALM_MTP_TREE_DIST_CAP];
        for (uint32_t i = 0u; i < pu->keep; ++i) p_cur[i] = pu->probs[i];

        const MalmMtpStochDist *qu = &draft_q_by_dfs[u];
        float q_unnorm[MALM_MTP_TREE_DIST_CAP];
        for (uint32_t i = 0u; i < qu->keep; ++i) q_unnorm[i] = qu->probs[i];

        int32_t accepted_child = -1;
        uint32_t emitted_tok = 0u;
        int fallback_draw_pcur = 0;

        for (uint32_t r = 0u; r < nk; ++r) {
            // Normalize current without-replacement draft distribution q^(r)
            float q_sum = 0.0f;
            for (uint32_t i = 0u; i < qu->keep; ++i) q_sum += q_unnorm[i];
            if (q_sum <= 1e-12f) {
                fallback_draw_pcur = 1;
                break;
            }
            float inv_qs = 1.0f / q_sum;
            float q_cur[MALM_MTP_TREE_DIST_CAP];
            for (uint32_t i = 0u; i < qu->keep; ++i) q_cur[i] = q_unnorm[i] * inv_qs;

            uint32_t v = kids[r];
            uint32_t cand = tr->tokens[v];
            float p_x = malm_mtp_dist_lookup(pu->ids, p_cur, pu->keep, cand);
            float q_x = malm_mtp_dist_lookup(qu->ids, q_cur, qu->keep, cand);
            float rv  = malm_mtp_rng_f32(rng_state);

            if (q_x > 0.0f && rv * q_x < p_x) {
                accepted_child = (int32_t)v;
                emitted_tok = cand;
                break;
            }

            // Rejected: update exact residual target distribution p^(r+1) = norm(max(0, p^(r) - q^(r)))
            float res_sum = 0.0f;
            float p_next[MALM_MTP_TREE_DIST_CAP];
            for (uint32_t i = 0u; i < pu->keep; ++i) {
                float qv = malm_mtp_dist_lookup(qu->ids, q_cur, qu->keep, pu->ids[i]);
                float diff = p_cur[i] - qv;
                p_next[i] = (diff > 0.0f) ? diff : 0.0f;
                res_sum += p_next[i];
            }
            if (res_sum > 1e-12f) {
                float inv_r = 1.0f / res_sum;
                for (uint32_t i = 0u; i < pu->keep; ++i) p_cur[i] = p_next[i] * inv_r;
            } else {
                // Numerical degeneracy (p_cur == q_cur): fallback draw from p_cur
                fallback_draw_pcur = 1;
                break;
            }

            // Zero out rejected sibling token from q_unnorm for next without-replacement sibling q^(r+1)
            for (uint32_t i = 0u; i < qu->keep; ++i) {
                if (qu->ids[i] == cand) {
                    q_unnorm[i] = 0.0f;
                    break;
                }
            }
        }

        if (accepted_child >= 0) {
            out->out_tokens[k] = emitted_tok;
            out->n_emitted++;
            if (malm_mtp_tree_is_stop_tok(emitted_tok)) break;
            u = (uint32_t)accepted_child;
        } else {
            (void)fallback_draw_pcur;
            out->out_tokens[k] = malm_mtp_dist_draw(rng_state, pu->ids, p_cur, pu->keep, NULL);
            out->n_emitted++;
            break;
        }
    }
    out->accepted = (out->n_emitted > 0u) ? (out->n_emitted - 1u) : 0u;
}

#ifdef __cplusplus
}
#endif

#endif // MALM_MTP_TREE_H
