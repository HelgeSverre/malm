// ============================================================================
// Sprint T: Adaptive Long-Context Hybrid DFlash2 <-> blk.40 MTP Scheduler
// Header-only, zero-allocation, zero-overhead C99/C11 state machine.
//
// Motivation (M2 Max Sprint T Profile):
//   - At short context (pos <= 2048), DFlash2's 2048-slot ring holds 100% of
//     context and achieves 131–213 tok/s (68%+ acceptance, 4.55 emit/round).
//   - At long context (pos > 2048, e.g. 18K code), DFlash2's 2K sliding ring
//     loses long-range context and drops to 44–54% acceptance (74.7–81.5 tok/s),
//     while blk.40 MTP retains full QSA sparse attention (73.5% acc, 101.6+ tok/s).
//   - MalmHybridSpecState monitors rolling EMA of DFlash2 acceptance and
//     emitted tok/ms at pos > long_ctx_pos (2048), routes to blk.40 MTP with
//     hysteresis when DFlash2 degrades, periodically re-probes DFlash2 with
//     exponential backoff to recover local bursts, and resets cleanly on new
//     prompts / prefix restores.
//
// Toggle: MALM_HYBRID_SPEC=1 (default when both has_dflash2 && has_mtp).
// ============================================================================

#ifndef MALM_HYBRID_SPEC_H
#define MALM_HYBRID_SPEC_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MALM_HYBRID_DRAFT_DFLASH2 = 0, // Draft with DFlash2 parallel block drafter
    MALM_HYBRID_DRAFT_MTP     = 1, // Draft with embedded blk.40 MTP drafter
    MALM_HYBRID_DRAFT_OTHER   = 2  // Zero-cost drafter (Tool-Jump / SAM): ignore for EMA
} MalmHybridDrafter;

typedef enum {
    MALM_HYBRID_MODE_DFLASH2   = 0,
    MALM_HYBRID_MODE_MTP       = 1,
    MALM_HYBRID_MODE_PROBE_DF2 = 2
} MalmHybridMode;

typedef struct {
    // Static capabilities & configuration
    uint32_t enabled;             // 1 when hybrid routing is active (both drafters + MALM_HYBRID_SPEC != 0)
    uint32_t has_dflash2;
    uint32_t has_mtp;
    uint32_t long_ctx_pos;        // pos threshold above which DFlash2 ring truncates (default 2048)
    uint32_t min_df2_rounds;      // warmup rounds at pos > long_ctx_pos before demoting (default 4)
    uint32_t probe_interval;      // initial MTP rounds between DFlash2 re-probes (default 24)
    uint32_t probe_max_interval;  // exponential backoff cap on failed re-probes (default 96)
    uint32_t probe_rounds;        // DFlash2 rounds per probe window (default 3)
    float    ema_alpha;           // EMA smoothing factor (default 0.25f)
    float    acc_demote_thresh;   // demote DF2 -> MTP when df2_acc_ema < this (default 0.56f)
    float    acc_promote_thresh;  // promote probe -> DF2 when probe_acc >= this (default 0.64f)
    float    tps_demote_ratio;    // demote if df2_tps < mtp_tps * this (default 0.92f)
    float    tps_promote_ratio;   // promote if probe_tps >= mtp_tps * this (default 1.04f)

    // Dynamic state (reset per prompt / KV reset)
    uint32_t mode;                // MalmHybridMode
    uint32_t df2_long_rounds;     // DFlash2 rounds observed at pos > long_ctx_pos
    uint32_t mtp_long_rounds;     // MTP rounds observed at pos > long_ctx_pos
    uint32_t mtp_since_probe;     // consecutive MTP rounds since last probe/demote
    uint32_t cur_probe_interval;  // current backoff interval
    uint32_t probe_done;          // completed rounds in current probe window
    float    probe_acc_sum;       // sum of acceptance rates in current probe window
    float    probe_tps_sum;       // sum of tok/ms in current probe window

    float    df2_acc_ema;         // rolling EMA of DFlash2 acceptance (0..1)
    float    df2_tps_ema;         // rolling EMA of DFlash2 throughput (tok/ms)
    float    mtp_acc_ema;         // rolling EMA of MTP acceptance (0..1)
    float    mtp_tps_ema;         // rolling EMA of MTP throughput (tok/ms)

    // Telemetry counters
    uint64_t total_df2_rounds;
    uint64_t total_mtp_rounds;
    uint64_t switches_to_mtp;
    uint64_t switches_to_df2;
    uint64_t probes_started;
    uint64_t probes_failed;
} MalmHybridSpecState;

static inline float malm_hybrid_clampf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// Reset dynamic per-turn / per-prompt state (call on KV reset, new prompt, or prefix restore).
// Preserves configuration & lifetime telemetry counters.
static inline void malm_hybrid_spec_reset(MalmHybridSpecState *st) {
    if (!st) return;
    st->mode               = st->has_dflash2 ? (uint32_t)MALM_HYBRID_MODE_DFLASH2
                                             : (uint32_t)MALM_HYBRID_MODE_MTP;
    st->df2_long_rounds    = 0u;
    st->mtp_long_rounds    = 0u;
    st->mtp_since_probe    = 0u;
    st->cur_probe_interval = st->probe_interval;
    st->probe_done         = 0u;
    st->probe_acc_sum      = 0.0f;
    st->probe_tps_sum      = 0.0f;
    st->df2_acc_ema        = 0.70f;
    st->df2_tps_ema        = 0.130f; // 130 tok/s prior
    st->mtp_acc_ema        = 0.72f;
    st->mtp_tps_ema        = 0.100f; // 100 tok/s prior
}

// Initialize scheduler with explicit parameters (deterministic, no getenv calls; ideal for unit tests).
static inline void malm_hybrid_spec_init_ex(
    MalmHybridSpecState *st,
    uint32_t has_dflash2,
    uint32_t has_mtp,
    uint32_t enable_hybrid
) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->has_dflash2        = has_dflash2 ? 1u : 0u;
    st->has_mtp            = has_mtp ? 1u : 0u;
    st->enabled            = (st->has_dflash2 && st->has_mtp && enable_hybrid) ? 1u : 0u;
    st->long_ctx_pos       = 2048u;
    st->min_df2_rounds     = 4u;
    st->probe_interval     = 24u;
    st->probe_max_interval = 96u;
    st->probe_rounds       = 3u;
    st->ema_alpha          = 0.25f;
    st->acc_demote_thresh  = 0.56f;
    st->acc_promote_thresh = 0.64f;
    st->tps_demote_ratio   = 0.92f;
    st->tps_promote_ratio  = 1.04f;
    malm_hybrid_spec_reset(st);
}

// Initialize scheduler from runtime capabilities + MALM_HYBRID_SPEC env var (default 1).
static inline void malm_hybrid_spec_init(
    MalmHybridSpecState *st,
    uint32_t has_dflash2,
    uint32_t has_mtp
) {
    const char *env_h = getenv("MALM_HYBRID_SPEC");
    uint32_t enable_hybrid = (!env_h || atoi(env_h) != 0) ? 1u : 0u;
    malm_hybrid_spec_init_ex(st, has_dflash2, has_mtp, enable_hybrid);
    if (!st || !st->enabled) return;

    const char *e_pos = getenv("MALM_HYBRID_LONG_POS");
    if (e_pos) {
        int v = atoi(e_pos);
        if (v >= 256 && v <= 131072) st->long_ctx_pos = (uint32_t)v;
    }
    const char *e_lo = getenv("MALM_HYBRID_ACC_LO");
    if (e_lo) {
        st->acc_demote_thresh = malm_hybrid_clampf((float)atof(e_lo), 0.10f, 0.90f);
    }
    const char *e_hi = getenv("MALM_HYBRID_ACC_HI");
    if (e_hi) {
        float hi = malm_hybrid_clampf((float)atof(e_hi), 0.15f, 0.95f);
        if (hi < st->acc_demote_thresh + 0.04f) hi = st->acc_demote_thresh + 0.04f;
        st->acc_promote_thresh = hi;
    }
    const char *e_pi = getenv("MALM_HYBRID_PROBE_INT");
    if (e_pi) {
        int v = atoi(e_pi);
        if (v >= 4 && v <= 512) {
            st->probe_interval     = (uint32_t)v;
            st->cur_probe_interval = (uint32_t)v;
            if (st->probe_max_interval < st->probe_interval) {
                st->probe_max_interval = st->probe_interval;
            }
        }
    }
}

// Query whether blk.40 MTP KV/h_pending state must be kept warm during prefill/decode.
static inline uint32_t malm_hybrid_spec_need_mtp_state(const MalmHybridSpecState *st) {
    if (!st || !st->has_mtp) return 0u;
    if (!st->has_dflash2) return 1u;
    return st->enabled;
}

// Select which drafter to invoke for the current speculative round at `pos`.
// Pass `df2_ready` and `mtp_ready` from live engine cache invariants.
static inline MalmHybridDrafter malm_hybrid_spec_choose(
    const MalmHybridSpecState *st,
    uint32_t pos,
    uint32_t df2_ready,
    uint32_t mtp_ready
) {
    if (!st) return df2_ready ? MALM_HYBRID_DRAFT_DFLASH2 : MALM_HYBRID_DRAFT_MTP;
    if (!st->enabled) {
        if (st->has_dflash2 && df2_ready) return MALM_HYBRID_DRAFT_DFLASH2;
        return MALM_HYBRID_DRAFT_MTP;
    }
    if (!df2_ready && mtp_ready) return MALM_HYBRID_DRAFT_MTP;
    if (df2_ready && !mtp_ready) return MALM_HYBRID_DRAFT_DFLASH2;
    if (!df2_ready && !mtp_ready) return MALM_HYBRID_DRAFT_MTP;

    // Inside DFlash2's 2048-token sliding window, DFlash2 sees 100% of context -> always use DFlash2!
    if (pos <= st->long_ctx_pos) {
        return MALM_HYBRID_DRAFT_DFLASH2;
    }

    if (st->mode == (uint32_t)MALM_HYBRID_MODE_MTP) {
        return MALM_HYBRID_DRAFT_MTP;
    }
    return MALM_HYBRID_DRAFT_DFLASH2;
}

// Observe one completed speculative round and advance the state machine.
// - `drafter`: which drafter produced the candidates (OTHER/drafted==0 ignored for EMA)
// - `pos`: starting position of the round
// - `drafted`: K (number of drafted tokens, >= 1)
// - `accepted`: m (number of accepted draft tokens, 0..K)
// - `emitted`: m + 1 (total tokens emitted this round, >= 1)
// - `round_ms`: total round wall-clock time in milliseconds (> 0)
static inline void malm_hybrid_spec_observe(
    MalmHybridSpecState *st,
    MalmHybridDrafter drafter,
    uint32_t pos,
    uint32_t drafted,
    uint32_t accepted,
    uint32_t emitted,
    float round_ms
) {
    if (!st || !st->enabled) return;
    if (drafter == MALM_HYBRID_DRAFT_OTHER || drafted == 0u) return;

    float acc = malm_hybrid_clampf((float)accepted / (float)drafted, 0.0f, 1.0f);
    float tps = (round_ms > 0.05f && emitted > 0u) ? ((float)emitted / round_ms) : 0.0f;

    if (drafter == MALM_HYBRID_DRAFT_DFLASH2) {
        st->total_df2_rounds++;
    } else if (drafter == MALM_HYBRID_DRAFT_MTP) {
        st->total_mtp_rounds++;
    }

    // Do not let short-context rounds trigger long-context demotions or skew long-ctx stats.
    if (pos <= st->long_ctx_pos) {
        if (st->mode != (uint32_t)MALM_HYBRID_MODE_DFLASH2) {
            st->mode            = (uint32_t)MALM_HYBRID_MODE_DFLASH2;
            st->mtp_since_probe = 0u;
            st->probe_done      = 0u;
        }
        return;
    }

    float a = st->ema_alpha;

    if (drafter == MALM_HYBRID_DRAFT_DFLASH2) {
        if (st->mode == (uint32_t)MALM_HYBRID_MODE_PROBE_DF2) {
            st->probe_done++;
            st->probe_acc_sum += acc;
            st->probe_tps_sum += tps;

            if (st->probe_done >= st->probe_rounds) {
                float p_acc = st->probe_acc_sum / (float)st->probe_done;
                float p_tps = st->probe_tps_sum / (float)st->probe_done;
                int acc_ok  = (p_acc >= st->acc_promote_thresh);
                int tps_ok  = (st->mtp_long_rounds < 3u) ||
                              (p_tps <= 0.0f) ||
                              (st->mtp_tps_ema <= 0.0f) ||
                              (p_tps >= st->mtp_tps_ema * st->tps_promote_ratio);
                if (acc_ok && tps_ok) {
                    st->mode               = (uint32_t)MALM_HYBRID_MODE_DFLASH2;
                    st->df2_acc_ema        = p_acc;
                    if (p_tps > 0.0f) st->df2_tps_ema = p_tps;
                    st->df2_long_rounds    = st->probe_done;
                    st->cur_probe_interval = st->probe_interval;
                    st->mtp_since_probe    = 0u;
                    st->switches_to_df2++;
                } else {
                    st->mode            = (uint32_t)MALM_HYBRID_MODE_MTP;
                    st->mtp_since_probe = 0u;
                    uint32_t next_int   = st->cur_probe_interval * 2u;
                    if (next_int > st->probe_max_interval) next_int = st->probe_max_interval;
                    st->cur_probe_interval = next_int;
                    st->probes_failed++;
                }
                st->probe_done    = 0u;
                st->probe_acc_sum = 0.0f;
                st->probe_tps_sum = 0.0f;
            }
            return;
        }

        // Normal long-context DFlash2 tracking
        if (st->df2_long_rounds == 0u) {
            st->df2_acc_ema = acc;
            if (tps > 0.0f) st->df2_tps_ema = tps;
        } else {
            st->df2_acc_ema = (1.0f - a) * st->df2_acc_ema + a * acc;
            if (tps > 0.0f) {
                st->df2_tps_ema = (1.0f - a) * st->df2_tps_ema + a * tps;
            }
        }
        st->df2_long_rounds++;

        if (st->df2_long_rounds >= st->min_df2_rounds) {
            int low_acc = (st->df2_acc_ema < st->acc_demote_thresh);
            int low_tps = (st->mtp_long_rounds >= 3u) &&
                          (st->df2_tps_ema > 0.0f) &&
                          (st->mtp_tps_ema > 0.0f) &&
                          (st->df2_tps_ema < st->mtp_tps_ema * st->tps_demote_ratio);
            if (low_acc || low_tps) {
                st->mode            = (uint32_t)MALM_HYBRID_MODE_MTP;
                st->mtp_since_probe = 0u;
                st->probe_done      = 0u;
                st->probe_acc_sum   = 0.0f;
                st->probe_tps_sum   = 0.0f;
                st->switches_to_mtp++;
            }
        }
        return;
    }

    if (drafter == MALM_HYBRID_DRAFT_MTP) {
        if (st->mtp_long_rounds == 0u) {
            st->mtp_acc_ema = acc;
            if (tps > 0.0f) st->mtp_tps_ema = tps;
        } else {
            st->mtp_acc_ema = (1.0f - a) * st->mtp_acc_ema + a * acc;
            if (tps > 0.0f) {
                st->mtp_tps_ema = (1.0f - a) * st->mtp_tps_ema + a * tps;
            }
        }
        st->mtp_long_rounds++;

        if (st->mode == (uint32_t)MALM_HYBRID_MODE_MTP && st->probe_interval > 0u && st->probe_rounds > 0u) {
            st->mtp_since_probe++;
            if (st->mtp_since_probe >= st->cur_probe_interval) {
                st->mode          = (uint32_t)MALM_HYBRID_MODE_PROBE_DF2;
                st->probe_done    = 0u;
                st->probe_acc_sum = 0.0f;
                st->probe_tps_sum = 0.0f;
                st->probes_started++;
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif // MALM_HYBRID_SPEC_H
