#ifndef MALM_SAM_DRAFT_H
#define MALM_SAM_DRAFT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. O(1) Dynamic Suffix Automaton (SAM-Decoding)
//    - Supports up to 32,768 tokens (<= 65,535 states, <= 98,300 transitions)
//    - Single flat open-addressed hash table with intrusive per-state edge list
//    - Total host RAM at 32K ctx: 3.75 MiB (< 4 MiB), zero malloc per token
// ============================================================================

#define MALM_SAM_MAX_CTX_CAP 32768u
#define MALM_SAM_NONE        0xFFFFu
#define MALM_SAM_SLOT_NONE   0xFFFFFFFFu

typedef struct {
    uint32_t tok;
    uint32_t next_slot;
    uint16_t state; // MALM_SAM_NONE = empty slot
    uint16_t dst;
} MalmSamEdge; // 12 bytes

typedef struct {
    uint16_t    *len;
    uint16_t    *link;
    uint16_t    *first_pos;
    uint16_t    *last_pos;
    uint32_t    *head;
    MalmSamEdge *ht;
    uint32_t     max_ctx;
    uint32_t     max_states;
    uint32_t     ht_cap;
    uint32_t     ht_mask;
    uint32_t     n_states;
    uint32_t     n_edges;
    uint32_t     built_len;
    uint16_t     last;
    uint16_t     m_state;
    uint16_t     m_len;
} MalmSam;

static inline uint32_t malm_sam_hash(uint16_t state, uint32_t tok) {
    uint64_t x = ((uint64_t)state << 32) ^ (uint64_t)tok;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x;
}

static inline void malm_sam_reset(MalmSam *sam) {
    if (!sam || !sam->ht) return;
    if (sam->n_edges > 0u) {
        if (sam->n_edges > (sam->ht_cap >> 3)) {
            memset(sam->ht, 0xFF, (size_t)sam->ht_cap * sizeof(MalmSamEdge));
        } else {
            for (uint32_t s = 0u; s < sam->n_states; ++s) {
                uint32_t sl = sam->head[s];
                while (sl != MALM_SAM_SLOT_NONE) {
                    uint32_t nxt = sam->ht[sl].next_slot;
                    sam->ht[sl].state = MALM_SAM_NONE;
                    sl = nxt;
                }
            }
        }
    }
    sam->n_states     = 1u;
    sam->n_edges      = 0u;
    sam->built_len    = 0u;
    sam->last         = 0u;
    sam->m_state      = 0u;
    sam->m_len        = 0u;
    sam->len[0]       = 0u;
    sam->link[0]      = MALM_SAM_NONE;
    sam->first_pos[0] = 0u;
    sam->last_pos[0]  = 0u;
    sam->head[0]      = MALM_SAM_SLOT_NONE;
}

static inline int malm_sam_init(MalmSam *sam, uint32_t max_ctx) {
    if (!sam) return 0;
    memset(sam, 0, sizeof(*sam));
    uint32_t cap = max_ctx;
    if (cap < 256u) cap = 256u;
    if (cap > MALM_SAM_MAX_CTX_CAP) cap = MALM_SAM_MAX_CTX_CAP;

    uint32_t max_states = cap * 2u;
    if (max_states > 65535u) max_states = 65535u; // reserve 0xFFFF for MALM_SAM_NONE

    uint32_t ht_cap = 2048u;
    uint32_t min_ht = cap * 6u; // <= 50% load factor (<= 37.5% at 32K)
    while (ht_cap < min_ht) ht_cap <<= 1u;

    sam->len       = (uint16_t *)malloc((size_t)max_states * sizeof(uint16_t));
    sam->link      = (uint16_t *)malloc((size_t)max_states * sizeof(uint16_t));
    sam->first_pos = (uint16_t *)malloc((size_t)max_states * sizeof(uint16_t));
    sam->last_pos  = (uint16_t *)malloc((size_t)max_states * sizeof(uint16_t));
    sam->head      = (uint32_t *)malloc((size_t)max_states * sizeof(uint32_t));
    sam->ht        = (MalmSamEdge *)malloc((size_t)ht_cap * sizeof(MalmSamEdge));
    if (!sam->len || !sam->link || !sam->first_pos || !sam->last_pos || !sam->head || !sam->ht) {
        free(sam->len);
        free(sam->link);
        free(sam->first_pos);
        free(sam->last_pos);
        free(sam->head);
        free(sam->ht);
        memset(sam, 0, sizeof(*sam));
        return 0;
    }

    sam->max_ctx    = cap;
    sam->max_states = max_states;
    sam->ht_cap     = ht_cap;
    sam->ht_mask    = ht_cap - 1u;
    memset(sam->ht, 0xFF, (size_t)ht_cap * sizeof(MalmSamEdge));
    sam->n_edges    = 0u;
    sam->n_states   = 0u;
    malm_sam_reset(sam);
    return 1;
}

static inline void malm_sam_free(MalmSam *sam) {
    if (!sam) return;
    free(sam->len);
    free(sam->link);
    free(sam->first_pos);
    free(sam->last_pos);
    free(sam->head);
    free(sam->ht);
    memset(sam, 0, sizeof(*sam));
}

static inline size_t malm_sam_bytes(const MalmSam *sam) {
    if (!sam || !sam->ht) return 0u;
    return (size_t)sam->max_states * (4u * sizeof(uint16_t) + sizeof(uint32_t)) +
           (size_t)sam->ht_cap * sizeof(MalmSamEdge);
}

static inline uint16_t malm_sam_ht_get(const MalmSam *sam, uint16_t state, uint32_t tok) {
    uint32_t mask = sam->ht_mask;
    uint32_t idx  = malm_sam_hash(state, tok) & mask;
    const MalmSamEdge *ht = sam->ht;
    for (;;) {
        uint16_t st = ht[idx].state;
        if (st == MALM_SAM_NONE) return MALM_SAM_NONE;
        if (st == state && ht[idx].tok == tok) return ht[idx].dst;
        idx = (idx + 1u) & mask;
    }
}

static inline void malm_sam_ht_set(MalmSam *sam, uint16_t state, uint32_t tok, uint16_t dst) {
    uint32_t mask = sam->ht_mask;
    uint32_t idx  = malm_sam_hash(state, tok) & mask;
    MalmSamEdge *ht = sam->ht;
    for (;;) {
        uint16_t st = ht[idx].state;
        if (st == MALM_SAM_NONE) {
            ht[idx].tok       = tok;
            ht[idx].next_slot = sam->head[state];
            ht[idx].state     = state;
            ht[idx].dst       = dst;
            sam->head[state]  = idx;
            sam->n_edges++;
            return;
        }
        if (st == state && ht[idx].tok == tok) {
            ht[idx].dst = dst;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

// Incremental O(1) amortized SAM extension + online longest-suffix matcher update.
static inline void malm_sam_extend(MalmSam *sam, uint32_t tok, uint32_t pos) {
    if (!sam || !sam->ht || pos != sam->built_len || pos >= sam->max_ctx) return;
    if (sam->n_states >= sam->max_states) return;

    // 1. Advance online matcher (m_state, m_len) on `tok` against SAM(T[0..pos-1])
    uint16_t ms = sam->m_state;
    uint16_t ml = sam->m_len;
    uint16_t nxt;
    while (ms != 0u && (nxt = malm_sam_ht_get(sam, ms, tok)) == MALM_SAM_NONE) {
        ms = sam->link[ms];
        ml = sam->len[ms];
    }
    nxt = malm_sam_ht_get(sam, ms, tok);
    if (nxt != MALM_SAM_NONE) {
        ms = nxt;
        ml = (uint16_t)(ml + 1u);
    } else {
        ms = 0u;
        ml = 0u;
    }
    sam->m_state = ms;
    sam->m_len   = ml;

    // 2. Standard Blumer/Ukkonen SAM extension for (tok, pos)
    uint16_t cur = (uint16_t)(sam->n_states++);
    sam->len[cur]       = (uint16_t)(sam->len[sam->last] + 1u);
    sam->link[cur]      = 0u;
    sam->first_pos[cur] = (uint16_t)pos;
    sam->last_pos[cur]  = (uint16_t)pos;
    sam->head[cur]      = MALM_SAM_SLOT_NONE;

    uint16_t p = sam->last;
    while (p != MALM_SAM_NONE && malm_sam_ht_get(sam, p, tok) == MALM_SAM_NONE) {
        malm_sam_ht_set(sam, p, tok, cur);
        p = sam->link[p];
    }

    if (p == MALM_SAM_NONE) {
        sam->link[cur] = 0u;
    } else {
        uint16_t q = malm_sam_ht_get(sam, p, tok);
        if ((uint32_t)sam->len[p] + 1u == (uint32_t)sam->len[q]) {
            sam->link[cur] = q;
        } else if (sam->n_states < sam->max_states) {
            uint16_t clone = (uint16_t)(sam->n_states++);
            sam->len[clone]       = (uint16_t)(sam->len[p] + 1u);
            sam->link[clone]      = sam->link[q];
            sam->first_pos[clone] = sam->first_pos[q];
            sam->last_pos[clone]  = sam->last_pos[q];
            sam->head[clone]      = MALM_SAM_SLOT_NONE;

            for (uint32_t sl = sam->head[q]; sl != MALM_SAM_SLOT_NONE; sl = sam->ht[sl].next_slot) {
                malm_sam_ht_set(sam, clone, sam->ht[sl].tok, sam->ht[sl].dst);
            }
            while (p != MALM_SAM_NONE && malm_sam_ht_get(sam, p, tok) == q) {
                malm_sam_ht_set(sam, p, tok, clone);
                p = sam->link[p];
            }
            sam->link[q]   = clone;
            sam->link[cur] = clone;
            if (sam->m_state == q && sam->m_len <= sam->len[clone]) {
                sam->m_state = clone;
            }
        }
    }

    // 3. Propagate most-recent occurrence `pos` along bounded suffix-link chain (O(1))
    uint16_t anc = sam->link[cur];
    for (uint32_t hops = 0u; hops < 32u && anc != 0u && anc != MALM_SAM_NONE; ++hops) {
        sam->last_pos[anc] = (uint16_t)pos;
        anc = sam->link[anc];
    }

    sam->last      = cur;
    sam->built_len = pos + 1u;
}

static inline void malm_sam_rebuild(MalmSam *sam, const uint32_t *tokens, uint32_t len) {
    malm_sam_reset(sam);
    if (!sam || !sam->ht || !tokens) return;
    uint32_t n = (len > sam->max_ctx) ? sam->max_ctx : len;
    for (uint32_t i = 0u; i < n; ++i) {
        malm_sam_extend(sam, tokens[i], i);
    }
}

// Read-only O(1) amortized exact longest-suffix match of (live_tokens[0..pos-1], last_tok)
// against live_tokens[0..pos-1]. Returns 1 if match_len >= 1, else 0.
static inline int malm_sam_match_suffix(
    const MalmSam *sam,
    uint32_t last_tok,
    const uint32_t *live_tokens,
    uint32_t pos,
    uint32_t *match_len_out,
    uint32_t *match_end_pos_out
) {
    (void)live_tokens;
    if (match_len_out) *match_len_out = 0u;
    if (match_end_pos_out) *match_end_pos_out = 0u;
    if (!sam || !sam->ht || pos == 0u || sam->built_len != pos) return 0;

    uint16_t ms = sam->m_state;
    uint16_t ml = sam->m_len;
    uint16_t nxt;
    while (ms != 0u && (nxt = malm_sam_ht_get(sam, ms, last_tok)) == MALM_SAM_NONE) {
        ms = sam->link[ms];
        ml = sam->len[ms];
    }
    nxt = malm_sam_ht_get(sam, ms, last_tok);
    if (nxt == MALM_SAM_NONE) return 0;

    uint32_t mlen = (uint32_t)ml + 1u;
    uint32_t ep   = (uint32_t)sam->last_pos[nxt];
    if (ep + 2u >= pos && (uint32_t)sam->first_pos[nxt] + 2u < pos) {
        ep = (uint32_t)sam->first_pos[nxt];
    }
    if (match_len_out) *match_len_out = mlen;
    if (match_end_pos_out) *match_end_pos_out = ep;
    return 1;
}

// ============================================================================
// 2. Zero-Cost Bigram Token Recycling Table (< 1 MiB host RAM)
//    - 32,768 sets x 2-way = 65,536 entries x 12 B = 768 KiB
//    - Populated from accepted target tokens; appends 1-2 high-hit continuations
//      into idle M <= 7 verify wave lanes when blk.40 confidence gate stops early
// ============================================================================

#define MALM_RECYCLE_SETS 32768u
#define MALM_RECYCLE_CAP  (MALM_RECYCLE_SETS * 2u)

typedef struct {
    uint32_t key_hi;   // 32-bit hash fingerprint (0 = empty)
    uint32_t next_tok; // predicted continuation token
    uint16_t hits;     // confirmation count (saturating)
    uint16_t _pad;
} MalmRecycleEntry; // 12 bytes

typedef struct {
    MalmRecycleEntry *entries;
} MalmTokenRecycle;

static inline uint64_t malm_recycle_hash(uint32_t prev2, uint32_t prev1) {
    uint64_t x = ((uint64_t)prev2 << 32) | (uint64_t)prev1;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline void malm_recycle_reset(MalmTokenRecycle *tr) {
    if (!tr || !tr->entries) return;
    memset(tr->entries, 0, (size_t)MALM_RECYCLE_CAP * sizeof(MalmRecycleEntry));
}

static inline int malm_recycle_init(MalmTokenRecycle *tr) {
    if (!tr) return 0;
    tr->entries = (MalmRecycleEntry *)calloc((size_t)MALM_RECYCLE_CAP, sizeof(MalmRecycleEntry));
    return tr->entries != NULL;
}

static inline void malm_recycle_free(MalmTokenRecycle *tr) {
    if (!tr) return;
    free(tr->entries);
    tr->entries = NULL;
}

static inline size_t malm_recycle_bytes(const MalmTokenRecycle *tr) {
    return (tr && tr->entries) ? ((size_t)MALM_RECYCLE_CAP * sizeof(MalmRecycleEntry)) : 0u;
}

static inline void malm_recycle_update(MalmTokenRecycle *tr, uint32_t prev2, uint32_t prev1, uint32_t next_tok) {
    if (!tr || !tr->entries) return;
    uint64_t h = malm_recycle_hash(prev2, prev1);
    uint32_t base = (uint32_t)(h & (MALM_RECYCLE_SETS - 1u)) * 2u;
    uint32_t tag  = (uint32_t)(h >> 32);
    if (tag == 0u) tag = 1u;

    MalmRecycleEntry *w = &tr->entries[base];
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (w[i].key_hi == tag) {
            if (w[i].next_tok == next_tok) {
                if (w[i].hits < 0xFFFFu) w[i].hits++;
            } else if (w[i].hits <= 1u) {
                w[i].next_tok = next_tok;
                w[i].hits     = 1u;
            } else {
                w[i].hits >>= 1u;
            }
            return;
        }
    }
    uint32_t vic = (w[0].key_hi == 0u) ? 0u : ((w[1].key_hi == 0u) ? 1u : ((w[0].hits <= w[1].hits) ? 0u : 1u));
    w[vic].key_hi   = tag;
    w[vic].next_tok = next_tok;
    w[vic].hits     = 1u;
}

static inline int malm_recycle_lookup(
    const MalmTokenRecycle *tr,
    uint32_t prev2,
    uint32_t prev1,
    uint32_t *next_tok_out,
    uint16_t *hits_out
) {
    if (!tr || !tr->entries) return 0;
    uint64_t h = malm_recycle_hash(prev2, prev1);
    uint32_t base = (uint32_t)(h & (MALM_RECYCLE_SETS - 1u)) * 2u;
    uint32_t tag  = (uint32_t)(h >> 32);
    if (tag == 0u) tag = 1u;

    const MalmRecycleEntry *w = &tr->entries[base];
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (w[i].key_hi == tag) {
            if (next_tok_out) *next_tok_out = w[i].next_tok;
            if (hits_out) *hits_out = w[i].hits;
            return 1;
        }
    }
    return 0;
}

static inline void malm_recycle_rebuild(MalmTokenRecycle *tr, const uint32_t *tokens, uint32_t len) {
    malm_recycle_reset(tr);
    if (!tr || !tr->entries || !tokens || len < 3u) return;
    for (uint32_t i = 2u; i < len; ++i) {
        malm_recycle_update(tr, tokens[i - 2u], tokens[i - 1u], tokens[i]);
    }
}

#ifdef __cplusplus
}
#endif

#endif // MALM_SAM_DRAFT_H
