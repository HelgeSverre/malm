// ============================================================================
// Mode C1 Continuous Batching & Unified Paged KV Allocator
// Pure-C header-only 256-token page pool + CoW prefix sharing & refcount mgr.
// ============================================================================

#ifndef MALM_PAGED_KV_H
#define MALM_PAGED_KV_H

#include "multislot_meta.h"
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t src_phys_page;
    uint32_t dst_phys_page;
    uint32_t n_toks;
} MalmPageCopyOp;

typedef struct {
    uint32_t total_pages;   // physical pages currently backing unified KV pool (<= MALM_MS_MAX_PAGES_SLOT)
    uint32_t free_count;
    uint16_t refcnt[MALM_MS_MAX_PAGES_SLOT]; // 0 = free, 1 = exclusively owned writable, >= 2 = shared CoW read-only
    uint8_t  slot_active[MALM_MS_MAX_SLOTS];
    uint32_t slot_num_pages[MALM_MS_MAX_SLOTS]; // number of mapped logical pages for slot sid
    uint32_t slot_len[MALM_MS_MAX_SLOTS];       // current valid token count for slot sid
    uint32_t slot_pages[MALM_MS_MAX_SLOTS][MALM_MS_MAX_PAGES_SLOT]; // logical page -> physical page
} MalmPagedKVPool;

// Overflow-safe ceil(toks / MALM_MS_PAGE_TOKENS).
static inline uint32_t malm_pkv_pages_for_toks(uint32_t toks) {
    if (toks == 0u) return 0u;
    return ((toks - 1u) >> MALM_MS_PAGE_SHIFT) + 1u;
}

// Internal helper: allocates one free physical page with refcnt = 1.
static inline int malm_pkv_alloc_page_internal(MalmPagedKVPool *p, uint32_t *out_phys) {
    if (!p || !out_phys || p->free_count == 0u) return 0;
    for (uint32_t pg = 0u; pg < p->total_pages; ++pg) {
        if (p->refcnt[pg] == 0u) {
            p->refcnt[pg] = 1u;
            p->free_count--;
            *out_phys = pg;
            return 1;
        }
    }
    return 0;
}

// 1. Initialize unified paged KV pool with `total_pages` physical pages (clamped <= MALM_MS_MAX_PAGES_SLOT).
static inline void malm_pkv_init(MalmPagedKVPool *p, uint32_t total_pages) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    if (total_pages > MALM_MS_MAX_PAGES_SLOT) {
        total_pages = MALM_MS_MAX_PAGES_SLOT;
    }
    p->total_pages = total_pages;
    p->free_count  = total_pages;
}

// 2. Grow or shrink backing physical page pool.
//    - Growing increases total_pages and free_count cleanly.
//    - Shrinking ONLY succeeds if every physical page >= new_total_pages has refcnt == 0.
static inline int malm_pkv_resize_pool(MalmPagedKVPool *p, uint32_t new_total_pages) {
    if (!p || new_total_pages > MALM_MS_MAX_PAGES_SLOT) return 0;
    if (new_total_pages == p->total_pages) return 1;

    if (new_total_pages > p->total_pages) {
        uint32_t added = new_total_pages - p->total_pages;
        for (uint32_t pg = p->total_pages; pg < new_total_pages; ++pg) {
            p->refcnt[pg] = 0u;
        }
        p->total_pages = new_total_pages;
        p->free_count += added;
        return 1;
    }

    // Shrinking: verify all pages in [new_total_pages .. total_pages) are unreferenced.
    for (uint32_t pg = new_total_pages; pg < p->total_pages; ++pg) {
        if (p->refcnt[pg] != 0u) return 0;
    }
    uint32_t removed = p->total_pages - new_total_pages;
    if (p->free_count < removed) return 0;
    p->free_count -= removed;
    p->total_pages = new_total_pages;
    return 1;
}

// 3. Acquire first inactive slot [0..MALM_MS_MAX_SLOTS-1]. Returns 1 on success, 0 if full.
static inline int malm_pkv_slot_acquire(MalmPagedKVPool *p, uint32_t *out_sid) {
    if (!p || !out_sid) return 0;
    for (uint32_t sid = 0u; sid < MALM_MS_MAX_SLOTS; ++sid) {
        if (!p->slot_active[sid]) {
            p->slot_active[sid]    = 1u;
            p->slot_num_pages[sid] = 0u;
            p->slot_len[sid]       = 0u;
            memset(p->slot_pages[sid], 0, sizeof(p->slot_pages[sid]));
            *out_sid = sid;
            return 1;
        }
    }
    return 0;
}

// 4. Zero-copy adoption of existing linear tokens [0 .. existing_toks) into identity physical pages [0 .. n_pages-1].
//    Fails cleanly (returns 0, no mutation) if slot already holds pages, n_pages > total_pages,
//    or any physical page in [0 .. n_pages-1] is already referenced.
static inline int malm_pkv_slot_adopt_identity(MalmPagedKVPool *p, uint32_t sid, uint32_t existing_toks) {
    if (!p || sid >= MALM_MS_MAX_SLOTS) return 0;
    if (p->slot_num_pages[sid] != 0u) return 0;

    uint32_t n_pages = malm_pkv_pages_for_toks(existing_toks);
    if (n_pages > p->total_pages || n_pages > p->free_count) return 0;
    for (uint32_t i = 0u; i < n_pages; ++i) {
        if (p->refcnt[i] != 0u) return 0;
    }

    memset(p->slot_pages[sid], 0, sizeof(p->slot_pages[sid]));
    p->slot_active[sid] = 1u;
    for (uint32_t i = 0u; i < n_pages; ++i) {
        p->slot_pages[sid][i] = i;
        p->refcnt[i] = 1u;
    }
    p->free_count         -= n_pages;
    p->slot_num_pages[sid] = n_pages;
    p->slot_len[sid]       = existing_toks;
    return 1;
}

// 5. Ensure slot `sid` has exclusively owned writable (refcnt == 1) physical pages covering [start_tok .. end_tok).
//    If `start_tok` falls inside an existing mapped page whose refcnt > 1 (shared CoW page),
//    breaks CoW by allocating a fresh page and emits `*out_cow = { old_p, new_p, start_tok & 255u }`
//    (`*out_has_cow = 1`) when `start_tok & 255u > 0` so the caller copies the partial page prefix.
//    Pre-checks exact free page count before mutating so failure (0) NEVER leaks pages.
static inline int malm_pkv_slot_ensure_writable(
    MalmPagedKVPool *p,
    uint32_t sid,
    uint32_t start_tok,
    uint32_t end_tok,
    MalmPageCopyOp *out_cow,
    uint32_t *out_has_cow
) {
    if (out_has_cow) *out_has_cow = 0u;
    if (out_cow) {
        out_cow->src_phys_page = 0u;
        out_cow->dst_phys_page = 0u;
        out_cow->n_toks        = 0u;
    }

    if (!p || sid >= MALM_MS_MAX_SLOTS || !p->slot_active[sid]) return 0;
    if (end_tok < start_tok) return 0;
    if (end_tok == start_tok) return 1;

    uint32_t need_pages = malm_pkv_pages_for_toks(end_tok);
    if (need_pages > MALM_MS_MAX_PAGES_SLOT || need_pages > p->total_pages) return 0;

    uint32_t cur_pages = p->slot_num_pages[sid];
    if (cur_pages > MALM_MS_MAX_PAGES_SLOT) return 0;

    uint32_t first_lp = start_tok >> MALM_MS_PAGE_SHIFT;
    uint32_t last_lp  = (end_tok - 1u) >> MALM_MS_PAGE_SHIFT;
    uint32_t cow_prefix_toks = start_tok & MALM_MS_PAGE_MASK;

    // Pre-check phase: validate mappings and compute exact number of fresh physical pages needed.
    uint32_t cow_pages = 0u;
    if (first_lp < cur_pages) {
        uint32_t exist_last = (last_lp < cur_pages) ? last_lp : (cur_pages - 1u);
        for (uint32_t lp = first_lp; lp <= exist_last; ++lp) {
            uint32_t old_p = p->slot_pages[sid][lp];
            if (old_p >= p->total_pages || p->refcnt[old_p] == 0u) return 0;
            if (p->refcnt[old_p] > 1u) {
                if (lp == first_lp && cow_prefix_toks > 0u && (!out_cow || !out_has_cow)) {
                    return 0;
                }
                cow_pages++;
            }
        }
    }

    uint32_t add_pages  = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0u;
    uint32_t total_need = cow_pages + add_pages;
    if (total_need > p->free_count) return 0;

    // Verify pool actually has `total_need` free slots before mutating anything.
    if (total_need > 0u) {
        uint32_t avail = 0u;
        for (uint32_t pg = 0u; pg < p->total_pages && avail < total_need; ++pg) {
            if (p->refcnt[pg] == 0u) avail++;
        }
        if (avail < total_need) return 0;
    }

    // Commit phase (guaranteed not to fail).
    if (first_lp < cur_pages) {
        uint32_t exist_last = (last_lp < cur_pages) ? last_lp : (cur_pages - 1u);
        for (uint32_t lp = first_lp; lp <= exist_last; ++lp) {
            uint32_t old_p = p->slot_pages[sid][lp];
            if (p->refcnt[old_p] > 1u) {
                uint32_t new_p = 0u;
                (void)malm_pkv_alloc_page_internal(p, &new_p);
                p->refcnt[old_p]--;
                p->slot_pages[sid][lp] = new_p;
                if (lp == first_lp && cow_prefix_toks > 0u) {
                    out_cow->src_phys_page = old_p;
                    out_cow->dst_phys_page = new_p;
                    out_cow->n_toks        = cow_prefix_toks;
                    *out_has_cow           = 1u;
                }
            }
        }
    }

    for (uint32_t lp = cur_pages; lp < need_pages; ++lp) {
        uint32_t new_p = 0u;
        (void)malm_pkv_alloc_page_internal(p, &new_p);
        p->slot_pages[sid][lp] = new_p;
    }
    if (need_pages > cur_pages) {
        p->slot_num_pages[sid] = need_pages;
    }
    return 1;
}

// 6. Share `prefix_toks` tokens from active `src_sid` into freshly acquired empty `dst_sid`.
//    - Full pages (prefix_toks >> 8): zero-copy CoW share (refcnt++).
//    - Partial tail (prefix_toks & 255): allocates 1 private physical page and sets *out_tail_copy.
//    Pre-checks free page availability before mutating so failure leaves pool untouched.
static inline int malm_pkv_slot_share_prefix(
    MalmPagedKVPool *p,
    uint32_t dst_sid,
    uint32_t src_sid,
    uint32_t prefix_toks,
    MalmPageCopyOp *out_tail_copy,
    uint32_t *out_has_tail_copy
) {
    if (out_has_tail_copy) *out_has_tail_copy = 0u;
    if (out_tail_copy) {
        out_tail_copy->src_phys_page = 0u;
        out_tail_copy->dst_phys_page = 0u;
        out_tail_copy->n_toks        = 0u;
    }

    if (!p || dst_sid >= MALM_MS_MAX_SLOTS || src_sid >= MALM_MS_MAX_SLOTS) return 0;
    if (dst_sid == src_sid) return 0;
    if (!p->slot_active[src_sid] || !p->slot_active[dst_sid]) return 0;
    if (p->slot_num_pages[dst_sid] != 0u || p->slot_len[dst_sid] != 0u) return 0;
    if (prefix_toks > p->slot_len[src_sid]) return 0;

    uint32_t n_full    = prefix_toks >> MALM_MS_PAGE_SHIFT;
    uint32_t tail_toks = prefix_toks & MALM_MS_PAGE_MASK;
    uint32_t need_src  = n_full + (tail_toks > 0u ? 1u : 0u);
    if (need_src > p->slot_num_pages[src_sid] || need_src > MALM_MS_MAX_PAGES_SLOT) return 0;

    uint32_t need_free = (tail_toks > 0u) ? 1u : 0u;
    if (tail_toks > 0u && (!out_tail_copy || !out_has_tail_copy)) return 0;
    if (p->free_count < need_free) return 0;

    for (uint32_t lp = 0u; lp < need_src; ++lp) {
        uint32_t sp = p->slot_pages[src_sid][lp];
        if (sp >= p->total_pages || p->refcnt[sp] == 0u) return 0;
        if (lp < n_full && p->refcnt[sp] == UINT16_MAX) return 0;
    }

    // Allocate private tail page first (before mutating refcnts) so failure is atomic.
    uint32_t dst_tail = 0u;
    if (tail_toks > 0u) {
        if (!malm_pkv_alloc_page_internal(p, &dst_tail)) return 0;
    }

    for (uint32_t lp = 0u; lp < n_full; ++lp) {
        uint32_t sp = p->slot_pages[src_sid][lp];
        p->refcnt[sp]++;
        p->slot_pages[dst_sid][lp] = sp;
    }
    if (tail_toks > 0u) {
        uint32_t src_tail = p->slot_pages[src_sid][n_full];
        p->slot_pages[dst_sid][n_full] = dst_tail;
        out_tail_copy->src_phys_page   = src_tail;
        out_tail_copy->dst_phys_page   = dst_tail;
        out_tail_copy->n_toks          = tail_toks;
        *out_has_tail_copy             = 1u;
    }
    p->slot_num_pages[dst_sid] = need_src;
    p->slot_len[dst_sid]       = prefix_toks;
    return 1;
}

// 7. Release slot `sid`, decrementing refcounts and returning zero-ref pages to free pool.
static inline void malm_pkv_slot_release(MalmPagedKVPool *p, uint32_t sid) {
    if (!p || sid >= MALM_MS_MAX_SLOTS || !p->slot_active[sid]) return;

    uint32_t np = p->slot_num_pages[sid];
    if (np > MALM_MS_MAX_PAGES_SLOT) np = MALM_MS_MAX_PAGES_SLOT;
    for (uint32_t lp = 0u; lp < np; ++lp) {
        uint32_t pg = p->slot_pages[sid][lp];
        if (pg < p->total_pages && p->refcnt[pg] > 0u) {
            p->refcnt[pg]--;
            if (p->refcnt[pg] == 0u) {
                p->free_count++;
            }
        }
        p->slot_pages[sid][lp] = 0u;
    }
    p->slot_active[sid]    = 0u;
    p->slot_num_pages[sid] = 0u;
    p->slot_len[sid]       = 0u;
}

// 8. Copy full [MALM_MS_MAX_SLOTS][MALM_MS_MAX_PAGES_SLOT] page table (4 KiB) to shared Metal buffer.
static inline void malm_pkv_sync_table(const MalmPagedKVPool *p, uint32_t *gpu_page_table) {
    if (!p || !gpu_page_table) return;
    memcpy(gpu_page_table, p->slot_pages, sizeof(p->slot_pages));
}

// 9. Translate logical token / QSA indexer block index to physical index in unified pool.
static inline uint32_t malm_pkv_phys_tok(const MalmPagedKVPool *p, uint32_t sid, uint32_t logical_tok) {
    if (!p || sid >= MALM_MS_MAX_SLOTS || !p->slot_active[sid]) return 0u;
    uint32_t lp = logical_tok >> MALM_MS_PAGE_SHIFT;
    if (lp >= p->slot_num_pages[sid]) return 0u;
    uint32_t phys_page = p->slot_pages[sid][lp];
    return (phys_page << MALM_MS_PAGE_SHIFT) | (logical_tok & MALM_MS_PAGE_MASK);
}

static inline uint32_t malm_pkv_phys_blk(const MalmPagedKVPool *p, uint32_t sid, uint32_t logical_blk) {
    if (!p || sid >= MALM_MS_MAX_SLOTS || !p->slot_active[sid]) return 0u;
    uint32_t lp = logical_blk >> MALM_MS_PAGE_BLK_SHIFT;
    if (lp >= p->slot_num_pages[sid]) return 0u;
    uint32_t phys_page = p->slot_pages[sid][lp];
    return (phys_page << MALM_MS_PAGE_BLK_SHIFT) | (logical_blk & MALM_MS_PAGE_BLK_MASK);
}

// 10. Debug/test invariant verifier: checks free_count + used_pages == total_pages
//     and exact refcount match across all active slots' page tables.
static inline int malm_pkv_verify_invariants(const MalmPagedKVPool *p) {
    if (!p) return 0;
    if (p->total_pages > MALM_MS_MAX_PAGES_SLOT) return 0;
    if (p->free_count > p->total_pages) return 0;

    for (uint32_t pg = p->total_pages; pg < MALM_MS_MAX_PAGES_SLOT; ++pg) {
        if (p->refcnt[pg] != 0u) return 0;
    }

    uint16_t expected_ref[MALM_MS_MAX_PAGES_SLOT];
    memset(expected_ref, 0, sizeof(expected_ref));

    for (uint32_t sid = 0u; sid < MALM_MS_MAX_SLOTS; ++sid) {
        if (!p->slot_active[sid]) {
            if (p->slot_num_pages[sid] != 0u || p->slot_len[sid] != 0u) return 0;
            continue;
        }
        uint32_t np = p->slot_num_pages[sid];
        if (np > MALM_MS_MAX_PAGES_SLOT) return 0;
        if (p->slot_len[sid] > np * MALM_MS_PAGE_TOKENS) return 0;
        for (uint32_t lp = 0u; lp < np; ++lp) {
            uint32_t pg = p->slot_pages[sid][lp];
            if (pg >= p->total_pages) return 0;
            if (expected_ref[pg] == UINT16_MAX) return 0;
            expected_ref[pg]++;
        }
    }

    uint32_t used_pages = 0u;
    for (uint32_t pg = 0u; pg < p->total_pages; ++pg) {
        if (p->refcnt[pg] != expected_ref[pg]) return 0;
        if (p->refcnt[pg] > 0u) used_pages++;
    }
    if (p->free_count + used_pages != p->total_pages) return 0;
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif // MALM_PAGED_KV_H
