#ifndef MALM_ENGRAM_H
#define MALM_ENGRAM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MalmEngramPager MalmEngramPager;

MalmEngramPager *malm_engram_create(const char *shard2_path, uint64_t data_offset, uint64_t cache_bytes);
void             malm_engram_destroy(MalmEngramPager *p);
void             malm_engram_reset(MalmEngramPager *p);

// Start asynchronous lookup for `token_id` (updates internal 2-token history),
// writing 2048 F32 values (16 heads x 128) into `dst_f32`.
// Calls `on_done(on_done_ctx)` from the worker/caller when complete.
void malm_engram_fetch_async(
    MalmEngramPager *p,
    uint32_t token_id,
    float *dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
);

// Start asynchronous batch lookup for `count` consecutive tokens (up to 64),
// writing `count * 2048` F32 values into `dst_f32` and advancing history by `count`.
void malm_engram_fetch_batch_async(
    MalmEngramPager *p,
    const uint32_t *token_ids,
    uint32_t count,
    float *dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
);

// Start asynchronous tree lookup for `count` DFS-ordered tree tokens (`parent[0] = -1`, `parent[i] < i`),
// using each node's parent/grandparent for 2-gram and 3-gram hashes WITHOUT mutating internal history.
void malm_engram_fetch_tree_async(
    MalmEngramPager *p,
    const uint32_t *token_ids,
    const int32_t *parent,
    uint32_t count,
    float *dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
);

// Multi-slot coalesced async Engram fetch for S = 1..4 independent sequences packed into B = 1..8 rows!
// Each active slot s = 0..n_slots-1 owns rows [slot_row0[s] .. slot_row0[s] + slot_cnt[s] - 1]
// and maintains its own independent 2-token history `slot_prev[s][2]`.
// When update_prev != 0, updates slot_prev[s] in-place across that slot's rows;
// when update_prev == 0 (speculative verify), leaves slot_prev[s] untouched so caller advances
// only accepted tokens post-verify.
// Signals optional MTLSharedEvent once all B rows are written to out_ple_batch (before cache_insert!).
void malm_engram_fetch_multislot_async(
    MalmEngramPager *p,
    uint32_t n_slots,
    const uint32_t *slot_row0,
    const uint32_t *slot_cnt,
    int32_t (*slot_prev)[2],
    const uint32_t *tokens,
    uint32_t B,
    uint32_t update_prev,
    float *out_ple_batch,
    void *shared_event,
    uint64_t signal_value
);

// Snapshot / restore 2-token n-gram window (for speculative rollback!)
void malm_engram_save_state(MalmEngramPager *p, int32_t prev_out[2]);
void malm_engram_restore_state(MalmEngramPager *p, const int32_t prev_in[2]);

// Synchronous wait if caller isn't using a GPU event
void malm_engram_wait(MalmEngramPager *p);

void malm_engram_stats(MalmEngramPager *p, uint64_t *hits_out, uint64_t *misses_out);
uint64_t malm_engram_io_errors(MalmEngramPager *p);

#ifdef __cplusplus
}
#endif

#endif
