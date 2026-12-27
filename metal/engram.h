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

// Synchronous wait if caller isn't using a GPU event
void malm_engram_wait(MalmEngramPager *p);

void malm_engram_stats(MalmEngramPager *p, uint64_t *hits_out, uint64_t *misses_out);

#ifdef __cplusplus
}
#endif

#endif
