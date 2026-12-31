#ifndef MALM_PREFIX_DISK_CACHE_H
#define MALM_PREFIX_DISK_CACHE_H

// ============================================================================
// Sprint S: Crash-Safe, NVMe-Backed Persistent Prefix Cache (Header-Only)
//
// Self-contained C11/ObjC module ready to `#include "prefix_disk_cache.h"` in
// `metal/qwen4_engine.m` or compile standalone in pure C (-Wall -Wextra).
//
// Key properties:
//   - Default directory: ~/Library/Caches/malm/prefix_cache/
//     (override via opts->dir_path or MALM_DISK_CACHE_DIR)
//   - Disk budget: default 4096 MiB (override via opts->max_bytes or
//     MALM_DISK_CACHE_MB; 0 disables disk cache), LRU eviction by mtime/access
//     timestamp (protecting `is_sys_anchor` entries until non-anchors are gone).
//   - Strict compatibility fingerprint: model weight fingerprint + kv_q8 +
//     gdn_bf16 + has_indexer + has_mtp + ctx_cap + layer counts + n_tokens.
//   - Integrity: XXH64 checksum covering header + token array + EVERY byte of
//     every payload section (including 4 KiB alignment padding).
//   - Crash safety: atomic write (write temp -> fsync -> rename), orphan
//     `.tmp.*` cleanup on init for dead PIDs.
//   - Zero UBC pollution: large payload writes & reads use 4 KiB-aligned I/O
//     with F_NOCACHE (+ F_RDAHEAD=0 on reads) so mmap'd 20 GB model weights
//     are never evicted from macOS Unified Buffer Cache.
//   - Fast startup & restore: init scans ONLY small headers + token arrays
//     (never touching multi-hundred-MB KV blobs); load uses 4-thread parallel
//     aligned pread + parallel XXH64 verification straight into 16 KiB-aligned
//     snapshot buffers (~50-90 ms for 18K snapshots on M2 Max NVMe).
// ============================================================================

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif

// ============================================================================
// Constants & Error Codes
// ============================================================================

#define MALM_DISK_CACHE_MAGIC           0x5846504D4D4C414DULL /* "MALMMPFX" LE */
#define MALM_DISK_CACHE_VERSION         3u
#define MALM_DISK_CACHE_PAGE_SIZE       4096u
#define MALM_DISK_CACHE_ALLOC_ALIGN     16384u
#define MALM_DISK_CACHE_IO_CHUNK        (4ULL * 1024ULL * 1024ULL) /* 4 MiB */
#define MALM_DISK_CACHE_DEFAULT_MB      4096ULL
#define MALM_DISK_CACHE_MAX_SECTIONS    64u
#define MALM_DISK_CACHE_MAX_QSA_LAYERS  10u
#define MALM_DISK_CACHE_MAX_GDN_LAYERS  30u
#define MALM_DISK_CACHE_IDX_LAYERS      11u
#define MALM_DISK_CACHE_DEFAULT_THREADS 4u
#define MALM_DISK_CACHE_MAX_THREADS     8u
#define MALM_DISK_CACHE_ASYNC_QUEUE_MAX 2u

// Fixed Qwen4-35B-A3B tensor dimensions (matching metal/qwen4_engine.m)
#define MALM_DC_GDN_HEADS               32ULL
#define MALM_DC_GDN_DIM                 128ULL
#define MALM_DC_GDN_CSTATE_ELEMS        (3ULL * 8192ULL)
#define MALM_DC_PLE_HIST_BYTES          (9ULL * 8192ULL * sizeof(float))
#define MALM_DC_MTP_HPEND_BYTES         (8192ULL * sizeof(float))
#define MALM_DC_IDX_RAW_SLOT_BYTES      (3ULL * 128ULL * sizeof(float))
#define MALM_DC_IDX_RAW_TOTAL_BYTES     (11ULL * MALM_DC_IDX_RAW_SLOT_BYTES)

// DFlash2 sliding KV ring size (matching metal/dflash2_driver.h)
#define MALM_DC_DF_RING_BYTES           (5ULL * 2048ULL * 2ULL * 128ULL * sizeof(uint16_t))

// Return codes
#define MALM_DISK_CACHE_OK              0
#define MALM_DISK_CACHE_SKIPPED         1
#define MALM_DISK_CACHE_ERR_INVALID    -1
#define MALM_DISK_CACHE_ERR_OOM        -2
#define MALM_DISK_CACHE_ERR_IO         -3
#define MALM_DISK_CACHE_ERR_NOT_FOUND  -4
#define MALM_DISK_CACHE_ERR_CORRUPT    -5
#define MALM_DISK_CACHE_ERR_INCOMPAT   -6
#define MALM_DISK_CACHE_ERR_TOO_LARGE  -7

// ============================================================================
// Snapshot Struct (1:1 field layout match with MalmPrefixSlot in qwen4_engine.m)
// ============================================================================

typedef struct MalmPrefixSnapshot {
    uint32_t *tokens;
    uint32_t  len;
    uint32_t  cap;             // Allocated token capacity (rounded up to 256-token chunks)
    uint32_t  mtp_ready;
    uint32_t  is_sys_anchor;
    int32_t   rope_pos_delta;
    uint64_t  img_sig;
    uint64_t  last_used;
    size_t    bytes_used;
    int32_t   engram[2];
    void     *gdn_S;
    void     *gdn_cstate;
    void     *ple_hist;
    void     *mtp_h_pending;
    void     *K_cache[10];     // Q8_0: cap * 512 B
    void     *V_cache[10];     // Q8_0: cap * 512 B
    void     *K_scales[10];    // Q8_0: cap * 32 B
    void     *V_scales[10];    // Q8_0: cap * 32 B
    void     *mtp_K_cache;     // Q8_0: cap * 512 B
    void     *mtp_V_cache;     // Q8_0: cap * 512 B
    void     *mtp_K_scales;    // Q8_0: cap * 32 B
    void     *mtp_V_scales;    // Q8_0: cap * 32 B
    void     *idx_k_raw;       // 11 * 3 * 512 B fixed (trailing unpooled block, max 3 tokens/layer)
    void     *idx_k_pool[11];  // each (cap >> 2) * 256 B (FP16)
    // DFlash2 sliding KV ring snapshot (10 MiB when active, NULL otherwise)
    uint32_t  df_valid;
    uint32_t  df_ring_len;
    void     *df_K_ring;
    void     *df_V_ring;
} MalmPrefixSnapshot;

// ============================================================================
// Configuration, Compatibility & Query Types
// ============================================================================

typedef struct MalmDiskCacheCompat {
    uint64_t model_fingerprint; // Hash of weight shard sizes, tensor refs, shard2 offset/size
    uint32_t kv_q8;             // Always 1 (Q8_0_v2 KV); non-1 rejected as incompatible
    uint32_t gdn_bf16;          // Always 1 (BF16 GDN S); non-1 rejected as incompatible
    uint32_t has_indexer;       // 1 if QSA indexer active (has_indexer && ctx_cap > 2051)
    uint32_t has_mtp;           // 1 if blk.40 MTP layer present
    uint32_t ctx_cap;           // Engine max_ctx (e.g. 4096, 24576, 65536)
    uint32_t n_qsa_layers;      // 0 -> defaults to 10
    uint32_t n_gdn_layers;      // 0 -> defaults to 30
    uint32_t compat_flags;      // Optional extra compatibility flags (default 0)
} MalmDiskCacheCompat;

typedef struct MalmDiskCacheInitOpts {
    const char *dir_path;       // NULL/empty -> MALM_DISK_CACHE_DIR -> ~/Library/Caches/malm/prefix_cache
    uint64_t    max_bytes;      // Used when has_max_bytes != 0 (0 disables cache)
    uint32_t    has_max_bytes;  // 0 -> MALM_DISK_CACHE_MB -> default 4096 MiB
    uint32_t    read_threads;   // 0 -> default 4 (clamped to 1..8)
} MalmDiskCacheInitOpts;

typedef struct MalmDiskCacheMatch {
    uint32_t n_tokens;          // Matched prefix length
    uint32_t is_sys_anchor;
    uint32_t mtp_ready;
    uint32_t df_valid;
    int32_t  rope_pos_delta;
    uint64_t img_sig;
    uint64_t df_fingerprint;
    uint64_t token_hash;
    uint64_t file_size;
    char     filename[256];
} MalmDiskCacheMatch;

// ============================================================================
// Binary On-Disk Format Definitions
// ============================================================================

typedef enum {
    MALM_DC_SEC_GDN_S         = 0u,
    MALM_DC_SEC_GDN_CSTATE    = 1u,
    MALM_DC_SEC_PLE_HIST      = 2u,
    MALM_DC_SEC_MTP_H_PENDING = 3u,
    MALM_DC_SEC_K_CACHE_0     = 4u,   // 4..13  (10 QSA layers)
    MALM_DC_SEC_V_CACHE_0     = 14u,  // 14..23 (10 QSA layers)
    MALM_DC_SEC_K_SCALES_0    = 24u,  // 24..33 (10 QSA layers, Q8_0_v2)
    MALM_DC_SEC_V_SCALES_0    = 34u,  // 34..43 (10 QSA layers, Q8_0_v2)
    MALM_DC_SEC_MTP_K_CACHE   = 44u,
    MALM_DC_SEC_MTP_V_CACHE   = 45u,
    MALM_DC_SEC_MTP_K_SCALES  = 46u,
    MALM_DC_SEC_MTP_V_SCALES  = 47u,
    MALM_DC_SEC_IDX_K_RAW     = 48u,
    MALM_DC_SEC_IDX_K_POOL_0  = 49u,  // 49..59 (11 layers)
    MALM_DC_SEC_DF_K_RING     = 61u,
    MALM_DC_SEC_DF_V_RING     = 62u
} MalmDiskSectionId;

typedef struct MalmDiskSectionDesc {
    uint32_t section_id;
    uint32_t reserved;
    uint64_t file_offset;       // 4096-byte aligned
    uint64_t raw_size;          // Exact logical byte length
    uint64_t disk_size;         // align_up(raw_size, 4096), zero-padded tail
    uint64_t xxh64;             // XXH64 over all disk_size bytes
} MalmDiskSectionDesc;

typedef struct MalmDiskCacheHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t header_size;
    // Strict compatibility fingerprint
    uint64_t model_fingerprint;
    uint64_t compat_hash;
    uint32_t kv_q8;
    uint32_t gdn_bf16;
    uint32_t has_indexer;
    uint32_t has_mtp;
    uint32_t ctx_cap;
    uint32_t n_qsa_layers;
    uint32_t n_gdn_layers;
    uint32_t compat_flags;
    // Snapshot metadata
    uint32_t n_tokens;
    uint32_t cap;
    uint32_t mtp_ready;
    uint32_t is_sys_anchor;
    int32_t  rope_pos_delta;
    int32_t  engram[2];
    uint32_t df_valid;
    uint32_t df_ring_len;
    uint32_t n_sections;
    uint32_t reserved0;
    uint64_t img_sig;
    uint64_t df_fingerprint;
    uint64_t token_hash;
    uint64_t created_ns;
    // Geometry & integrity
    uint64_t tokens_offset;
    uint64_t payload_offset;
    uint64_t total_file_size;
    uint64_t payload_checksum;  // XXH64 of sections[0..n_sections-1].xxh64 array
    uint64_t header_checksum;   // XXH64 of [0..payload_offset) with header_checksum=0
    MalmDiskSectionDesc sections[MALM_DISK_CACHE_MAX_SECTIONS];
} MalmDiskCacheHeader;

// ============================================================================
// Standard XXH64 Implementation (Zero Dependencies, >12 GB/s per core on M2)
// ============================================================================

#define MALM_XXH64_PRIME1 0x9E3779B185EBCA87ULL
#define MALM_XXH64_PRIME2 0xC2B2AE3D27D4EB4FULL
#define MALM_XXH64_PRIME3 0x165667B19E3779F9ULL
#define MALM_XXH64_PRIME4 0x85EBCA77C2B2AE63ULL
#define MALM_XXH64_PRIME5 0x27D4EB2F165667C5ULL

static inline uint64_t malm_xxh64_rotl(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t malm_xxh64_read64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t malm_xxh64_read32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t malm_xxh64_round(uint64_t acc, uint64_t input) {
    acc += input * MALM_XXH64_PRIME2;
    acc = malm_xxh64_rotl(acc, 31);
    acc *= MALM_XXH64_PRIME1;
    return acc;
}

static inline uint64_t malm_xxh64_merge_round(uint64_t acc, uint64_t val) {
    val = malm_xxh64_round(0ULL, val);
    acc ^= val;
    acc = acc * MALM_XXH64_PRIME1 + MALM_XXH64_PRIME4;
    return acc;
}

static inline uint64_t malm_xxh64_avalanche(uint64_t h) {
    h ^= h >> 33;
    h *= MALM_XXH64_PRIME2;
    h ^= h >> 29;
    h *= MALM_XXH64_PRIME3;
    h ^= h >> 32;
    return h;
}

typedef struct MalmXXH64State {
    uint64_t total_len;
    uint64_t v1;
    uint64_t v2;
    uint64_t v3;
    uint64_t v4;
    uint8_t  mem[32];
    uint32_t memsize;
} MalmXXH64State;

static inline void malm_xxh64_init(MalmXXH64State *st, uint64_t seed) {
    st->total_len = 0ULL;
    st->v1 = seed + MALM_XXH64_PRIME1 + MALM_XXH64_PRIME2;
    st->v2 = seed + MALM_XXH64_PRIME2;
    st->v3 = seed;
    st->v4 = seed - MALM_XXH64_PRIME1;
    st->memsize = 0u;
}

static inline void malm_xxh64_update(MalmXXH64State *st, const void *data, size_t len) {
    if (!data || len == 0) return;
    const uint8_t *p = (const uint8_t *)data;
    const uint8_t *const b_end = p + len;
    st->total_len += (uint64_t)len;

    if (st->memsize + len < 32u) {
        memcpy(st->mem + st->memsize, p, len);
        st->memsize += (uint32_t)len;
        return;
    }

    if (st->memsize > 0u) {
        size_t fill = 32u - st->memsize;
        memcpy(st->mem + st->memsize, p, fill);
        st->v1 = malm_xxh64_round(st->v1, malm_xxh64_read64(st->mem + 0));
        st->v2 = malm_xxh64_round(st->v2, malm_xxh64_read64(st->mem + 8));
        st->v3 = malm_xxh64_round(st->v3, malm_xxh64_read64(st->mem + 16));
        st->v4 = malm_xxh64_round(st->v4, malm_xxh64_read64(st->mem + 24));
        p += fill;
        st->memsize = 0u;
    }

    if (p + 32 <= b_end) {
        const uint8_t *const limit = b_end - 32;
        uint64_t v1 = st->v1;
        uint64_t v2 = st->v2;
        uint64_t v3 = st->v3;
        uint64_t v4 = st->v4;
        do {
            v1 = malm_xxh64_round(v1, malm_xxh64_read64(p + 0));
            v2 = malm_xxh64_round(v2, malm_xxh64_read64(p + 8));
            v3 = malm_xxh64_round(v3, malm_xxh64_read64(p + 16));
            v4 = malm_xxh64_round(v4, malm_xxh64_read64(p + 24));
            p += 32;
        } while (p <= limit);
        st->v1 = v1;
        st->v2 = v2;
        st->v3 = v3;
        st->v4 = v4;
    }

    if (p < b_end) {
        size_t rem = (size_t)(b_end - p);
        memcpy(st->mem, p, rem);
        st->memsize = (uint32_t)rem;
    }
}

static inline uint64_t malm_xxh64_digest(const MalmXXH64State *st) {
    uint64_t h;
    if (st->total_len >= 32ULL) {
        h = malm_xxh64_rotl(st->v1, 1) +
            malm_xxh64_rotl(st->v2, 7) +
            malm_xxh64_rotl(st->v3, 12) +
            malm_xxh64_rotl(st->v4, 18);
        h = malm_xxh64_merge_round(h, st->v1);
        h = malm_xxh64_merge_round(h, st->v2);
        h = malm_xxh64_merge_round(h, st->v3);
        h = malm_xxh64_merge_round(h, st->v4);
    } else {
        h = st->v3 + MALM_XXH64_PRIME5;
    }
    h += st->total_len;

    const uint8_t *p = st->mem;
    const uint8_t *const b_end = st->mem + st->memsize;
    while (p + 8 <= b_end) {
        uint64_t k1 = malm_xxh64_round(0ULL, malm_xxh64_read64(p));
        h ^= k1;
        h = malm_xxh64_rotl(h, 27) * MALM_XXH64_PRIME1 + MALM_XXH64_PRIME4;
        p += 8;
    }
    if (p + 4 <= b_end) {
        h ^= (uint64_t)malm_xxh64_read32(p) * MALM_XXH64_PRIME1;
        h = malm_xxh64_rotl(h, 23) * MALM_XXH64_PRIME2 + MALM_XXH64_PRIME3;
        p += 4;
    }
    while (p < b_end) {
        h ^= (uint64_t)(*p) * MALM_XXH64_PRIME5;
        h = malm_xxh64_rotl(h, 11) * MALM_XXH64_PRIME1;
        p++;
    }
    return malm_xxh64_avalanche(h);
}

static inline uint64_t malm_xxh64(const void *data, size_t len, uint64_t seed) {
    MalmXXH64State st;
    malm_xxh64_init(&st, seed);
    malm_xxh64_update(&st, data, len);
    return malm_xxh64_digest(&st);
}

// ============================================================================
// Internal Helpers: Alignment, Time, Paths, Compatibility Hash, Snapshot Alloc
// ============================================================================

static inline uint64_t malm_dc_align_up(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

static inline uint32_t malm_dc_round_cap(uint32_t len) {
    return (len + 255u) & ~255u;
}

static inline uint64_t malm_dc_now_realtime_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }
    return 0ULL;
}

static inline uint64_t malm_dc_stat_mtime_ns(const struct stat *st) {
#if defined(__APPLE__)
    return (uint64_t)st->st_mtimespec.tv_sec * 1000000000ULL +
           (uint64_t)st->st_mtimespec.tv_nsec;
#else
    return (uint64_t)st->st_mtim.tv_sec * 1000000000ULL +
           (uint64_t)st->st_mtim.tv_nsec;
#endif
}

static inline void *malm_dc_alloc_aligned(size_t bytes) {
    if (bytes == 0) return NULL;
    void *ptr = NULL;
    size_t sz = (size_t)malm_dc_align_up((uint64_t)bytes, MALM_DISK_CACHE_PAGE_SIZE);
    if (posix_memalign(&ptr, MALM_DISK_CACHE_ALLOC_ALIGN, sz) != 0) {
        return NULL;
    }
    return ptr;
}

static inline void malm_prefix_snapshot_free(MalmPrefixSnapshot *s) {
    if (!s) return;
    free(s->tokens);
    free(s->gdn_S);
    free(s->gdn_cstate);
    free(s->ple_hist);
    free(s->mtp_h_pending);
    for (uint32_t l = 0; l < 10u; ++l) {
        free(s->K_cache[l]);
        free(s->V_cache[l]);
        free(s->K_scales[l]);
        free(s->V_scales[l]);
    }
    free(s->mtp_K_cache);
    free(s->mtp_V_cache);
    free(s->mtp_K_scales);
    free(s->mtp_V_scales);
    free(s->idx_k_raw);
    for (uint32_t l = 0; l < 11u; ++l) {
        free(s->idx_k_pool[l]);
    }
    free(s->df_K_ring);
    free(s->df_V_ring);
    memset(s, 0, sizeof(*s));
}

static inline uint64_t malm_disk_cache_compute_model_fingerprint_ex(
    const uint64_t *slab_sizes,
    uint64_t n_slabs,
    const void *refs,
    size_t refs_bytes,
    uint64_t shard2_data_offset,
    uint64_t shard2_file_size,
    uint64_t content_digest
) {
    MalmXXH64State st;
    malm_xxh64_init(&st, 0x4D414C4D4D4F4446ULL);
    malm_xxh64_update(&st, &n_slabs, sizeof(n_slabs));
    if (slab_sizes && n_slabs > 0) {
        malm_xxh64_update(&st, slab_sizes, (size_t)n_slabs * sizeof(uint64_t));
    }
    if (refs && refs_bytes > 0) {
        malm_xxh64_update(&st, refs, refs_bytes);
    }
    malm_xxh64_update(&st, &shard2_data_offset, sizeof(shard2_data_offset));
    malm_xxh64_update(&st, &shard2_file_size, sizeof(shard2_file_size));
    malm_xxh64_update(&st, &content_digest, sizeof(content_digest));
    return malm_xxh64_digest(&st);
}

static inline uint64_t malm_disk_cache_compute_model_fingerprint(
    const uint64_t *slab_sizes,
    uint64_t n_slabs,
    const void *refs,
    size_t refs_bytes,
    uint64_t shard2_data_offset,
    uint64_t shard2_file_size
) {
    return malm_disk_cache_compute_model_fingerprint_ex(
        slab_sizes, n_slabs, refs, refs_bytes, shard2_data_offset, shard2_file_size, 0ULL
    );
}

static inline uint64_t malm_dc_compute_compat_hash(const MalmDiskCacheCompat *c) {
    uint64_t words[9];
    words[0] = c->model_fingerprint;
    words[1] = (uint64_t)c->kv_q8;
    words[2] = (uint64_t)c->gdn_bf16;
    words[3] = (uint64_t)c->has_indexer;
    words[4] = (uint64_t)c->has_mtp;
    words[5] = (uint64_t)c->ctx_cap;
    words[6] = (uint64_t)c->n_qsa_layers;
    words[7] = (uint64_t)c->n_gdn_layers;
    words[8] = (uint64_t)c->compat_flags;
    return malm_xxh64(words, sizeof(words), 0x4D414C4D434D5054ULL);
}

static inline uint64_t malm_dc_compute_entry_key(
    uint64_t compat_hash,
    uint64_t img_sig,
    int32_t rope_pos_delta,
    uint32_t n_tokens,
    uint64_t token_hash
) {
    uint64_t words[5];
    words[0] = compat_hash;
    words[1] = img_sig;
    words[2] = (uint64_t)(uint32_t)rope_pos_delta;
    words[3] = (uint64_t)n_tokens;
    words[4] = token_hash;
    return malm_xxh64(words, sizeof(words), 0x4D414C4D4B455931ULL);
}

static inline size_t malm_dc_gdn_s_bytes(const MalmDiskCacheCompat *c) {
    return (size_t)c->n_gdn_layers * MALM_DC_GDN_HEADS * MALM_DC_GDN_DIM * MALM_DC_GDN_DIM *
           sizeof(uint16_t);
}

static inline size_t malm_dc_gdn_cstate_bytes(const MalmDiskCacheCompat *c) {
    return (size_t)c->n_gdn_layers * MALM_DC_GDN_CSTATE_ELEMS * sizeof(float);
}

static inline size_t malm_dc_kv_tok_bytes(const MalmDiskCacheCompat *c) {
    (void)c;
    return 2ULL * 256ULL * sizeof(int8_t);
}

static inline size_t malm_dc_sc_tok_bytes(const MalmDiskCacheCompat *c) {
    (void)c;
    return 2ULL * 8ULL * sizeof(uint16_t);
}

static inline size_t malm_prefix_snapshot_bytes_for_cap(
    const MalmDiskCacheCompat *c,
    uint32_t cap,
    uint32_t has_mtp_kv,
    uint32_t has_df
) {
    size_t tok_bytes = (size_t)cap * sizeof(uint32_t);
    size_t S_bytes   = malm_dc_gdn_s_bytes(c);
    size_t cs_bytes  = malm_dc_gdn_cstate_bytes(c);
    size_t ple_bytes = MALM_DC_PLE_HIST_BYTES;
    size_t mtp_bytes = MALM_DC_MTP_HPEND_BYTES;
    size_t kv_1l     = (size_t)cap * malm_dc_kv_tok_bytes(c);
    size_t sc_1l     = (size_t)cap * malm_dc_sc_tok_bytes(c);
    size_t n_kv_l    = (size_t)c->n_qsa_layers + (has_mtp_kv ? 1ULL : 0ULL);
    size_t idx_raw   = c->has_indexer ? MALM_DC_IDX_RAW_TOTAL_BYTES : 0ULL;
    size_t idx_pl    = c->has_indexer ? (11ULL * (size_t)(cap >> 2) * 128ULL * sizeof(uint16_t)) : 0ULL;
    size_t df_bytes  = has_df ? (2ULL * MALM_DC_DF_RING_BYTES) : 0ULL;
    return tok_bytes + S_bytes + cs_bytes + ple_bytes + mtp_bytes +
           2ULL * n_kv_l * (kv_1l + sc_1l) + idx_raw + idx_pl + df_bytes;
}

static inline int malm_dc_mkdir_p(const char *path) {
    if (!path || !path[0]) return -1;
    char tmp[PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

static inline int malm_dc_pread_all(int fd, void *dst, size_t len, uint64_t offset) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -2; // unexpected EOF (truncated file -> treat as corrupt)
        done += (size_t)n;
    }
    return 0;
}

static inline int malm_dc_pwrite_all(int fd, const void *src, size_t len, uint64_t offset) {
    const uint8_t *p = (const uint8_t *)src;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, (off_t)(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static inline int malm_dc_has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t xl = strlen(suffix);
    return (sl >= xl && memcmp(s + sl - xl, suffix, xl) == 0) ? 1 : 0;
}

static inline void malm_dc_format_filename(char *out, size_t out_cap, uint32_t n_tokens, uint64_t key) {
    snprintf(out, out_cap, "pfx_%07u_%016llx.mpfx", n_tokens, (unsigned long long)key);
}

// ============================================================================
// Header & Section Validation Helpers
// ============================================================================

static inline int malm_dc_compat_matches_header(
    const MalmDiskCacheCompat *c,
    uint64_t compat_hash,
    const MalmDiskCacheHeader *h
) {
    if (h->magic != MALM_DISK_CACHE_MAGIC) return 0;
    if (h->version != MALM_DISK_CACHE_VERSION) return 0;
    if (h->header_size != (uint32_t)sizeof(MalmDiskCacheHeader)) return 0;
    if (h->model_fingerprint != c->model_fingerprint) return 0;
    if (h->compat_hash != compat_hash) return 0;
    if (h->kv_q8 != 1u || h->kv_q8 != c->kv_q8) return 0;
    if (h->gdn_bf16 != 1u || h->gdn_bf16 != c->gdn_bf16) return 0;
    if (h->has_indexer != c->has_indexer) return 0;
    if (h->has_mtp != c->has_mtp) return 0;
    if (h->ctx_cap != c->ctx_cap) return 0;
    if (h->n_qsa_layers != c->n_qsa_layers) return 0;
    if (h->n_gdn_layers != c->n_gdn_layers) return 0;
    if (h->compat_flags != c->compat_flags) return 0;
    return 1;
}

static inline int malm_dc_validate_header_block(
    const uint8_t *hdr_block,
    size_t hdr_block_size,
    uint64_t actual_file_size,
    const MalmDiskCacheCompat *c,
    uint64_t compat_hash
) {
    if (!hdr_block || hdr_block_size < sizeof(MalmDiskCacheHeader)) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    MalmDiskCacheHeader h;
    memcpy(&h, hdr_block, sizeof(h));

    if (h.magic != MALM_DISK_CACHE_MAGIC ||
        h.version != MALM_DISK_CACHE_VERSION ||
        h.header_size != (uint32_t)sizeof(MalmDiskCacheHeader)) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    if (!malm_dc_compat_matches_header(c, compat_hash, &h)) {
        return MALM_DISK_CACHE_ERR_INCOMPAT;
    }
    if (h.n_tokens == 0u || h.n_tokens > c->ctx_cap) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    if (h.n_sections == 0u || h.n_sections > MALM_DISK_CACHE_MAX_SECTIONS) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    if (h.tokens_offset != (uint64_t)sizeof(MalmDiskCacheHeader)) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    uint64_t tok_bytes = (uint64_t)h.n_tokens * sizeof(uint32_t);
    uint64_t expect_payload_off = malm_dc_align_up(h.tokens_offset + tok_bytes, MALM_DISK_CACHE_PAGE_SIZE);
    if (h.payload_offset != expect_payload_off || hdr_block_size < (size_t)expect_payload_off) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    if (h.total_file_size != actual_file_size || h.payload_offset > h.total_file_size) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }

    // Verify header_checksum over [0 .. payload_offset) with header_checksum field zeroed
    uint64_t saved_hdr_cksum = h.header_checksum;
    size_t cksum_off = offsetof(MalmDiskCacheHeader, header_checksum);
    uint64_t zero_u64 = 0ULL;
    MalmXXH64State st;
    malm_xxh64_init(&st, 0x4D414C4D48445231ULL);
    malm_xxh64_update(&st, hdr_block, cksum_off);
    malm_xxh64_update(&st, &zero_u64, sizeof(zero_u64));
    malm_xxh64_update(&st, hdr_block + cksum_off + sizeof(zero_u64),
                      (size_t)h.payload_offset - (cksum_off + sizeof(zero_u64)));
    if (malm_xxh64_digest(&st) != saved_hdr_cksum) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }

    // Verify token_hash
    uint64_t tok_h = malm_xxh64(hdr_block + h.tokens_offset, (size_t)tok_bytes, 0x4D414C4D544F4B31ULL);
    if (tok_h != h.token_hash) {
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }

    // Verify section table geometry & payload_checksum (hash of section hashes)
    uint64_t cur_off = h.payload_offset;
    uint64_t sec_hashes[MALM_DISK_CACHE_MAX_SECTIONS];
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        const MalmDiskSectionDesc *sd = &h.sections[i];
        if (sd->file_offset != cur_off) return MALM_DISK_CACHE_ERR_CORRUPT;
        if ((sd->file_offset & (MALM_DISK_CACHE_PAGE_SIZE - 1ULL)) != 0ULL) return MALM_DISK_CACHE_ERR_CORRUPT;
        if (sd->disk_size == 0ULL || (sd->disk_size & (MALM_DISK_CACHE_PAGE_SIZE - 1ULL)) != 0ULL) {
            return MALM_DISK_CACHE_ERR_CORRUPT;
        }
        if (sd->raw_size == 0ULL || sd->disk_size != malm_dc_align_up(sd->raw_size, MALM_DISK_CACHE_PAGE_SIZE)) {
            return MALM_DISK_CACHE_ERR_CORRUPT;
        }
        if (sd->disk_size > h.total_file_size - cur_off) return MALM_DISK_CACHE_ERR_CORRUPT;
        cur_off += sd->disk_size;
        sec_hashes[i] = sd->xxh64;
    }
    if (cur_off != h.total_file_size) return MALM_DISK_CACHE_ERR_CORRUPT;
    uint64_t expect_pck = malm_xxh64(sec_hashes, (size_t)h.n_sections * sizeof(uint64_t), 0x4D414C4D50415931ULL);
    if (expect_pck != h.payload_checksum) return MALM_DISK_CACHE_ERR_CORRUPT;

    return MALM_DISK_CACHE_OK;
}

// ============================================================================
// Index & Cache Handle Structures
// ============================================================================

typedef struct MalmDiskIndexEntry {
    char      filename[256];
    uint32_t *tokens;
    uint32_t  n_tokens;
    uint32_t  is_sys_anchor;
    uint32_t  mtp_ready;
    uint32_t  df_valid;
    uint64_t  df_fingerprint;
    int32_t   rope_pos_delta;
    uint64_t  img_sig;
    uint64_t  token_hash;
    uint64_t  entry_key;
    uint64_t  file_size;
    uint64_t  created_ns;
    uint64_t  last_access_ns;
    uint64_t  lru_tick;
} MalmDiskIndexEntry;

typedef struct MalmDiskAsyncJob {
    MalmPrefixSnapshot snap;
    uint64_t           entry_key;
} MalmDiskAsyncJob;

typedef struct MalmDiskCache {
    char                dir_path[PATH_MAX];
    MalmDiskCacheCompat compat;
    uint64_t            compat_hash;
    uint64_t            df_fingerprint;
    uint64_t            max_bytes;
    uint32_t            enabled;
    uint32_t            read_threads;

    pthread_mutex_t     mu;
    MalmDiskIndexEntry *entries;
    size_t              n_entries;
    size_t              cap_entries;
    uint64_t            lru_tick;
    uint64_t            tmp_seq;
    uint64_t            clear_gen;
    uint32_t            sync_saves_active;

    // Telemetry / diagnostics
    uint64_t            stats_scan_files;
    uint64_t            stats_scan_valid;
    uint64_t            stats_scan_bytes_read;
    uint64_t            stats_saves;
    uint64_t            stats_loads;
    uint64_t            stats_evictions;
    uint64_t            stats_corrupt_rejects;

    // Async background save worker
    pthread_t           async_thread;
    pthread_cond_t      async_cv;
    pthread_cond_t      async_idle_cv;
    MalmDiskAsyncJob    async_queue[MALM_DISK_CACHE_ASYNC_QUEUE_MAX];
    uint32_t            async_head;
    uint32_t            async_count;
    uint32_t            async_active;
    uint64_t            async_active_key;
    uint32_t            async_stop;
    uint32_t            async_started;
} MalmDiskCache;

// ============================================================================
// Index Management Helpers (caller holds cache->mu)
// ============================================================================

static inline void malm_dc_entry_free(MalmDiskIndexEntry *e) {
    if (!e) return;
    free(e->tokens);
    e->tokens = NULL;
}

static inline int malm_dc_index_upsert_locked(
    MalmDiskCache *cache,
    const char *filename,
    const MalmDiskCacheHeader *h,
    const uint32_t *tokens,
    uint64_t last_access_ns
) {
    uint64_t key = malm_dc_compute_entry_key(
        cache->compat_hash, h->img_sig, h->rope_pos_delta, h->n_tokens, h->token_hash
    );
    for (size_t i = 0; i < cache->n_entries; ++i) {
        if (strcmp(cache->entries[i].filename, filename) == 0) {
            MalmDiskIndexEntry *e = &cache->entries[i];
            if (e->n_tokens != h->n_tokens || !e->tokens) {
                uint32_t *nt = (uint32_t *)malloc((size_t)h->n_tokens * sizeof(uint32_t));
                if (!nt) return MALM_DISK_CACHE_ERR_OOM;
                free(e->tokens);
                e->tokens = nt;
            }
            memcpy(e->tokens, tokens, (size_t)h->n_tokens * sizeof(uint32_t));
            e->n_tokens       = h->n_tokens;
            e->is_sys_anchor  = h->is_sys_anchor;
            e->mtp_ready      = h->mtp_ready;
            e->df_valid       = h->df_valid;
            e->df_fingerprint = h->df_fingerprint;
            e->rope_pos_delta = h->rope_pos_delta;
            e->img_sig        = h->img_sig;
            e->token_hash     = h->token_hash;
            e->entry_key      = key;
            e->file_size      = h->total_file_size;
            e->created_ns     = h->created_ns;
            e->last_access_ns = last_access_ns;
            e->lru_tick       = ++cache->lru_tick;
            return MALM_DISK_CACHE_OK;
        }
    }

    if (cache->n_entries == cache->cap_entries) {
        size_t ncap = cache->cap_entries ? cache->cap_entries * 2u : 16u;
        MalmDiskIndexEntry *ne = (MalmDiskIndexEntry *)realloc(
            cache->entries, ncap * sizeof(MalmDiskIndexEntry)
        );
        if (!ne) return MALM_DISK_CACHE_ERR_OOM;
        cache->entries = ne;
        cache->cap_entries = ncap;
    }

    uint32_t *tok_copy = (uint32_t *)malloc((size_t)h->n_tokens * sizeof(uint32_t));
    if (!tok_copy) return MALM_DISK_CACHE_ERR_OOM;
    memcpy(tok_copy, tokens, (size_t)h->n_tokens * sizeof(uint32_t));

    MalmDiskIndexEntry *e = &cache->entries[cache->n_entries++];
    memset(e, 0, sizeof(*e));
    snprintf(e->filename, sizeof(e->filename), "%s", filename);
    e->tokens         = tok_copy;
    e->n_tokens       = h->n_tokens;
    e->is_sys_anchor  = h->is_sys_anchor;
    e->mtp_ready      = h->mtp_ready;
    e->df_valid       = h->df_valid;
    e->df_fingerprint = h->df_fingerprint;
    e->rope_pos_delta = h->rope_pos_delta;
    e->img_sig        = h->img_sig;
    e->token_hash     = h->token_hash;
    e->entry_key      = key;
    e->file_size      = h->total_file_size;
    e->created_ns     = h->created_ns;
    e->last_access_ns = last_access_ns;
    e->lru_tick       = ++cache->lru_tick;
    return MALM_DISK_CACHE_OK;
}

static inline void malm_dc_index_remove_by_name_locked(MalmDiskCache *cache, const char *filename) {
    for (size_t i = 0; i < cache->n_entries; ++i) {
        if (strcmp(cache->entries[i].filename, filename) == 0) {
            malm_dc_entry_free(&cache->entries[i]);
            if (i + 1 < cache->n_entries) {
                cache->entries[i] = cache->entries[cache->n_entries - 1];
            }
            cache->n_entries--;
            return;
        }
    }
}

// ============================================================================
// LRU Disk-Budget Eviction (tracks ALL .mpfx files in cache dir!)
// ============================================================================

typedef struct MalmDiskDirFile {
    char     filename[256];
    uint64_t size;
    uint64_t mtime_ns;
    uint64_t lru_tick;
    uint32_t is_sys_anchor;
    uint32_t in_index;
} MalmDiskDirFile;

static inline void malm_dc_enforce_budget_locked(MalmDiskCache *cache, const char *protect_filename) {
    if (!cache->enabled || cache->max_bytes == 0ULL) return;

    DIR *d = opendir(cache->dir_path);
    if (!d) return;

    MalmDiskDirFile *files = NULL;
    size_t n_files = 0, cap_files = 0;
    uint64_t total_bytes = 0ULL;

    struct dirent *de;
    uint32_t scanned = 0u;
    while ((de = readdir(d)) != NULL) {
        if (++scanned > 4096u) break;
        if (de->d_name[0] == '.') continue;
        if (!malm_dc_has_suffix(de->d_name, ".mpfx")) continue;
        if (strlen(de->d_name) >= sizeof(((MalmDiskDirFile *)0)->filename)) continue;
        char full[PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, de->d_name);
        if (n < 0 || (size_t)n >= sizeof(full)) continue;
        struct stat st;
        if (lstat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;

        if (n_files == cap_files) {
            size_t ncap = cap_files ? cap_files * 2u : 32u;
            MalmDiskDirFile *nf = (MalmDiskDirFile *)realloc(files, ncap * sizeof(MalmDiskDirFile));
            if (!nf) break;
            files = nf;
            cap_files = ncap;
        }
        MalmDiskDirFile *f = &files[n_files++];
        memset(f, 0, sizeof(*f));
        snprintf(f->filename, sizeof(f->filename), "%s", de->d_name);
        f->size = (uint64_t)st.st_size;
        f->mtime_ns = malm_dc_stat_mtime_ns(&st);
        total_bytes += f->size;

        for (size_t i = 0; i < cache->n_entries; ++i) {
            if (strcmp(cache->entries[i].filename, f->filename) == 0) {
                f->in_index = 1u;
                f->is_sys_anchor = cache->entries[i].is_sys_anchor;
                f->lru_tick = cache->entries[i].lru_tick;
                if (cache->entries[i].last_access_ns > f->mtime_ns) {
                    f->mtime_ns = cache->entries[i].last_access_ns;
                }
                break;
            }
        }
    }
    closedir(d);

    while (total_bytes > cache->max_bytes && n_files > 0) {
        // Pass 0: evict oldest non-anchor; Pass 1: evict oldest anchor if still over budget.
        ssize_t vic = -1;
        for (int pass = 0; pass < 2 && vic < 0; ++pass) {
            for (size_t i = 0; i < n_files; ++i) {
                if (protect_filename && strcmp(files[i].filename, protect_filename) == 0) continue;
                if (pass == 0 && files[i].is_sys_anchor) continue;
                if (vic < 0) {
                    vic = (ssize_t)i;
                } else {
                    const MalmDiskDirFile *a = &files[i];
                    const MalmDiskDirFile *b = &files[vic];
                    int a_older = 0;
                    if (a->in_index && b->in_index && a->lru_tick != b->lru_tick) {
                        a_older = (a->lru_tick < b->lru_tick);
                    } else if (a->mtime_ns != b->mtime_ns) {
                        a_older = (a->mtime_ns < b->mtime_ns);
                    } else {
                        a_older = (strcmp(a->filename, b->filename) < 0);
                    }
                    if (a_older) vic = (ssize_t)i;
                }
            }
        }
        if (vic < 0) break;

        char full[PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, files[vic].filename);
        if (n > 0 && (size_t)n < sizeof(full)) {
            if (unlink(full) == 0) {
                cache->stats_evictions++;
            }
        }
        malm_dc_index_remove_by_name_locked(cache, files[vic].filename);
        if (total_bytes >= files[vic].size) total_bytes -= files[vic].size;
        else total_bytes = 0ULL;
        if ((size_t)vic + 1 < n_files) {
            files[vic] = files[n_files - 1];
        }
        n_files--;
    }

    free(files);
}

// ============================================================================
// Startup Directory Scan (Headers + Token Arrays ONLY, never reads KV blobs!)
// ============================================================================

static inline void malm_dc_cleanup_stale_tmp(const char *dir_path, const char *name) {
    // Temp file pattern: ".tmp.<pid>.<seq>.mpfx"
    if (strncmp(name, ".tmp.", 5) != 0) return;
    char *endp = NULL;
    errno = 0;
    long pid_val = strtol(name + 5, &endp, 10);
    if (errno != 0 || !endp || *endp != '.' || pid_val <= 0 || pid_val > (long)INT32_MAX) return;
    pid_t pid = (pid_t)pid_val;
    int is_dead = (pid != getpid()) && (kill(pid, 0) != 0 && errno == ESRCH);
    if (!is_dead) return;

    char full[PATH_MAX];
    int n = snprintf(full, sizeof(full), "%s/%s", dir_path, name);
    if (n > 0 && (size_t)n < sizeof(full)) {
        (void)unlink(full);
    }
}

static inline void malm_dc_scan_directory_locked(MalmDiskCache *cache) {
    DIR *d = opendir(cache->dir_path);
    if (!d) return;

    struct dirent *de;
    uint32_t scanned = 0u;
    while ((de = readdir(d)) != NULL) {
        if (++scanned > 4096u) break;
        if (de->d_name[0] == '.') {
            malm_dc_cleanup_stale_tmp(cache->dir_path, de->d_name);
            continue;
        }
        if (!malm_dc_has_suffix(de->d_name, ".mpfx")) continue;
        if (strlen(de->d_name) >= sizeof(((MalmDiskIndexEntry *)0)->filename)) continue;

        char full[PATH_MAX];
        int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, de->d_name);
        if (n < 0 || (size_t)n >= sizeof(full)) continue;

        struct stat st;
        if (lstat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        cache->stats_scan_files++;

        if ((uint64_t)st.st_size < (uint64_t)sizeof(MalmDiskCacheHeader)) continue;

        int fd = open(full, O_RDONLY | O_NOFOLLOW);
        if (fd < 0) continue;

        MalmDiskCacheHeader hdr;
        if (malm_dc_pread_all(fd, &hdr, sizeof(hdr), 0ULL) != 0) {
            close(fd);
            continue;
        }
        cache->stats_scan_bytes_read += sizeof(hdr);

        // Quick reject before allocating/reading token array
        if (!malm_dc_compat_matches_header(&cache->compat, cache->compat_hash, &hdr)) {
            close(fd);
            continue;
        }
        if (hdr.n_tokens == 0u || hdr.n_tokens > cache->compat.ctx_cap ||
            hdr.tokens_offset != (uint64_t)sizeof(MalmDiskCacheHeader) ||
            hdr.total_file_size != (uint64_t)st.st_size) {
            close(fd);
            continue;
        }
        uint64_t expect_poff = malm_dc_align_up(
            hdr.tokens_offset + (uint64_t)hdr.n_tokens * sizeof(uint32_t),
            MALM_DISK_CACHE_PAGE_SIZE
        );
        if (hdr.payload_offset != expect_poff || hdr.payload_offset > hdr.total_file_size) {
            close(fd);
            continue;
        }

        // Read ONLY [0 .. payload_offset) (header + tokens + header pad), NEVER the KV payload!
        uint8_t *hdr_block = (uint8_t *)malloc((size_t)hdr.payload_offset);
        if (!hdr_block) {
            close(fd);
            continue;
        }
        memcpy(hdr_block, &hdr, sizeof(hdr));
        size_t tail_hdr = (size_t)hdr.payload_offset - sizeof(hdr);
        if (tail_hdr > 0) {
            if (malm_dc_pread_all(fd, hdr_block + sizeof(hdr), tail_hdr, sizeof(hdr)) != 0) {
                free(hdr_block);
                close(fd);
                continue;
            }
            cache->stats_scan_bytes_read += (uint64_t)tail_hdr;
        }
        close(fd);

        if (malm_dc_validate_header_block(hdr_block, (size_t)hdr.payload_offset,
                                          (uint64_t)st.st_size,
                                          &cache->compat, cache->compat_hash) == MALM_DISK_CACHE_OK) {
            const uint32_t *toks = (const uint32_t *)(hdr_block + hdr.tokens_offset);
            uint64_t mtime_ns = malm_dc_stat_mtime_ns(&st);
            if (malm_dc_index_upsert_locked(cache, de->d_name, &hdr, toks, mtime_ns) == MALM_DISK_CACHE_OK) {
                cache->stats_scan_valid++;
            }
        }
        free(hdr_block);
    }
    closedir(d);

    // Sort initial lru_tick order by on-disk mtime_ns (oldest -> lowest tick) so LRU survives restarts
    if (cache->n_entries > 1) {
        for (size_t i = 0; i < cache->n_entries; ++i) {
            for (size_t j = i + 1; j < cache->n_entries; ++j) {
                int swap = 0;
                if (cache->entries[j].last_access_ns < cache->entries[i].last_access_ns) swap = 1;
                else if (cache->entries[j].last_access_ns == cache->entries[i].last_access_ns &&
                         cache->entries[j].created_ns < cache->entries[i].created_ns) swap = 1;
                if (swap) {
                    MalmDiskIndexEntry tmp = cache->entries[i];
                    cache->entries[i] = cache->entries[j];
                    cache->entries[j] = tmp;
                }
            }
        }
        cache->lru_tick = 0ULL;
        for (size_t i = 0; i < cache->n_entries; ++i) {
            cache->entries[i].lru_tick = ++cache->lru_tick;
        }
    }
}

// ============================================================================
// Aligned F_NOCACHE Section Writer & Parallel Reader
// ============================================================================

typedef struct MalmDiskWriteSection {
    uint32_t    section_id;
    const void *src;
    uint64_t    raw_size;
    uint64_t    disk_size;
    uint64_t    file_offset;
    uint64_t    xxh64;
} MalmDiskWriteSection;

static inline int malm_dc_write_section_nocache(
    int fd,
    uint8_t *stage_buf,
    size_t stage_cap,
    const void *src,
    uint64_t raw_size,
    uint64_t disk_size,
    uint64_t file_offset,
    uint64_t *out_xxh64
) {
    MalmXXH64State hst;
    malm_xxh64_init(&hst, 0x4D414C4D53454331ULL);

    const uint8_t *sp = (const uint8_t *)src;
    uint64_t pos = 0ULL;
    const uint64_t pg = MALM_DISK_CACHE_PAGE_SIZE;

    // Fast path: if src is 4 KiB-aligned, write complete aligned blocks directly with zero memcpy
    if ((((uintptr_t)sp) & (pg - 1ULL)) == 0ULL) {
        uint64_t direct_len = raw_size & ~(pg - 1ULL);
        while (pos < direct_len) {
            uint64_t chunk = direct_len - pos;
            if (chunk > (uint64_t)stage_cap) chunk = (uint64_t)stage_cap;
            malm_xxh64_update(&hst, sp + pos, (size_t)chunk);
            if (malm_dc_pwrite_all(fd, sp + pos, (size_t)chunk, file_offset + pos) != 0) {
                return MALM_DISK_CACHE_ERR_IO;
            }
            pos += chunk;
        }
        if (pos < disk_size) {
            uint64_t tail_disk = disk_size - pos;
            uint64_t tail_raw = (raw_size > pos) ? (raw_size - pos) : 0ULL;
            if (tail_raw > 0ULL) memcpy(stage_buf, sp + pos, (size_t)tail_raw);
            if (tail_disk > tail_raw) memset(stage_buf + tail_raw, 0, (size_t)(tail_disk - tail_raw));
            malm_xxh64_update(&hst, stage_buf, (size_t)tail_disk);
            if (malm_dc_pwrite_all(fd, stage_buf, (size_t)tail_disk, file_offset + pos) != 0) {
                return MALM_DISK_CACHE_ERR_IO;
            }
        }
    } else {
        // Staged aligned path for non-page-aligned caller buffers
        while (pos < disk_size) {
            uint64_t chunk_disk = disk_size - pos;
            if (chunk_disk > (uint64_t)stage_cap) chunk_disk = (uint64_t)stage_cap;
            uint64_t chunk_raw = 0ULL;
            if (pos < raw_size) {
                chunk_raw = raw_size - pos;
                if (chunk_raw > chunk_disk) chunk_raw = chunk_disk;
                memcpy(stage_buf, sp + pos, (size_t)chunk_raw);
            }
            if (chunk_disk > chunk_raw) {
                memset(stage_buf + chunk_raw, 0, (size_t)(chunk_disk - chunk_raw));
            }
            malm_xxh64_update(&hst, stage_buf, (size_t)chunk_disk);
            if (malm_dc_pwrite_all(fd, stage_buf, (size_t)chunk_disk, file_offset + pos) != 0) {
                return MALM_DISK_CACHE_ERR_IO;
            }
            pos += chunk_disk;
        }
    }

    *out_xxh64 = malm_xxh64_digest(&hst);
    return MALM_DISK_CACHE_OK;
}

typedef struct MalmDiskWriteShared {
    int                        fd;
    const MalmPrefixSnapshot  *snap;
    MalmDiskWriteSection      *wsecs;
    uint32_t                   n_secs;
    uint32_t                   next_sec;
    int                        err;
} MalmDiskWriteShared;

static __attribute__((unused)) void *malm_dc_write_worker(void *arg) {
    MalmDiskWriteShared *sh = (MalmDiskWriteShared *)arg;
    uint8_t *stage = (uint8_t *)malm_dc_alloc_aligned(MALM_DISK_CACHE_IO_CHUNK);
    if (!stage) {
        __atomic_store_n(&sh->err, MALM_DISK_CACHE_ERR_OOM, __ATOMIC_RELEASE);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&sh->err, __ATOMIC_ACQUIRE) != MALM_DISK_CACHE_OK) break;
        uint32_t i = __atomic_fetch_add(&sh->next_sec, 1u, __ATOMIC_RELAXED);
        if (i >= sh->n_secs) break;

        MalmDiskWriteSection *ws = &sh->wsecs[i];
        int rc = malm_dc_write_section_nocache(
            sh->fd, stage, MALM_DISK_CACHE_IO_CHUNK,
            ws->src, ws->raw_size, ws->disk_size,
            ws->file_offset, &ws->xxh64
        );
        if (rc != MALM_DISK_CACHE_OK) {
            __atomic_store_n(&sh->err, rc, __ATOMIC_RELEASE);
            break;
        }
    }

    free(stage);
    return NULL;
}

typedef struct MalmDiskReadTask {
    const MalmDiskSectionDesc *desc;
    void                      *dst;
    uint64_t                   dst_cap;
} MalmDiskReadTask;

typedef struct MalmDiskReadShared {
    int                    fd;
    const MalmDiskReadTask *tasks;
    uint32_t               n_tasks;
    uint32_t               next_task;
    int                    err;
    MalmPrefixSnapshot    *snap;
} MalmDiskReadShared;

static __attribute__((unused)) void *malm_dc_read_worker(void *arg) {
    MalmDiskReadShared *sh = (MalmDiskReadShared *)arg;
    uint8_t *stage = (uint8_t *)malm_dc_alloc_aligned(MALM_DISK_CACHE_IO_CHUNK);
    if (!stage) {
        __atomic_store_n(&sh->err, MALM_DISK_CACHE_ERR_OOM, __ATOMIC_RELEASE);
        return NULL;
    }

    for (;;) {
        if (__atomic_load_n(&sh->err, __ATOMIC_ACQUIRE) != MALM_DISK_CACHE_OK) break;
        uint32_t idx = __atomic_fetch_add(&sh->next_task, 1u, __ATOMIC_RELAXED);
        if (idx >= sh->n_tasks) break;

        const MalmDiskReadTask *t = &sh->tasks[idx];
        const MalmDiskSectionDesc *sd = t->desc;
        MalmXXH64State hst;
        malm_xxh64_init(&hst, 0x4D414C4D53454331ULL);

        uint8_t *dp = (uint8_t *)t->dst;
        uint64_t pos = 0ULL;
        const uint64_t pg = MALM_DISK_CACHE_PAGE_SIZE;
        int can_direct = ((((uintptr_t)dp) & (pg - 1ULL)) == 0ULL) && (t->dst_cap >= sd->disk_size);

        if (can_direct) {
            // Zero-copy aligned F_NOCACHE pread directly into snapshot buffer, hash while hot in cache
            while (pos < sd->disk_size) {
                if (__atomic_load_n(&sh->err, __ATOMIC_ACQUIRE) != MALM_DISK_CACHE_OK) break;
                uint64_t chunk = sd->disk_size - pos;
                if (chunk > MALM_DISK_CACHE_IO_CHUNK) chunk = MALM_DISK_CACHE_IO_CHUNK;
                int prc = malm_dc_pread_all(sh->fd, dp + pos, (size_t)chunk, sd->file_offset + pos);
                if (prc != 0) {
                    __atomic_store_n(&sh->err, (prc == -2) ? MALM_DISK_CACHE_ERR_CORRUPT : MALM_DISK_CACHE_ERR_IO, __ATOMIC_RELEASE);
                    break;
                }
                malm_xxh64_update(&hst, dp + pos, (size_t)chunk);
                pos += chunk;
            }
        } else {
            // Aligned staging buffer path (e.g. idx_k_raw where raw_size=16896 < disk_size=20480)
            while (pos < sd->disk_size) {
                if (__atomic_load_n(&sh->err, __ATOMIC_ACQUIRE) != MALM_DISK_CACHE_OK) break;
                uint64_t chunk = sd->disk_size - pos;
                if (chunk > MALM_DISK_CACHE_IO_CHUNK) chunk = MALM_DISK_CACHE_IO_CHUNK;
                int prc = malm_dc_pread_all(sh->fd, stage, (size_t)chunk, sd->file_offset + pos);
                if (prc != 0) {
                    __atomic_store_n(&sh->err, (prc == -2) ? MALM_DISK_CACHE_ERR_CORRUPT : MALM_DISK_CACHE_ERR_IO, __ATOMIC_RELEASE);
                    break;
                }
                malm_xxh64_update(&hst, stage, (size_t)chunk);
                if (pos < sd->raw_size) {
                    uint64_t copy_n = sd->raw_size - pos;
                    if (copy_n > chunk) copy_n = chunk;
                    memcpy(dp + pos, stage, (size_t)copy_n);
                }
                pos += chunk;
            }
        }

        if (__atomic_load_n(&sh->err, __ATOMIC_ACQUIRE) == MALM_DISK_CACHE_OK) {
            if (malm_xxh64_digest(&hst) != sd->xxh64) {
                __atomic_store_n(&sh->err, MALM_DISK_CACHE_ERR_CORRUPT, __ATOMIC_RELEASE);
                break;
            }
        }
    }

    free(stage);
    return NULL;
}

// ============================================================================
// Core Synchronous Save Implementation
// ============================================================================

static inline int malm_dc_save_impl(MalmDiskCache *cache, const MalmPrefixSnapshot *snap) {
    if (!cache || !snap) return MALM_DISK_CACHE_ERR_INVALID;
    if (!cache->enabled) return MALM_DISK_CACHE_SKIPPED;

    const MalmDiskCacheCompat *c = &cache->compat;
    uint32_t len = snap->len;
    if (len == 0u || len > c->ctx_cap || !snap->tokens) return MALM_DISK_CACHE_ERR_INVALID;
    if (!snap->gdn_S || !snap->gdn_cstate || !snap->ple_hist) return MALM_DISK_CACHE_ERR_INVALID;

    size_t kv_1l = (size_t)len * malm_dc_kv_tok_bytes(c);
    size_t sc_1l = (size_t)len * malm_dc_sc_tok_bytes(c);
    for (uint32_t l = 0; l < c->n_qsa_layers; ++l) {
        if (!snap->K_cache[l] || !snap->V_cache[l]) return MALM_DISK_CACHE_ERR_INVALID;
        if (sc_1l && (!snap->K_scales[l] || !snap->V_scales[l])) return MALM_DISK_CACHE_ERR_INVALID;
    }

    // Build section list
    MalmDiskWriteSection wsecs[MALM_DISK_CACHE_MAX_SECTIONS];
    uint32_t n_secs = 0u;
    #define ADD_WSEC(id_, ptr_, sz_) do { \
        if (n_secs >= MALM_DISK_CACHE_MAX_SECTIONS) return MALM_DISK_CACHE_ERR_INVALID; \
        wsecs[n_secs].section_id    = (uint32_t)(id_); \
        wsecs[n_secs].src           = (ptr_); \
        wsecs[n_secs].raw_size      = (uint64_t)(sz_); \
        wsecs[n_secs].disk_size     = malm_dc_align_up((uint64_t)(sz_), MALM_DISK_CACHE_PAGE_SIZE); \
        wsecs[n_secs].file_offset   = 0ULL; \
        wsecs[n_secs].xxh64         = 0ULL; \
        n_secs++; \
    } while (0)

    ADD_WSEC(MALM_DC_SEC_GDN_S,      snap->gdn_S,      malm_dc_gdn_s_bytes(c));
    ADD_WSEC(MALM_DC_SEC_GDN_CSTATE, snap->gdn_cstate, malm_dc_gdn_cstate_bytes(c));
    ADD_WSEC(MALM_DC_SEC_PLE_HIST,   snap->ple_hist,   MALM_DC_PLE_HIST_BYTES);
    if (snap->mtp_h_pending) {
        ADD_WSEC(MALM_DC_SEC_MTP_H_PENDING, snap->mtp_h_pending, MALM_DC_MTP_HPEND_BYTES);
    }
    for (uint32_t l = 0; l < c->n_qsa_layers; ++l) {
        ADD_WSEC(MALM_DC_SEC_K_CACHE_0 + l, snap->K_cache[l], kv_1l);
        ADD_WSEC(MALM_DC_SEC_V_CACHE_0 + l, snap->V_cache[l], kv_1l);
        ADD_WSEC(MALM_DC_SEC_K_SCALES_0 + l, snap->K_scales[l], sc_1l);
        ADD_WSEC(MALM_DC_SEC_V_SCALES_0 + l, snap->V_scales[l], sc_1l);
    }
    if (snap->mtp_K_cache && snap->mtp_V_cache) {
        ADD_WSEC(MALM_DC_SEC_MTP_K_CACHE, snap->mtp_K_cache, kv_1l);
        ADD_WSEC(MALM_DC_SEC_MTP_V_CACHE, snap->mtp_V_cache, kv_1l);
        if (snap->mtp_K_scales && snap->mtp_V_scales) {
            ADD_WSEC(MALM_DC_SEC_MTP_K_SCALES, snap->mtp_K_scales, sc_1l);
            ADD_WSEC(MALM_DC_SEC_MTP_V_SCALES, snap->mtp_V_scales, sc_1l);
        }
    }
    if (c->has_indexer) {
        if (!snap->idx_k_raw) return MALM_DISK_CACHE_ERR_INVALID;
        ADD_WSEC(MALM_DC_SEC_IDX_K_RAW, snap->idx_k_raw, MALM_DC_IDX_RAW_TOTAL_BYTES);
        uint32_t n_pool = len >> 2;
        if (n_pool > 0u) {
            size_t pl_1l = (size_t)n_pool * 128ULL * sizeof(uint16_t);
            for (uint32_t l = 0; l < MALM_DISK_CACHE_IDX_LAYERS; ++l) {
                if (!snap->idx_k_pool[l]) return MALM_DISK_CACHE_ERR_INVALID;
                ADD_WSEC(MALM_DC_SEC_IDX_K_POOL_0 + l, snap->idx_k_pool[l], pl_1l);
            }
        }
    }
    uint32_t save_df = (snap->df_valid && snap->df_K_ring && snap->df_V_ring) ? 1u : 0u;
    if (save_df) {
        ADD_WSEC(MALM_DC_SEC_DF_K_RING, snap->df_K_ring, MALM_DC_DF_RING_BYTES);
        ADD_WSEC(MALM_DC_SEC_DF_V_RING, snap->df_V_ring, MALM_DC_DF_RING_BYTES);
    }
    #undef ADD_WSEC

    // Compute file layout & check disk budget
    uint64_t tokens_offset  = (uint64_t)sizeof(MalmDiskCacheHeader);
    uint64_t tok_bytes      = (uint64_t)len * sizeof(uint32_t);
    uint64_t payload_offset = malm_dc_align_up(tokens_offset + tok_bytes, MALM_DISK_CACHE_PAGE_SIZE);
    uint64_t cur_off        = payload_offset;
    for (uint32_t i = 0; i < n_secs; ++i) {
        wsecs[i].file_offset = cur_off;
        cur_off += wsecs[i].disk_size;
    }
    uint64_t total_file_size = cur_off;
    if (cache->max_bytes > 0ULL && total_file_size > cache->max_bytes) {
        return MALM_DISK_CACHE_ERR_TOO_LARGE;
    }

    uint64_t token_hash = malm_xxh64(snap->tokens, (size_t)tok_bytes, 0x4D414C4D544F4B31ULL);
    uint64_t entry_key  = malm_dc_compute_entry_key(
        cache->compat_hash, snap->img_sig, snap->rope_pos_delta, len, token_hash
    );

    char final_name[96];
    malm_dc_format_filename(final_name, sizeof(final_name), len, entry_key);

    char final_path[PATH_MAX];
    int fn_n = snprintf(final_path, sizeof(final_path), "%s/%s", cache->dir_path, final_name);
    if (fn_n < 0 || (size_t)fn_n >= sizeof(final_path)) return MALM_DISK_CACHE_ERR_INVALID;

    uint64_t seq = 0ULL;
    uint64_t cur_df_fp = 0ULL;
    uint64_t my_clear_gen = 0ULL;
    pthread_mutex_lock(&cache->mu);
    if (!cache->enabled) {
        pthread_mutex_unlock(&cache->mu);
        return MALM_DISK_CACHE_OK;
    }
    seq = ++cache->tmp_seq;
    cur_df_fp = cache->df_fingerprint;
    my_clear_gen = cache->clear_gen;
    cache->sync_saves_active++;
    pthread_mutex_unlock(&cache->mu);

    int save_rc = MALM_DISK_CACHE_OK;
    int fd = -1;
    uint8_t *hdr_block = NULL;
    int tmp_created = 0;

    char tmp_path[PATH_MAX];
    int tn_n = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp.%ld.%llu.mpfx",
                        cache->dir_path, (long)getpid(), (unsigned long long)seq);
    if (tn_n < 0 || (size_t)tn_n >= sizeof(tmp_path)) {
        save_rc = MALM_DISK_CACHE_ERR_INVALID;
        goto save_abort;
    }

    fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) {
        save_rc = MALM_DISK_CACHE_ERR_IO;
        goto save_abort;
    }
    tmp_created = 1;
#if defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
#if defined(F_PREALLOCATE)
    {
        fstore_t fst;
        fst.fst_flags      = F_ALLOCATECONTIG;
        fst.fst_posmode    = F_PEOFPOSMODE;
        fst.fst_offset     = 0;
        fst.fst_length     = (off_t)total_file_size;
        fst.fst_bytesalloc = 0;
        if (fcntl(fd, F_PREALLOCATE, &fst) != 0) {
            fst.fst_flags = F_ALLOCATEALL;
            (void)fcntl(fd, F_PREALLOCATE, &fst);
        }
    }
#endif
    if (ftruncate(fd, (off_t)total_file_size) != 0) {
        save_rc = MALM_DISK_CACHE_ERR_IO;
        goto save_abort;
    }

    MalmDiskWriteShared wsh;
    wsh.fd       = fd;
    wsh.snap     = snap;
    wsh.wsecs    = wsecs;
    wsh.n_secs   = n_secs;
    wsh.next_sec = 0u;
    wsh.err      = MALM_DISK_CACHE_OK;

    uint32_t nw_threads = cache->read_threads;
    if (nw_threads > n_secs) nw_threads = n_secs;
    if (nw_threads <= 1u) {
        malm_dc_write_worker(&wsh);
    } else {
        pthread_t th[MALM_DISK_CACHE_MAX_THREADS];
        uint32_t spawned = 0u;
        for (uint32_t t = 0; t + 1u < nw_threads; ++t) {
            if (pthread_create(&th[spawned], NULL, malm_dc_write_worker, &wsh) == 0) {
                spawned++;
            }
        }
        malm_dc_write_worker(&wsh);
        for (uint32_t t = 0; t < spawned; ++t) {
            pthread_join(th[t], NULL);
        }
    }
    if (wsh.err != MALM_DISK_CACHE_OK) {
        save_rc = wsh.err;
        goto save_abort;
    }

    // Build 4 KiB-aligned header + tokens block
    hdr_block = (uint8_t *)malm_dc_alloc_aligned((size_t)payload_offset);
    if (!hdr_block) {
        save_rc = MALM_DISK_CACHE_ERR_OOM;
        goto save_abort;
    }
    memset(hdr_block, 0, (size_t)payload_offset);

    MalmDiskCacheHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = MALM_DISK_CACHE_MAGIC;
    hdr.version           = MALM_DISK_CACHE_VERSION;
    hdr.header_size       = (uint32_t)sizeof(MalmDiskCacheHeader);
    hdr.model_fingerprint = c->model_fingerprint;
    hdr.compat_hash       = cache->compat_hash;
    hdr.kv_q8             = c->kv_q8;
    hdr.gdn_bf16          = c->gdn_bf16;
    hdr.has_indexer       = c->has_indexer;
    hdr.has_mtp           = c->has_mtp;
    hdr.ctx_cap           = c->ctx_cap;
    hdr.n_qsa_layers      = c->n_qsa_layers;
    hdr.n_gdn_layers      = c->n_gdn_layers;
    hdr.compat_flags      = c->compat_flags;
    hdr.n_tokens          = len;
    hdr.cap               = snap->cap >= len ? snap->cap : malm_dc_round_cap(len);
    hdr.mtp_ready         = snap->mtp_ready;
    hdr.is_sys_anchor     = snap->is_sys_anchor;
    hdr.rope_pos_delta    = snap->rope_pos_delta;
    hdr.engram[0]         = snap->engram[0];
    hdr.engram[1]         = snap->engram[1];
    hdr.df_valid          = save_df;
    hdr.df_ring_len       = save_df ? snap->df_ring_len : 0u;
    hdr.n_sections        = n_secs;
    hdr.img_sig           = snap->img_sig;
    hdr.df_fingerprint    = save_df ? cur_df_fp : 0ULL;
    hdr.token_hash        = token_hash;
    hdr.created_ns        = malm_dc_now_realtime_ns();
    hdr.tokens_offset     = tokens_offset;
    hdr.payload_offset    = payload_offset;
    hdr.total_file_size   = total_file_size;

    uint64_t sec_hashes[MALM_DISK_CACHE_MAX_SECTIONS];
    for (uint32_t i = 0; i < n_secs; ++i) {
        hdr.sections[i].section_id  = wsecs[i].section_id;
        hdr.sections[i].reserved    = 0u;
        hdr.sections[i].file_offset = wsecs[i].file_offset;
        hdr.sections[i].raw_size    = wsecs[i].raw_size;
        hdr.sections[i].disk_size   = wsecs[i].disk_size;
        hdr.sections[i].xxh64       = wsecs[i].xxh64;
        sec_hashes[i]               = wsecs[i].xxh64;
    }
    hdr.payload_checksum = malm_xxh64(sec_hashes, (size_t)n_secs * sizeof(uint64_t), 0x4D414C4D50415931ULL);
    hdr.header_checksum  = 0ULL;

    memcpy(hdr_block, &hdr, sizeof(hdr));
    memcpy(hdr_block + tokens_offset, snap->tokens, (size_t)tok_bytes);
    hdr.header_checksum = malm_xxh64(hdr_block, (size_t)payload_offset, 0x4D414C4D48445231ULL);
    memcpy(hdr_block + offsetof(MalmDiskCacheHeader, header_checksum),
           &hdr.header_checksum, sizeof(hdr.header_checksum));

    if (malm_dc_pwrite_all(fd, hdr_block, (size_t)payload_offset, 0ULL) != 0) {
        save_rc = MALM_DISK_CACHE_ERR_IO;
        goto save_abort;
    }
    free(hdr_block);
    hdr_block = NULL;

    // Atomic durability barrier: fsync temp -> close -> lock + generation check -> atomic rename
    if (fsync(fd) != 0) {
        save_rc = MALM_DISK_CACHE_ERR_IO;
        goto save_abort;
    }
    if (close(fd) != 0) {
        fd = -1;
        save_rc = MALM_DISK_CACHE_ERR_IO;
        goto save_abort;
    }
    fd = -1;

    uint64_t now_ns = malm_dc_now_realtime_ns();
    pthread_mutex_lock(&cache->mu);
    if (cache->clear_gen != my_clear_gen || !cache->enabled) {
        // Concurrent malm_disk_cache_clear() invalidated this in-flight save; discard cleanly.
        (void)unlink(tmp_path);
        save_rc = MALM_DISK_CACHE_OK;
    } else if (rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        save_rc = MALM_DISK_CACHE_ERR_IO;
    } else {
        (void)malm_dc_index_upsert_locked(cache, final_name, &hdr, snap->tokens, now_ns);
        cache->stats_saves++;
        malm_dc_enforce_budget_locked(cache, final_name);
        save_rc = MALM_DISK_CACHE_OK;
    }
    if (cache->sync_saves_active > 0u) cache->sync_saves_active--;
    if (cache->sync_saves_active == 0u && !cache->async_active) {
        pthread_cond_broadcast(&cache->async_idle_cv);
    }
    pthread_mutex_unlock(&cache->mu);
    return save_rc;

save_abort:
    free(hdr_block);
    if (fd >= 0) close(fd);
    if (tmp_created) (void)unlink(tmp_path);
    pthread_mutex_lock(&cache->mu);
    if (cache->sync_saves_active > 0u) cache->sync_saves_active--;
    if (cache->sync_saves_active == 0u && !cache->async_active) {
        pthread_cond_broadcast(&cache->async_idle_cv);
    }
    pthread_mutex_unlock(&cache->mu);
    return save_rc;
}

// ============================================================================
// Deep Clone Helper (for safe race-free malm_disk_cache_save_async)
// ============================================================================

static inline void *malm_dc_clone_buf(const void *src, size_t len) {
    if (!src || len == 0) return NULL;
    void *dst = malm_dc_alloc_aligned(len);
    if (!dst) return NULL;
    memcpy(dst, src, len);
    return dst;
}

static inline int malm_dc_snapshot_clone(
    const MalmDiskCacheCompat *c,
    const MalmPrefixSnapshot *src,
    MalmPrefixSnapshot *dst
) {
    memset(dst, 0, sizeof(*dst));
    uint32_t len = src->len;
    if (len == 0u || len > c->ctx_cap || !src->tokens) return MALM_DISK_CACHE_ERR_INVALID;

    dst->len            = len;
    dst->cap            = src->cap >= len ? src->cap : malm_dc_round_cap(len);
    dst->mtp_ready      = src->mtp_ready;
    dst->is_sys_anchor  = src->is_sys_anchor;
    dst->rope_pos_delta = src->rope_pos_delta;
    dst->img_sig        = src->img_sig;
    dst->last_used      = src->last_used;
    dst->bytes_used     = src->bytes_used;
    dst->engram[0]      = src->engram[0];
    dst->engram[1]      = src->engram[1];
    dst->df_valid       = src->df_valid;
    dst->df_ring_len    = src->df_ring_len;

    size_t kv_1l = (size_t)len * malm_dc_kv_tok_bytes(c);
    size_t sc_1l = (size_t)len * malm_dc_sc_tok_bytes(c);

    dst->tokens     = (uint32_t *)malm_dc_clone_buf(src->tokens, (size_t)len * sizeof(uint32_t));
    dst->gdn_S      = malm_dc_clone_buf(src->gdn_S, malm_dc_gdn_s_bytes(c));
    dst->gdn_cstate = malm_dc_clone_buf(src->gdn_cstate, malm_dc_gdn_cstate_bytes(c));
    dst->ple_hist   = malm_dc_clone_buf(src->ple_hist, MALM_DC_PLE_HIST_BYTES);
    if (!dst->tokens || !dst->gdn_S || !dst->gdn_cstate || !dst->ple_hist) goto fail;

    if (src->mtp_h_pending) {
        dst->mtp_h_pending = malm_dc_clone_buf(src->mtp_h_pending, MALM_DC_MTP_HPEND_BYTES);
        if (!dst->mtp_h_pending) goto fail;
    }
    for (uint32_t l = 0; l < c->n_qsa_layers; ++l) {
        dst->K_cache[l] = malm_dc_clone_buf(src->K_cache[l], kv_1l);
        dst->V_cache[l] = malm_dc_clone_buf(src->V_cache[l], kv_1l);
        if (!dst->K_cache[l] || !dst->V_cache[l]) goto fail;
        if (sc_1l) {
            dst->K_scales[l] = malm_dc_clone_buf(src->K_scales[l], sc_1l);
            dst->V_scales[l] = malm_dc_clone_buf(src->V_scales[l], sc_1l);
            if (!dst->K_scales[l] || !dst->V_scales[l]) goto fail;
        }
    }
    if (src->mtp_K_cache && src->mtp_V_cache) {
        dst->mtp_K_cache = malm_dc_clone_buf(src->mtp_K_cache, kv_1l);
        dst->mtp_V_cache = malm_dc_clone_buf(src->mtp_V_cache, kv_1l);
        if (!dst->mtp_K_cache || !dst->mtp_V_cache) goto fail;
        if (sc_1l && src->mtp_K_scales && src->mtp_V_scales) {
            dst->mtp_K_scales = malm_dc_clone_buf(src->mtp_K_scales, sc_1l);
            dst->mtp_V_scales = malm_dc_clone_buf(src->mtp_V_scales, sc_1l);
            if (!dst->mtp_K_scales || !dst->mtp_V_scales) goto fail;
        }
    }
    if (c->has_indexer) {
        dst->idx_k_raw = malm_dc_clone_buf(src->idx_k_raw, MALM_DC_IDX_RAW_TOTAL_BYTES);
        if (!dst->idx_k_raw) goto fail;
        uint32_t n_pool = len >> 2;
        if (n_pool > 0u) {
            size_t pl_1l = (size_t)n_pool * 128ULL * sizeof(uint16_t);
            for (uint32_t l = 0; l < MALM_DISK_CACHE_IDX_LAYERS; ++l) {
                dst->idx_k_pool[l] = malm_dc_clone_buf(src->idx_k_pool[l], pl_1l);
                if (!dst->idx_k_pool[l]) goto fail;
            }
        }
    }
    if (src->df_valid && src->df_K_ring && src->df_V_ring) {
        dst->df_K_ring = malm_dc_clone_buf(src->df_K_ring, MALM_DC_DF_RING_BYTES);
        dst->df_V_ring = malm_dc_clone_buf(src->df_V_ring, MALM_DC_DF_RING_BYTES);
        if (!dst->df_K_ring || !dst->df_V_ring) goto fail;
    } else {
        dst->df_valid = 0u;
    }
    return MALM_DISK_CACHE_OK;

fail:
    malm_prefix_snapshot_free(dst);
    return MALM_DISK_CACHE_ERR_OOM;
}

static __attribute__((unused)) void *malm_dc_async_worker(void *arg) {
    MalmDiskCache *cache = (MalmDiskCache *)arg;
    for (;;) {
        pthread_mutex_lock(&cache->mu);
        while (cache->async_count == 0u && !cache->async_stop) {
            pthread_cond_wait(&cache->async_cv, &cache->mu);
        }
        if (cache->async_count == 0u && cache->async_stop) {
            pthread_mutex_unlock(&cache->mu);
            break;
        }
        MalmDiskAsyncJob job = cache->async_queue[cache->async_head];
        cache->async_head = (cache->async_head + 1u) % MALM_DISK_CACHE_ASYNC_QUEUE_MAX;
        cache->async_count--;
        cache->async_active = 1u;
        cache->async_active_key = job.entry_key;
        pthread_mutex_unlock(&cache->mu);

        (void)malm_dc_save_impl(cache, &job.snap);
        malm_prefix_snapshot_free(&job.snap);

        pthread_mutex_lock(&cache->mu);
        cache->async_active = 0u;
        cache->async_active_key = 0ULL;
        if (cache->async_count == 0u || cache->sync_saves_active == 0u) {
            pthread_cond_broadcast(&cache->async_idle_cv);
        }
        pthread_mutex_unlock(&cache->mu);
    }
    return NULL;
}

// ============================================================================
// Public API
// ============================================================================

static inline int malm_disk_cache_init(
    MalmDiskCache **out_cache,
    const MalmDiskCacheCompat *compat,
    const MalmDiskCacheInitOpts *opts
) {
    if (!out_cache || !compat) return MALM_DISK_CACHE_ERR_INVALID;
    *out_cache = NULL;
    if (compat->ctx_cap == 0u || compat->ctx_cap > (1u << 24)) return MALM_DISK_CACHE_ERR_INVALID;

    MalmDiskCacheCompat norm = *compat;
    if (norm.n_qsa_layers == 0u) norm.n_qsa_layers = MALM_DISK_CACHE_MAX_QSA_LAYERS;
    if (norm.n_gdn_layers == 0u) norm.n_gdn_layers = MALM_DISK_CACHE_MAX_GDN_LAYERS;
    if (norm.n_qsa_layers > MALM_DISK_CACHE_MAX_QSA_LAYERS ||
        norm.n_gdn_layers > MALM_DISK_CACHE_MAX_GDN_LAYERS) {
        return MALM_DISK_CACHE_ERR_INVALID;
    }

    MalmDiskCache *cache = (MalmDiskCache *)calloc(1, sizeof(MalmDiskCache));
    if (!cache) return MALM_DISK_CACHE_ERR_OOM;

    cache->compat = norm;
    cache->compat_hash = malm_dc_compute_compat_hash(&norm);

    // Resolve disk budget (0 disables disk cache)
    if (opts && opts->has_max_bytes) {
        cache->max_bytes = opts->max_bytes;
    } else {
        const char *env_mb = getenv("MALM_DISK_CACHE_MB");
        if (env_mb && env_mb[0]) {
            const char *s = env_mb;
            while (*s == ' ' || *s == '\t') s++;
            if (*s >= '0' && *s <= '9') {
                char *endp = NULL;
                errno = 0;
                unsigned long long mb = strtoull(s, &endp, 10);
                while (endp && (*endp == ' ' || *endp == '\t')) endp++;
                if (errno == 0 && endp && *endp == '\0' && mb <= (UINT64_MAX / (1024ULL * 1024ULL))) {
                    cache->max_bytes = (uint64_t)mb * 1024ULL * 1024ULL;
                } else {
                    cache->max_bytes = MALM_DISK_CACHE_DEFAULT_MB * 1024ULL * 1024ULL;
                }
            } else {
                cache->max_bytes = MALM_DISK_CACHE_DEFAULT_MB * 1024ULL * 1024ULL;
            }
        } else {
            cache->max_bytes = MALM_DISK_CACHE_DEFAULT_MB * 1024ULL * 1024ULL;
        }
    }

    // Resolve read thread count
    uint32_t rt = (opts && opts->read_threads > 0u) ? opts->read_threads : MALM_DISK_CACHE_DEFAULT_THREADS;
    const char *env_th = getenv("MALM_DISK_CACHE_THREADS");
    if ((!opts || opts->read_threads == 0u) && env_th && env_th[0]) {
        int v = atoi(env_th);
        if (v >= 1 && v <= (int)MALM_DISK_CACHE_MAX_THREADS) rt = (uint32_t)v;
    }
    if (rt > MALM_DISK_CACHE_MAX_THREADS) rt = MALM_DISK_CACHE_MAX_THREADS;
    cache->read_threads = rt;

    if (pthread_mutex_init(&cache->mu, NULL) != 0) {
        free(cache);
        return MALM_DISK_CACHE_ERR_OOM;
    }
    if (pthread_cond_init(&cache->async_cv, NULL) != 0) {
        pthread_mutex_destroy(&cache->mu);
        free(cache);
        return MALM_DISK_CACHE_ERR_OOM;
    }
    if (pthread_cond_init(&cache->async_idle_cv, NULL) != 0) {
        pthread_cond_destroy(&cache->async_cv);
        pthread_mutex_destroy(&cache->mu);
        free(cache);
        return MALM_DISK_CACHE_ERR_OOM;
    }

    if (cache->max_bytes == 0ULL) {
        cache->enabled = 0u;
        *out_cache = cache;
        return MALM_DISK_CACHE_OK;
    }

    // Resolve cache directory
    const char *dir = NULL;
    char default_dir[PATH_MAX];
    if (opts && opts->dir_path && opts->dir_path[0]) {
        dir = opts->dir_path;
    } else {
        const char *env_dir = getenv("MALM_DISK_CACHE_DIR");
        if (env_dir && env_dir[0]) {
            dir = env_dir;
        } else {
            const char *home = getenv("HOME");
            if (!home || !home[0]) {
                pthread_cond_destroy(&cache->async_idle_cv);
                pthread_cond_destroy(&cache->async_cv);
                pthread_mutex_destroy(&cache->mu);
                free(cache);
                return MALM_DISK_CACHE_ERR_INVALID;
            }
            int n = snprintf(default_dir, sizeof(default_dir), "%s/Library/Caches/malm/prefix_cache", home);
            if (n < 0 || (size_t)n >= sizeof(default_dir)) {
                pthread_cond_destroy(&cache->async_idle_cv);
                pthread_cond_destroy(&cache->async_cv);
                pthread_mutex_destroy(&cache->mu);
                free(cache);
                return MALM_DISK_CACHE_ERR_INVALID;
            }
            dir = default_dir;
        }
    }

    int dn = snprintf(cache->dir_path, sizeof(cache->dir_path), "%s", dir);
    if (dn < 0 || (size_t)dn >= sizeof(cache->dir_path)) {
        pthread_cond_destroy(&cache->async_idle_cv);
        pthread_cond_destroy(&cache->async_cv);
        pthread_mutex_destroy(&cache->mu);
        free(cache);
        return MALM_DISK_CACHE_ERR_INVALID;
    }
    if (malm_dc_mkdir_p(cache->dir_path) != 0) {
        pthread_cond_destroy(&cache->async_idle_cv);
        pthread_cond_destroy(&cache->async_cv);
        pthread_mutex_destroy(&cache->mu);
        free(cache);
        return MALM_DISK_CACHE_ERR_IO;
    }
    struct stat dst;
    if (lstat(cache->dir_path, &dst) != 0 || !S_ISDIR(dst.st_mode) || dst.st_uid != geteuid()) {
        pthread_cond_destroy(&cache->async_idle_cv);
        pthread_cond_destroy(&cache->async_cv);
        pthread_mutex_destroy(&cache->mu);
        free(cache);
        return MALM_DISK_CACHE_ERR_IO;
    }

    cache->enabled = 1u;

    pthread_mutex_lock(&cache->mu);
    malm_dc_scan_directory_locked(cache);
    malm_dc_enforce_budget_locked(cache, NULL);
    pthread_mutex_unlock(&cache->mu);

    *out_cache = cache;
    return MALM_DISK_CACHE_OK;
}

static inline void malm_disk_cache_set_dflash2_fingerprint(MalmDiskCache *cache, uint64_t df_fingerprint) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    cache->df_fingerprint = df_fingerprint;
    pthread_mutex_unlock(&cache->mu);
}

static inline int malm_disk_cache_save(MalmDiskCache *cache, const MalmPrefixSnapshot *snap) {
    return malm_dc_save_impl(cache, snap);
}

static inline int malm_dc_enqueue_async_owned(MalmDiskCache *cache, MalmPrefixSnapshot *owned) {
    uint64_t tok_h = malm_xxh64(owned->tokens, (size_t)owned->len * sizeof(uint32_t), 0x4D414C4D544F4B31ULL);
    uint64_t key = malm_dc_compute_entry_key(
        cache->compat_hash, owned->img_sig, owned->rope_pos_delta, owned->len, tok_h
    );

    pthread_mutex_lock(&cache->mu);
    if (cache->async_stop) {
        pthread_mutex_unlock(&cache->mu);
        malm_prefix_snapshot_free(owned);
        return MALM_DISK_CACHE_SKIPPED;
    }
    if (!cache->async_started) {
        if (pthread_create(&cache->async_thread, NULL, malm_dc_async_worker, cache) != 0) {
            pthread_mutex_unlock(&cache->mu);
            malm_prefix_snapshot_free(owned);
            return MALM_DISK_CACHE_ERR_OOM;
        }
        cache->async_started = 1u;
    }
    // Deduplicate against currently running & queued jobs or drop if queue is full
    if (cache->async_active && cache->async_active_key == key) {
        pthread_mutex_unlock(&cache->mu);
        malm_prefix_snapshot_free(owned);
        return MALM_DISK_CACHE_SKIPPED;
    }
    for (uint32_t i = 0; i < cache->async_count; ++i) {
        uint32_t slot = (cache->async_head + i) % MALM_DISK_CACHE_ASYNC_QUEUE_MAX;
        if (cache->async_queue[slot].entry_key == key) {
            pthread_mutex_unlock(&cache->mu);
            malm_prefix_snapshot_free(owned);
            return MALM_DISK_CACHE_SKIPPED;
        }
    }
    if (cache->async_count >= MALM_DISK_CACHE_ASYNC_QUEUE_MAX) {
        pthread_mutex_unlock(&cache->mu);
        malm_prefix_snapshot_free(owned);
        return MALM_DISK_CACHE_SKIPPED;
    }
    uint32_t tail = (cache->async_head + cache->async_count) % MALM_DISK_CACHE_ASYNC_QUEUE_MAX;
    cache->async_queue[tail].snap = *owned;
    cache->async_queue[tail].entry_key = key;
    cache->async_count++;
    memset(owned, 0, sizeof(*owned));
    pthread_cond_signal(&cache->async_cv);
    pthread_mutex_unlock(&cache->mu);
    return MALM_DISK_CACHE_OK;
}

static inline int malm_disk_cache_save_async(MalmDiskCache *cache, const MalmPrefixSnapshot *snap) {
    if (!cache || !snap) return MALM_DISK_CACHE_ERR_INVALID;
    if (!cache->enabled) return MALM_DISK_CACHE_SKIPPED;

    MalmPrefixSnapshot cloned;
    int rc = malm_dc_snapshot_clone(&cache->compat, snap, &cloned);
    if (rc != MALM_DISK_CACHE_OK) return rc;
    return malm_dc_enqueue_async_owned(cache, &cloned);
}

// Zero-copy async save: transfers buffer ownership out of *snap_owned (ideal for RAM slot eviction).
static inline int malm_disk_cache_save_async_take(MalmDiskCache *cache, MalmPrefixSnapshot *snap_owned) {
    if (!cache || !snap_owned) return MALM_DISK_CACHE_ERR_INVALID;
    if (!cache->enabled || snap_owned->len == 0u || !snap_owned->tokens) {
        malm_prefix_snapshot_free(snap_owned);
        return MALM_DISK_CACHE_SKIPPED;
    }
    return malm_dc_enqueue_async_owned(cache, snap_owned);
}

static inline void malm_disk_cache_flush(MalmDiskCache *cache) {
    if (!cache) return;
    pthread_mutex_lock(&cache->mu);
    while (cache->async_count > 0u || cache->async_active) {
        pthread_cond_wait(&cache->async_idle_cv, &cache->mu);
    }
    pthread_mutex_unlock(&cache->mu);
}

// Finds longest reusable prefix in memory index (zero disk I/O).
// Returns 1 if a match was found, 0 otherwise.
static inline int malm_disk_cache_find_best_ex(
    MalmDiskCache *cache,
    const uint32_t *tokens,
    uint32_t n_tokens,
    uint32_t max_match_len,
    uint64_t img_sig,
    uint32_t require_mtp_ready,
    MalmDiskCacheMatch *out_match
) {
    if (!cache || !cache->enabled || !tokens || n_tokens == 0u) return 0;
    uint32_t cap_len = (max_match_len == 0u || max_match_len > n_tokens) ? n_tokens : max_match_len;
    if (cap_len > cache->compat.ctx_cap) cap_len = cache->compat.ctx_cap;

    pthread_mutex_lock(&cache->mu);
    const MalmDiskIndexEntry *best = NULL;
    for (size_t i = 0; i < cache->n_entries; ++i) {
        const MalmDiskIndexEntry *e = &cache->entries[i];
        if (e->n_tokens == 0u || e->n_tokens > cap_len || !e->tokens) continue;
        if (e->img_sig != img_sig) continue;
        if (require_mtp_ready && !e->mtp_ready) continue;

        // Fast reject on endpoints before full memcmp
        if (e->tokens[0] != tokens[0] || e->tokens[e->n_tokens - 1u] != tokens[e->n_tokens - 1u]) {
            continue;
        }
        // Only run full memcmp if this candidate can beat `best`
        if (best) {
            if (e->n_tokens < best->n_tokens) continue;
            if (e->n_tokens == best->n_tokens) {
                if (e->is_sys_anchor < best->is_sys_anchor) continue;
                if (e->is_sys_anchor == best->is_sys_anchor && e->lru_tick <= best->lru_tick) continue;
            }
        }
        if (memcmp(e->tokens, tokens, (size_t)e->n_tokens * sizeof(uint32_t)) != 0) continue;
        best = e;
    }

    int found = 0;
    if (best) {
        found = 1;
        if (out_match) {
            memset(out_match, 0, sizeof(*out_match));
            out_match->n_tokens       = best->n_tokens;
            out_match->is_sys_anchor  = best->is_sys_anchor;
            out_match->mtp_ready      = best->mtp_ready;
            out_match->df_fingerprint = best->df_fingerprint;
            out_match->df_valid       = (best->df_valid && best->df_fingerprint == cache->df_fingerprint) ? 1u : 0u;
            out_match->rope_pos_delta = best->rope_pos_delta;
            out_match->img_sig        = best->img_sig;
            out_match->token_hash     = best->token_hash;
            out_match->file_size      = best->file_size;
            snprintf(out_match->filename, sizeof(out_match->filename), "%s", best->filename);
        }
    }
    pthread_mutex_unlock(&cache->mu);
    return found;
}

static inline int malm_disk_cache_find_best(
    MalmDiskCache *cache,
    const uint32_t *tokens,
    uint32_t n_tokens,
    MalmDiskCacheMatch *out_match
) {
    return malm_disk_cache_find_best_ex(cache, tokens, n_tokens, n_tokens, 0ULL, 0u, out_match);
}

static inline int malm_dc_load_file(
    MalmDiskCache *cache,
    const char *filename,
    const uint32_t *query_tokens,
    uint32_t query_len,
    uint32_t max_match_len,
    uint64_t expected_img_sig,
    uint32_t require_mtp_ready,
    MalmPrefixSnapshot *out_snap
) {
    memset(out_snap, 0, sizeof(*out_snap));

    uint32_t eff_max = (max_match_len == 0u || max_match_len > query_len) ? query_len : max_match_len;

    char full[PATH_MAX];
    int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, filename);
    if (n < 0 || (size_t)n >= sizeof(full)) return MALM_DISK_CACHE_ERR_INVALID;

    int fd = open(full, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return MALM_DISK_CACHE_ERR_NOT_FOUND;
#if defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
#if defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 0);
#endif

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return MALM_DISK_CACHE_ERR_IO;
    }
    if ((uint64_t)st.st_size < MALM_DISK_CACHE_PAGE_SIZE) {
        close(fd);
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }

    // Read initial 4 KiB page (aligned) to inspect header & payload_offset
    uint8_t *first_page = (uint8_t *)malm_dc_alloc_aligned(MALM_DISK_CACHE_PAGE_SIZE);
    if (!first_page) {
        close(fd);
        return MALM_DISK_CACHE_ERR_OOM;
    }
    if (malm_dc_pread_all(fd, first_page, MALM_DISK_CACHE_PAGE_SIZE, 0ULL) != 0) {
        free(first_page);
        close(fd);
        return MALM_DISK_CACHE_ERR_IO;
    }

    MalmDiskCacheHeader hdr;
    memcpy(&hdr, first_page, sizeof(hdr));
    if (!malm_dc_compat_matches_header(&cache->compat, cache->compat_hash, &hdr)) {
        free(first_page);
        close(fd);
        return MALM_DISK_CACHE_ERR_INCOMPAT;
    }
    if (hdr.n_tokens == 0u ||
        hdr.n_tokens > cache->compat.ctx_cap ||
        hdr.payload_offset < MALM_DISK_CACHE_PAGE_SIZE ||
        hdr.payload_offset > (uint64_t)st.st_size ||
        (hdr.payload_offset & (MALM_DISK_CACHE_PAGE_SIZE - 1ULL)) != 0ULL) {
        free(first_page);
        close(fd);
        return MALM_DISK_CACHE_ERR_CORRUPT;
    }
    if (hdr.n_tokens > eff_max || hdr.img_sig != expected_img_sig || (require_mtp_ready && !hdr.mtp_ready)) {
        free(first_page);
        close(fd);
        return MALM_DISK_CACHE_ERR_NOT_FOUND;
    }

    uint8_t *hdr_block = first_page;
    if (hdr.payload_offset > MALM_DISK_CACHE_PAGE_SIZE) {
        hdr_block = (uint8_t *)malm_dc_alloc_aligned((size_t)hdr.payload_offset);
        if (!hdr_block) {
            free(first_page);
            close(fd);
            return MALM_DISK_CACHE_ERR_OOM;
        }
        memcpy(hdr_block, first_page, MALM_DISK_CACHE_PAGE_SIZE);
        free(first_page);
        if (malm_dc_pread_all(fd, hdr_block + MALM_DISK_CACHE_PAGE_SIZE,
                              (size_t)(hdr.payload_offset - MALM_DISK_CACHE_PAGE_SIZE),
                              MALM_DISK_CACHE_PAGE_SIZE) != 0) {
            free(hdr_block);
            close(fd);
            return MALM_DISK_CACHE_ERR_IO;
        }
    }

    int vrc = malm_dc_validate_header_block(
        hdr_block, (size_t)hdr.payload_offset, (uint64_t)st.st_size,
        &cache->compat, cache->compat_hash
    );
    if (vrc != MALM_DISK_CACHE_OK) {
        free(hdr_block);
        close(fd);
        return vrc;
    }

    const uint32_t *file_tokens = (const uint32_t *)(hdr_block + hdr.tokens_offset);
    if (memcmp(file_tokens, query_tokens, (size_t)hdr.n_tokens * sizeof(uint32_t)) != 0) {
        free(hdr_block);
        close(fd);
        return MALM_DISK_CACHE_ERR_NOT_FOUND;
    }

    // Allocate 16 KiB-aligned destination buffers matching MalmPrefixSlot layout
    const MalmDiskCacheCompat *c = &cache->compat;
    uint32_t len = hdr.n_tokens;
    uint32_t cap = malm_dc_round_cap(len);
    size_t tok_cap_b = (size_t)cap * sizeof(uint32_t);
    size_t kv_cap_1l = (size_t)cap * malm_dc_kv_tok_bytes(c);
    size_t sc_cap_1l = (size_t)cap * malm_dc_sc_tok_bytes(c);
    size_t kv_raw_1l = (size_t)len * malm_dc_kv_tok_bytes(c);
    size_t sc_raw_1l = (size_t)len * malm_dc_sc_tok_bytes(c);
    size_t pl_cap_1l = (size_t)(cap >> 2) * 128ULL * sizeof(uint16_t);
    size_t pl_raw_1l = (size_t)(len >> 2) * 128ULL * sizeof(uint16_t);

    out_snap->tokens = (uint32_t *)malm_dc_alloc_aligned(tok_cap_b);
    if (!out_snap->tokens) {
        free(hdr_block);
        close(fd);
        return MALM_DISK_CACHE_ERR_OOM;
    }
    memcpy(out_snap->tokens, file_tokens, (size_t)len * sizeof(uint32_t));
    free(hdr_block);

    MalmDiskReadTask tasks[MALM_DISK_CACHE_MAX_SECTIONS];
    uint32_t n_tasks = 0u;
    int alloc_err = MALM_DISK_CACHE_OK;
    uint32_t has_mtp_kv = 0u;
    uint64_t seen_mask = 0ULL;

    for (uint32_t i = 0; i < hdr.n_sections; ++i) {
        const MalmDiskSectionDesc *sd = &hdr.sections[i];
        void *dst = NULL;
        uint64_t dst_cap = 0ULL;
        uint64_t expect_raw = 0ULL;

        uint32_t sid = sd->section_id;
        if (sid >= MALM_DISK_CACHE_MAX_SECTIONS || (seen_mask & (1ULL << sid)) != 0ULL) {
            alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            break;
        }
        seen_mask |= (1ULL << sid);
        if (sid == MALM_DC_SEC_GDN_S) {
            expect_raw = (uint64_t)malm_dc_gdn_s_bytes(c);
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->gdn_S = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_GDN_CSTATE) {
            expect_raw = (uint64_t)malm_dc_gdn_cstate_bytes(c);
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->gdn_cstate = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_PLE_HIST) {
            expect_raw = MALM_DC_PLE_HIST_BYTES;
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->ple_hist = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_MTP_H_PENDING) {
            expect_raw = MALM_DC_MTP_HPEND_BYTES;
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->mtp_h_pending = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid >= MALM_DC_SEC_K_CACHE_0 && sid < MALM_DC_SEC_K_CACHE_0 + c->n_qsa_layers) {
            uint32_t l = sid - MALM_DC_SEC_K_CACHE_0;
            expect_raw = (uint64_t)kv_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)kv_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->K_cache[l] = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid >= MALM_DC_SEC_V_CACHE_0 && sid < MALM_DC_SEC_V_CACHE_0 + c->n_qsa_layers) {
            uint32_t l = sid - MALM_DC_SEC_V_CACHE_0;
            expect_raw = (uint64_t)kv_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)kv_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->V_cache[l] = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sc_raw_1l && sid >= MALM_DC_SEC_K_SCALES_0 && sid < MALM_DC_SEC_K_SCALES_0 + c->n_qsa_layers) {
            uint32_t l = sid - MALM_DC_SEC_K_SCALES_0;
            expect_raw = (uint64_t)sc_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)sc_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->K_scales[l] = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sc_raw_1l && sid >= MALM_DC_SEC_V_SCALES_0 && sid < MALM_DC_SEC_V_SCALES_0 + c->n_qsa_layers) {
            uint32_t l = sid - MALM_DC_SEC_V_SCALES_0;
            expect_raw = (uint64_t)sc_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)sc_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->V_scales[l] = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_MTP_K_CACHE) {
            expect_raw = (uint64_t)kv_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)kv_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->mtp_K_cache = malm_dc_alloc_aligned((size_t)dst_cap);
            has_mtp_kv = 1u;
        } else if (sid == MALM_DC_SEC_MTP_V_CACHE) {
            expect_raw = (uint64_t)kv_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)kv_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->mtp_V_cache = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sc_raw_1l && sid == MALM_DC_SEC_MTP_K_SCALES) {
            expect_raw = (uint64_t)sc_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)sc_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->mtp_K_scales = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sc_raw_1l && sid == MALM_DC_SEC_MTP_V_SCALES) {
            expect_raw = (uint64_t)sc_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)sc_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->mtp_V_scales = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (c->has_indexer && sid == MALM_DC_SEC_IDX_K_RAW) {
            expect_raw = MALM_DC_IDX_RAW_TOTAL_BYTES;
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->idx_k_raw = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (c->has_indexer && sid >= MALM_DC_SEC_IDX_K_POOL_0 &&
                   sid < MALM_DC_SEC_IDX_K_POOL_0 + MALM_DISK_CACHE_IDX_LAYERS) {
            uint32_t l = sid - MALM_DC_SEC_IDX_K_POOL_0;
            expect_raw = (uint64_t)pl_raw_1l;
            dst_cap    = malm_dc_align_up((uint64_t)pl_cap_1l, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->idx_k_pool[l] = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_DF_K_RING) {
            expect_raw = MALM_DC_DF_RING_BYTES;
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->df_K_ring = malm_dc_alloc_aligned((size_t)dst_cap);
        } else if (sid == MALM_DC_SEC_DF_V_RING) {
            expect_raw = MALM_DC_DF_RING_BYTES;
            dst_cap    = malm_dc_align_up(expect_raw, MALM_DISK_CACHE_PAGE_SIZE);
            dst        = out_snap->df_V_ring = malm_dc_alloc_aligned((size_t)dst_cap);
        } else {
            alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            break;
        }

        if (sd->raw_size != expect_raw) {
            alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            break;
        }
        if (!dst) {
            alloc_err = MALM_DISK_CACHE_ERR_OOM;
            break;
        }

        tasks[n_tasks].desc          = sd;
        tasks[n_tasks].dst           = dst;
        tasks[n_tasks].dst_cap       = dst_cap;
        n_tasks++;
    }

    // Verify all mandatory sections were present and paired sections are atomic
    if (alloc_err == MALM_DISK_CACHE_OK) {
        if (!out_snap->gdn_S || !out_snap->gdn_cstate || !out_snap->ple_hist) {
            alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
        }
        for (uint32_t l = 0; alloc_err == MALM_DISK_CACHE_OK && l < c->n_qsa_layers; ++l) {
            if (!out_snap->K_cache[l] || !out_snap->V_cache[l]) alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            if (sc_raw_1l && (!out_snap->K_scales[l] || !out_snap->V_scales[l])) {
                alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            }
        }
        if (alloc_err == MALM_DISK_CACHE_OK) {
            int any_mtp_kv = (out_snap->mtp_K_cache || out_snap->mtp_V_cache ||
                              out_snap->mtp_K_scales || out_snap->mtp_V_scales) ? 1 : 0;
            int all_mtp_kv = (out_snap->mtp_K_cache && out_snap->mtp_V_cache &&
                              (!sc_raw_1l || (out_snap->mtp_K_scales && out_snap->mtp_V_scales))) ? 1 : 0;
            if ((c->has_mtp || hdr.mtp_ready) && (!out_snap->mtp_h_pending || !all_mtp_kv)) {
                alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            } else if (any_mtp_kv && !all_mtp_kv) {
                alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            }
        }
        if (alloc_err == MALM_DISK_CACHE_OK) {
            if ((out_snap->df_K_ring != NULL) != (out_snap->df_V_ring != NULL)) {
                alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            } else if (hdr.df_valid && (hdr.df_ring_len != len || !out_snap->df_K_ring)) {
                alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            }
        }
        if (alloc_err == MALM_DISK_CACHE_OK && c->has_indexer) {
            if (!out_snap->idx_k_raw) alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
            if ((len >> 2) > 0u) {
                for (uint32_t l = 0; alloc_err == MALM_DISK_CACHE_OK && l < MALM_DISK_CACHE_IDX_LAYERS; ++l) {
                    if (!out_snap->idx_k_pool[l]) alloc_err = MALM_DISK_CACHE_ERR_CORRUPT;
                }
            }
        }
    }

    if (alloc_err != MALM_DISK_CACHE_OK) {
        malm_prefix_snapshot_free(out_snap);
        close(fd);
        return alloc_err;
    }

    // Parallel aligned F_NOCACHE pread + XXH64 verification across read_threads workers
    MalmDiskReadShared shared;
    shared.fd        = fd;
    shared.tasks     = tasks;
    shared.n_tasks   = n_tasks;
    shared.next_task = 0u;
    shared.err       = MALM_DISK_CACHE_OK;
    shared.snap      = out_snap;

    uint32_t n_threads = cache->read_threads;
    if (n_threads > n_tasks) n_threads = n_tasks;
    if (n_threads <= 1u) {
        malm_dc_read_worker(&shared);
    } else {
        pthread_t th[MALM_DISK_CACHE_MAX_THREADS];
        uint32_t spawned = 0u;
        for (uint32_t t = 0; t + 1u < n_threads; ++t) {
            if (pthread_create(&th[spawned], NULL, malm_dc_read_worker, &shared) == 0) {
                spawned++;
            }
        }
        // Main thread participates as worker 0
        malm_dc_read_worker(&shared);
        for (uint32_t t = 0; t < spawned; ++t) {
            pthread_join(th[t], NULL);
        }
    }

    if (shared.err != MALM_DISK_CACHE_OK) {
        malm_prefix_snapshot_free(out_snap);
        close(fd);
        return shared.err;
    }

    // Touch mtime on hit so cross-process LRU reflects recent reuse
    (void)futimens(fd, NULL);
    close(fd);

    uint64_t cur_df_fp = 0ULL;
    uint64_t now_ns = malm_dc_now_realtime_ns();
    pthread_mutex_lock(&cache->mu);
    cur_df_fp = cache->df_fingerprint;
    cache->stats_loads++;
    for (size_t i = 0; i < cache->n_entries; ++i) {
        if (strcmp(cache->entries[i].filename, filename) == 0) {
            cache->entries[i].last_access_ns = now_ns;
            cache->entries[i].lru_tick = ++cache->lru_tick;
            out_snap->last_used = cache->entries[i].lru_tick;
            break;
        }
    }
    pthread_mutex_unlock(&cache->mu);

    // Populate metadata fields identically to MalmPrefixSlot; drop stale DFlash2 KV rings if
    // the attached DFlash2 drafter weights changed since this prefix snapshot was written!
    out_snap->len            = len;
    out_snap->cap            = cap;
    out_snap->mtp_ready      = hdr.mtp_ready;
    out_snap->is_sys_anchor  = hdr.is_sys_anchor;
    out_snap->rope_pos_delta = hdr.rope_pos_delta;
    out_snap->img_sig        = hdr.img_sig;
    out_snap->engram[0]      = hdr.engram[0];
    out_snap->engram[1]      = hdr.engram[1];
    uint32_t df_fp_ok = (cur_df_fp == hdr.df_fingerprint) ? 1u : 0u;
    if (hdr.df_valid && out_snap->df_K_ring && out_snap->df_V_ring && df_fp_ok) {
        out_snap->df_valid    = 1u;
        out_snap->df_ring_len = hdr.df_ring_len;
    } else {
        free(out_snap->df_K_ring); out_snap->df_K_ring = NULL;
        free(out_snap->df_V_ring); out_snap->df_V_ring = NULL;
        out_snap->df_valid    = 0u;
        out_snap->df_ring_len = 0u;
    }
    out_snap->bytes_used     = malm_prefix_snapshot_bytes_for_cap(
        c, cap, has_mtp_kv, out_snap->df_valid
    );

    return MALM_DISK_CACHE_OK;
}

static inline int malm_disk_cache_find_and_load_ex(
    MalmDiskCache *cache,
    const uint32_t *tokens,
    uint32_t n_tokens,
    uint32_t max_match_len,
    uint64_t img_sig,
    uint32_t require_mtp_ready,
    MalmPrefixSnapshot *out_snap
) {
    if (!cache || !tokens || n_tokens == 0u || !out_snap) return MALM_DISK_CACHE_ERR_INVALID;
    memset(out_snap, 0, sizeof(*out_snap));
    if (!cache->enabled) return MALM_DISK_CACHE_ERR_NOT_FOUND;

    uint32_t eff_max = (max_match_len == 0u || max_match_len > n_tokens) ? n_tokens : max_match_len;

    int last_rc = MALM_DISK_CACHE_ERR_NOT_FOUND;
    for (int attempt = 0; attempt < 4; ++attempt) {
        MalmDiskCacheMatch m;
        if (!malm_disk_cache_find_best_ex(
                cache, tokens, n_tokens, eff_max, img_sig,
                require_mtp_ready, &m)) {
            return last_rc;
        }

        int rc = malm_dc_load_file(
            cache, m.filename, tokens, n_tokens, eff_max, img_sig, require_mtp_ready, out_snap
        );
        if (rc == MALM_DISK_CACHE_OK) {
            return MALM_DISK_CACHE_OK;
        }
        last_rc = rc;
        if (rc == MALM_DISK_CACHE_ERR_CORRUPT ||
            rc == MALM_DISK_CACHE_ERR_NOT_FOUND ||
            rc == MALM_DISK_CACHE_ERR_INCOMPAT) {
            pthread_mutex_lock(&cache->mu);
            if (rc == MALM_DISK_CACHE_ERR_CORRUPT) {
                cache->stats_corrupt_rejects++;
                char cpath[PATH_MAX];
                int cn = snprintf(cpath, sizeof(cpath), "%s/%s", cache->dir_path, m.filename);
                if (cn > 0 && (size_t)cn < sizeof(cpath)) {
                    (void)unlink(cpath);
                }
            }
            malm_dc_index_remove_by_name_locked(cache, m.filename);
            pthread_mutex_unlock(&cache->mu);
            memset(out_snap, 0, sizeof(*out_snap));
            continue;
        }
        return rc;
    }
    return last_rc;
}

static inline int malm_disk_cache_find_and_load(
    MalmDiskCache *cache,
    const uint32_t *tokens,
    uint32_t n_tokens,
    MalmPrefixSnapshot *out_snap
) {
    return malm_disk_cache_find_and_load_ex(
        cache, tokens, n_tokens, n_tokens, 0ULL, 0u, out_snap
    );
}

static inline void malm_disk_cache_stats(
    MalmDiskCache *cache,
    uint64_t *bytes_out,
    uint64_t *max_bytes_out,
    uint64_t *entries_out,
    uint64_t *hits_out
) {
    uint64_t bytes = 0ULL, max_b = 0ULL, entries = 0ULL, hits = 0ULL;
    if (cache) {
        pthread_mutex_lock(&cache->mu);
        if (cache->enabled) {
            max_b = cache->max_bytes;
            entries = (uint64_t)cache->n_entries;
            hits = cache->stats_loads;
            for (size_t i = 0; i < cache->n_entries; ++i) {
                bytes += cache->entries[i].file_size;
            }
        }
        pthread_mutex_unlock(&cache->mu);
    }
    if (bytes_out) *bytes_out = bytes;
    if (max_bytes_out) *max_bytes_out = max_b;
    if (entries_out) *entries_out = entries;
    if (hits_out) *hits_out = hits;
}

static inline int malm_disk_cache_clear(
    MalmDiskCache *cache,
    uint64_t *freed_entries_out,
    uint64_t *freed_bytes_out
) {
    uint64_t freed_entries = 0ULL;
    uint64_t freed_bytes = 0ULL;
    if (!cache) {
        if (freed_entries_out) *freed_entries_out = 0ULL;
        if (freed_bytes_out) *freed_bytes_out = 0ULL;
        return 0;
    }

    pthread_mutex_lock(&cache->mu);
    // Advance clear generation so any in-flight sync or async save discards its temp file on finish.
    cache->clear_gen++;
    // Drop queued async save jobs that have not started yet.
    for (uint32_t i = 0; i < cache->async_count; ++i) {
        uint32_t slot = (cache->async_head + i) % MALM_DISK_CACHE_ASYNC_QUEUE_MAX;
        malm_prefix_snapshot_free(&cache->async_queue[slot].snap);
    }
    cache->async_head = 0u;
    cache->async_count = 0u;
    // Wait for any in-flight background or sync write to finish so it cannot recreate a file after unlink.
    while (cache->async_active || cache->sync_saves_active > 0u) {
        pthread_cond_wait(&cache->async_idle_cv, &cache->mu);
    }

    int enabled = cache->enabled ? 1 : 0;
    if (enabled) {
        for (size_t i = 0; i < cache->n_entries; ++i) {
            char full[PATH_MAX];
            int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, cache->entries[i].filename);
            if (n > 0 && (size_t)n < sizeof(full) && unlink(full) == 0) {
                freed_entries++;
                freed_bytes += cache->entries[i].file_size;
            }
            malm_dc_entry_free(&cache->entries[i]);
        }
        cache->n_entries = 0;

        // Also unlink any unindexed/incompatible .mpfx files remaining in cache dir.
        DIR *d = opendir(cache->dir_path);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                if (de->d_name[0] == '.') continue;
                if (!malm_dc_has_suffix(de->d_name, ".mpfx")) continue;
                char full[PATH_MAX];
                int n = snprintf(full, sizeof(full), "%s/%s", cache->dir_path, de->d_name);
                if (n > 0 && (size_t)n < sizeof(full)) {
                    struct stat st;
                    uint64_t fsz = (lstat(full, &st) == 0 && S_ISREG(st.st_mode)) ? (uint64_t)st.st_size : 0ULL;
                    if (unlink(full) == 0) {
                        freed_entries++;
                        freed_bytes += fsz;
                    }
                }
            }
            closedir(d);
        }
    }
    pthread_mutex_unlock(&cache->mu);

    if (freed_entries_out) *freed_entries_out = freed_entries;
    if (freed_bytes_out) *freed_bytes_out = freed_bytes;
    return enabled;
}

static inline void malm_disk_cache_free(MalmDiskCache *cache) {
    if (!cache) return;

    pthread_mutex_lock(&cache->mu);
    uint32_t had_thread = cache->async_started;
    cache->async_stop = 1u;
    pthread_cond_broadcast(&cache->async_cv);
    pthread_mutex_unlock(&cache->mu);

    if (had_thread) {
        pthread_join(cache->async_thread, NULL);
    }

    // Drain any leftover jobs (defensive)
    for (uint32_t i = 0; i < cache->async_count; ++i) {
        uint32_t slot = (cache->async_head + i) % MALM_DISK_CACHE_ASYNC_QUEUE_MAX;
        malm_prefix_snapshot_free(&cache->async_queue[slot].snap);
    }
    for (size_t i = 0; i < cache->n_entries; ++i) {
        malm_dc_entry_free(&cache->entries[i]);
    }
    free(cache->entries);
    pthread_cond_destroy(&cache->async_idle_cv);
    pthread_cond_destroy(&cache->async_cv);
    pthread_mutex_destroy(&cache->mu);
    free(cache);
}

#endif /* MALM_PREFIX_DISK_CACHE_H */
