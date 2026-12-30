#ifndef MALM_MULTISLOT_META_H
#define MALM_MULTISLOT_META_H

// Shared C / ObjC / Metal 3.1 layout for Mode C1 Continuous Batching & Unified Paged KV.
// Included by both metal/multislot.metal (MSL) and metal/paged_kv.h / metal/qwen4_engine.m (ObjC).

#define MALM_MS_MAX_SLOTS        4u
#define MALM_MS_MAX_BATCH        8u
#define MALM_MS_PAGE_TOKENS      256u
#define MALM_MS_PAGE_SHIFT       8u
#define MALM_MS_PAGE_MASK        255u
#define MALM_MS_PAGE_BLOCKS      64u   // 256 tokens / 4 tokens per QSA indexer block
#define MALM_MS_PAGE_BLK_SHIFT   6u
#define MALM_MS_PAGE_BLK_MASK    63u
#define MALM_MS_MAX_PAGES_SLOT   256u  // 256 * 256 = 65,536 max logical tokens/slot
#define MALM_MS_IDX_RAW_SLOTS    16u   // compact decode raw K ring per slot (88 KiB/slot across 11L)
#define MALM_MS_IDX_RAW_MASK     15u

#ifdef __METAL_VERSION__
typedef uint malm_ms_u32;
#else
#include <stdint.h>
typedef uint32_t malm_ms_u32;
#endif

// Passed via setBytes (240 bytes <= 4 KiB). Every field is 4-byte aligned.
// Supports BOTH:
//   - chunk_mode == 0 (multi-slot decode / spec verify, B = 1..8 across n_slots = 1..4)
//   - chunk_mode == 1 (single-slot paged chunked prefill, B = 1..1024 for slot_ids[0] starting at slot_pos0[0])
typedef struct {
    malm_ms_u32 B;                    // total rows in this batch (1..8 decode, 1..1024 chunk prefill)
    malm_ms_u32 n_slots;              // active slots in this batch (1..4; 1 when chunk_mode == 1)
    malm_ms_u32 chunk_mode;           // 0 = per-row slot_id[bi]/pos[bi], 1 = single-slot pos = slot_pos0[0]+bi
    malm_ms_u32 mode;                 // 0 = update recurrent state in place, 2 = read-only spec verify
    malm_ms_u32 max_pages_per_slot;   // MALM_MS_MAX_PAGES_SLOT (256)
    malm_ms_u32 max_ctx_pages;        // total physical pages in unified KV pool (e.g. 128=32K, 192=48K)
    malm_ms_u32 kv_stride_toks;       // physical KV tokens per layer (= max_ctx_pages * 256)
    malm_ms_u32 idx_pool_stride_blks; // physical indexer blocks per layer (= max_ctx_pages * 64)
    malm_ms_u32 raw_ring_stride;      // 16 for decode b_ms_idx_k_raw, 2048 for prefill shared ring
    malm_ms_u32 raw_ring_mask;        // 15 for decode, 2047 for prefill
    malm_ms_u32 max_b_scores;         // stride per row in b_idx_scores (e.g. 16384 blocks for 64K logical)
    malm_ms_u32 layer_idx;            // 0..39 trunk layer or 0..29 gdn_idx or 0..10 qsa_idx (kernel-specific)
    malm_ms_u32 slot_id[8];           // per-row physical slot id (0..3) when chunk_mode == 0
    malm_ms_u32 pos[8];               // per-row logical position when chunk_mode == 0
    malm_ms_u32 row_in_slot[8];       // per-row offset within slot's contiguous rows (0..slot_cnt-1)
    malm_ms_u32 slot_ids[4];          // physical slot id for active index s = 0..n_slots-1
    malm_ms_u32 slot_row0[4];         // first row bi in [0..B) for active index s
    malm_ms_u32 slot_cnt[4];          // row count for active index s (1..8)
    malm_ms_u32 slot_pend[4];         // deferred lazy GDN tape rows from previous verify for slot s (0..7)
    malm_ms_u32 slot_emit[4];         // post-verify accepted+bonus count n_emit[s] for post-advance kernels
    malm_ms_u32 slot_pos0[4];         // starting logical pos0 for active index s
} MalmBatchMeta;

// Compact work item for qsa_indexer_pool_blocks_multislot (pooling 4-token blocks into paged K_pool).
typedef struct {
    malm_ms_u32 slot_id;      // physical slot id (0..3)
    malm_ms_u32 logical_blk;  // logical block index (tokens [logical_blk*4 .. +3])
    malm_ms_u32 phys_blk;     // physical block index in b_idx_k_pool_cache
    malm_ms_u32 _pad;
} MalmIdxPoolItem;

#endif // MALM_MULTISLOT_META_H
