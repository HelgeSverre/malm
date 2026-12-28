#ifndef MALM_QSA_SPLITK_H
#define MALM_QSA_SPLITK_H

#include <stdint.h>

#define MALM_QSA_PARTIAL_SLOTS (128u * 2u)

// Each (row, split) launches two threadgroups, one per KV head. On M2 Max,
// 70 row/split pairs fill one wave. Short contexts need fewer splits to
// amortize the reduction. Zero selects the ordinary attention kernel.
static inline uint32_t qsa_gqa8_splitk_count(uint32_t batch, uint32_t seq_len) {
    if (!batch || seq_len < 256u) return 0u;
    if (batch <= 2u) return seq_len < 512u ? 8u : 16u;
    if (batch == 3u) return seq_len < 768u ? 8u : 16u;
    if (batch == 4u || batch == 6u) return 8u;
    if (batch == 5u) return seq_len < 1024u ? 6u : 14u;
    if (batch <= 8u && seq_len < 512u) return 4u;
    if (batch <= 35u) return 70u / batch;
    // Splitting a nearly full wave adds a reduction with little benefit.
    // The second wave is most useful for partial batches just over 70 rows.
    if (batch <= 56u || (batch > 70u && batch <= 128u)) return 2u;
    // Preserve the reduction order of full 256-row prefill chunks.
    return 0u;
}

#endif
