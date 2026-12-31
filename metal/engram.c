#include "engram.h"
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif

#define ENGRAM_THREADS 8
#define ENGRAM_ROW_BYTES 72ULL   // 4 IQ4_NL blocks * 18 bytes
#define ENGRAM_BLOCK_BYTES 18ULL // half d + 16 nibble bytes
#define ENGRAM_HEADS 16
#define ENGRAM_MAX_BATCH 1024
#define ENGRAM_MAX_MISSES (ENGRAM_HEADS * ENGRAM_MAX_BATCH)
#define ENGRAM_RUN_SCRATCH 65536ULL // 64 KiB aligned scratch for coalesced prefill pread runs
#define ENGRAM_PLE_EOS 248044U

static const uint64_t kMultipliers[3] = {
    23703573157769ULL, 20109073645365ULL, 8052911324071ULL
};

static const uint64_t kHeadVocab[16] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

static const uint64_t kHeadOffsets[16] = {
    0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
    40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
    80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};

#define ENGRAM_EMPTY_ROW   0xFFFFFFFFu
#define ENGRAM_FREQ_SHIFT  28u
#define ENGRAM_FREQ_MAX    15u
#define ENGRAM_TOUCH_MASK  0x0FFFFFFFu

static const int8_t kIq4NlI8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float fp16_bits_to_f32(uint16_t h) {
    __fp16 v;
    memcpy(&v, &h, sizeof(v));
    return (float)v;
}

static inline void dequant_iq4_nl_row(const uint8_t *raw72, float *dst128) {
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kIq4NlI8);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    for (int blk = 0; blk < 4; ++blk) {
        const uint8_t *b = raw72 + blk * 18;
        uint16_t dh;
        memcpy(&dh, b, 2);
        const float32x4_t vd = vdupq_n_f32(fp16_bits_to_f32(dh));
        const uint8x16_t q  = vld1q_u8(b + 2);
        const uint8x16_t lo = vandq_u8(q, mask_lo);
        const uint8x16_t hi = vshrq_n_u8(q, 4);

        const int8x16_t qlo = vqtbl1q_s8(lut, lo);
        const int8x16_t qhi = vqtbl1q_s8(lut, hi);

        const int16x8_t lo01 = vmovl_s8(vget_low_s8(qlo));
        const int16x8_t lo23 = vmovl_s8(vget_high_s8(qlo));
        const int16x8_t hi01 = vmovl_s8(vget_low_s8(qhi));
        const int16x8_t hi23 = vmovl_s8(vget_high_s8(qhi));

        float *y = dst128 + blk * 32;
        vst1q_f32(y +  0, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo01)))));
        vst1q_f32(y +  4, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo01)))));
        vst1q_f32(y +  8, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo23)))));
        vst1q_f32(y + 12, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo23)))));
        vst1q_f32(y + 16, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi01)))));
        vst1q_f32(y + 20, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi01)))));
        vst1q_f32(y + 24, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi23)))));
        vst1q_f32(y + 28, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi23)))));
    }
#else
    for (int blk = 0; blk < 4; ++blk) {
        const uint8_t *b = raw72 + blk * 18;
        uint16_t dh;
        memcpy(&dh, b, 2);
        float d = fp16_bits_to_f32(dh);
        const uint8_t *qs = b + 2;
        float *y = dst128 + blk * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            y[j]      = d * (float)kIq4NlI8[q & 0x0Fu];
            y[j + 16] = d * (float)kIq4NlI8[q >> 4];
        }
    }
#endif
}

// 4-way set-associative quantized IQ4_NL cache entry (80 bytes/slot: 4B tag + 4B freq/lru + 72B row)
typedef struct {
    uint32_t row_id;   // 0xFFFFFFFF = empty
    uint32_t meta;     // [31:28] 4-bit saturating freq (0..15), [27:0] 28-bit LRU touch stamp
    uint8_t  data[72];
} EngramSlot;

typedef struct {
    MalmEngramPager *pager;
    int worker_id;
    uint8_t *scratch; // 16 KiB aligned, 8 KiB buffer for 4 KiB-aligned direct pread
} EngramWorkerArg;

typedef struct {
    uint32_t row_id;
    int      dst_off;
} EngramMissItem;

typedef struct {
    uint32_t row_id;
    int      start_idx;
    int      count;
} EngramUniqJob;

typedef struct {
    void    *shared_event;
    uint64_t signal_value;
} EngramSignalCtx;

struct MalmEngramPager {
    int fd;
    uint64_t data_offset;

    // 4-way set-associative cache (num_sets is power of 2)
    EngramSlot *slots;
    uint64_t num_sets;
    uint32_t clock_tick;
    uint32_t decay_shift;

    // 2-token sequence history for n-gram window
    int32_t prev_tok[2]; // prev_tok[0] = t_{i-2}, prev_tok[1] = t_{i-1}

    // Persistent worker pool (up to ENGRAM_THREADS; gracefully degrades down to 0/inline if pthread_create fails)
    int num_threads;
    pthread_t threads[ENGRAM_THREADS];
    EngramWorkerArg wargs[ENGRAM_THREADS];
    uint8_t *inline_scratch;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    int shutdown;

    // Current batch job (up to 256 * 16 = 4096 missed heads, deduplicated & LBA-sorted!)
    uint64_t job_gen;
    int miss_count;
    int uniq_count;
    EngramMissItem miss_items[ENGRAM_MAX_MISSES];
    EngramUniqJob  uniq_jobs[ENGRAM_MAX_MISSES];
    float *cur_dst;
    uint8_t uniq_raw[ENGRAM_MAX_MISSES][72];
    uint8_t uniq_ok[ENGRAM_MAX_MISSES];
    atomic_int remaining_workers;
    int active_workers;
    int job_complete;
    void (*on_done)(void *);
    void *on_done_ctx;
    EngramSignalCtx signal_ctx;

    _Atomic uint64_t hits;
    _Atomic uint64_t misses;
    _Atomic uint64_t io_errors;
};

static _Atomic uintptr_t g_sel_set_signaled_value = 0;

static void engram_signal_shared_event(void *event_ptr, uint64_t value) {
    if (!event_ptr) return;
#ifdef __APPLE__
    uintptr_t raw = atomic_load_explicit(&g_sel_set_signaled_value, memory_order_relaxed);
    SEL sel = (SEL)raw;
    if (!sel) {
        sel = sel_registerName("setSignaledValue:");
        atomic_store_explicit(&g_sel_set_signaled_value, (uintptr_t)sel, memory_order_relaxed);
    }
    typedef void (*SetSignaledValueFn)(id, SEL, uint64_t);
    ((SetSignaledValueFn)objc_msgSend)((id)event_ptr, sel, value);
#else
    (void)value;
#endif
}

static void engram_signal_ctx_cb(void *ctx) {
    const EngramSignalCtx *sc = (const EngramSignalCtx *)ctx;
    if (sc && sc->shared_event) {
        engram_signal_shared_event(sc->shared_event, sc->signal_value);
    }
}

static inline void engram_hash_ngram_rows(
    uint32_t token_id,
    int32_t pred1,
    int32_t pred2,
    uint32_t rows[ENGRAM_HEADS]
) {
    uint64_t ctx[3];
    ctx[0] = (uint64_t)token_id;
    int cut = 0;
    int32_t preds[2] = { pred1, pred2 };
    for (int s = 0; s < 2; ++s) {
        if (cut || preds[s] < 0 || (uint32_t)preds[s] == ENGRAM_PLE_EOS) {
            cut = 1;
        }
        ctx[s + 1] = cut ? (uint64_t)ENGRAM_PLE_EOS : (uint64_t)preds[s];
    }
    uint64_t mixed2 = (ctx[0] * kMultipliers[0]) ^ (ctx[1] * kMultipliers[1]);
    uint64_t mixed3 = mixed2 ^ (ctx[2] * kMultipliers[2]);
    for (int g = 0; g < 8; ++g) {
        rows[g]     = (uint32_t)((mixed2 % kHeadVocab[g])     + kHeadOffsets[g]);
        rows[8 + g] = (uint32_t)((mixed3 % kHeadVocab[8 + g]) + kHeadOffsets[8 + g]);
    }
}

static int cmp_miss_item(const void *a, const void *b) {
    uint32_t ra = ((const EngramMissItem *)a)->row_id;
    uint32_t rb = ((const EngramMissItem *)b)->row_id;
    return (ra > rb) - (ra < rb);
}

static inline uint64_t hash_row_set(uint32_t row_id, uint64_t mask) {
    uint64_t x = (uint64_t)row_id * 0x9E3779B97F4A7C15ULL;
    x ^= x >> 32;
    return x & mask;
}

static inline uint32_t slot_aged_freq(uint32_t meta, uint32_t now, uint32_t decay_shift, uint32_t *age_out) {
    uint32_t age = (now - (meta & ENGRAM_TOUCH_MASK)) & ENGRAM_TOUCH_MASK;
    if (age_out) *age_out = age;
    uint32_t shifts = age >> decay_shift;
    if (shifts >= 4u) return 0u;
    return (meta >> ENGRAM_FREQ_SHIFT) >> shifts;
}

static int cache_lookup(MalmEngramPager *p, uint32_t row_id, float *dst128) {
    if (!p->slots) return 0;
    uint64_t set = hash_row_set(row_id, p->num_sets - 1);
    EngramSlot *way = p->slots + set * 4;
    for (int w = 0; w < 4; ++w) {
        if (way[w].row_id == row_id) {
            uint32_t tick = ++p->clock_tick & ENGRAM_TOUCH_MASK;
            uint32_t freq = slot_aged_freq(way[w].meta, tick, p->decay_shift, NULL);
            if (freq < ENGRAM_FREQ_MAX) freq++;
            way[w].meta = (freq << ENGRAM_FREQ_SHIFT) | tick;
            dequant_iq4_nl_row(way[w].data, dst128);
            return 1;
        }
    }
    return 0;
}

static void cache_insert(MalmEngramPager *p, uint32_t row_id, const uint8_t *raw72) {
    if (!p->slots) return;
    uint64_t set = hash_row_set(row_id, p->num_sets - 1);
    EngramSlot *way = p->slots + set * 4;
    uint32_t tick = ++p->clock_tick & ENGRAM_TOUCH_MASK;
    int victim = 0;
    uint32_t best_freq = ENGRAM_FREQ_MAX + 1u;
    uint32_t best_age  = 0u;
    uint32_t init_freq = 0u;
    for (int w = 0; w < 4; ++w) {
        if (way[w].row_id == row_id) {
            victim = w;
            init_freq = slot_aged_freq(way[w].meta, tick, p->decay_shift, NULL);
            if (init_freq < ENGRAM_FREQ_MAX) init_freq++;
            break;
        }
        if (way[w].row_id == ENGRAM_EMPTY_ROW) {
            victim = w;
            init_freq = 0u;
            break;
        }
        uint32_t age = 0u;
        uint32_t eff_freq = slot_aged_freq(way[w].meta, tick, p->decay_shift, &age);
        if (eff_freq < best_freq || (eff_freq == best_freq && age >= best_age)) {
            best_freq = eff_freq;
            best_age  = age;
            victim    = w;
        }
    }
    way[victim].row_id = row_id;
    way[victim].meta   = (init_freq << ENGRAM_FREQ_SHIFT) | tick;
    memcpy(way[victim].data, raw72, 72);
}

static ssize_t engram_pread_all_upto(int fd, void *dst, size_t req_len, off_t file_off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < req_len) {
        ssize_t n = pread(fd, p + done, req_len - done, file_off + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (ssize_t)done;
}

static int read_row_direct(int fd, uint64_t data_offset, uint32_t row_id, uint8_t *scratch, uint8_t *dst72) {
    uint64_t byte_off = data_offset + (uint64_t)row_id * ENGRAM_ROW_BYTES;
    _Alignas(4096) uint8_t stack_buf[8192];
    uint8_t *buf = scratch ? scratch : stack_buf;
    uint64_t aligned = byte_off & ~4095ULL;
    uint64_t lead = byte_off - aligned;
    size_t read_len = (lead + ENGRAM_ROW_BYTES <= 4096ULL) ? 4096ULL : 8192ULL;
    ssize_t n = engram_pread_all_upto(fd, buf, read_len, (off_t)aligned);
    if (n >= (ssize_t)(lead + ENGRAM_ROW_BYTES)) {
        memcpy(dst72, buf + lead, ENGRAM_ROW_BYTES);
        return 1;
    }
    memset(dst72, 0, ENGRAM_ROW_BYTES);
    return 0;
}

static void engram_process_worker_slice(MalmEngramPager *p, int worker_id, int nworkers, uint8_t *scratch) {
    int ucount = p->uniq_count;
    // Contiguous LBA range per worker for NVMe locality + 64 KiB coalesced pread runs!
    int start = (ucount * worker_id) / nworkers;
    int end   = (ucount * (worker_id + 1)) / nworkers;
    for (int u = start; u < end; ) {
        if (scratch && (u + 1 < end)) {
            uint64_t off0 = p->data_offset + (uint64_t)p->uniq_jobs[u].row_id * ENGRAM_ROW_BYTES;
            uint64_t a_start = off0 & ~4095ULL;
            uint64_t a_end   = (off0 + ENGRAM_ROW_BYTES + 4095ULL) & ~4095ULL;
            int run_end = u + 1;
            while (run_end < end) {
                uint64_t noff = p->data_offset + (uint64_t)p->uniq_jobs[run_end].row_id * ENGRAM_ROW_BYTES;
                uint64_t n_end = (noff + ENGRAM_ROW_BYTES + 4095ULL) & ~4095ULL;
                // Coalesce if gap <= 16 KiB and total aligned run <= 64 KiB
                if (noff <= a_end + 16384ULL && (n_end - a_start) <= ENGRAM_RUN_SCRATCH) {
                    if (n_end > a_end) a_end = n_end;
                    run_end++;
                } else {
                    break;
                }
            }
            if (run_end > u + 1) {
                size_t read_len = (size_t)(a_end - a_start);
                ssize_t nr = engram_pread_all_upto(p->fd, scratch, read_len, (off_t)a_start);
                for (int r = u; r < run_end; ++r) {
                    EngramUniqJob job = p->uniq_jobs[r];
                    uint64_t roff = p->data_offset + (uint64_t)job.row_id * ENGRAM_ROW_BYTES;
                    uint64_t rel = roff - a_start;
                    if (nr >= (ssize_t)(rel + ENGRAM_ROW_BYTES)) {
                        memcpy(p->uniq_raw[r], scratch + rel, ENGRAM_ROW_BYTES);
                        p->uniq_ok[r] = 1u;
                    } else {
                        memset(p->uniq_raw[r], 0, ENGRAM_ROW_BYTES);
                        p->uniq_ok[r] = 0u;
                        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
                    }
                    float *first_dst = p->cur_dst + p->miss_items[job.start_idx].dst_off;
                    dequant_iq4_nl_row(p->uniq_raw[r], first_dst);
                    for (int k = 1; k < job.count; ++k) {
                        memcpy(p->cur_dst + p->miss_items[job.start_idx + k].dst_off, first_dst, 128 * sizeof(float));
                    }
                }
                u = run_end;
                continue;
            }
        }
        EngramUniqJob job = p->uniq_jobs[u];
        int ok = read_row_direct(p->fd, p->data_offset, job.row_id, scratch, p->uniq_raw[u]);
        p->uniq_ok[u] = (uint8_t)ok;
        if (!ok) {
            atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        }
        float *first_dst = p->cur_dst + p->miss_items[job.start_idx].dst_off;
        dequant_iq4_nl_row(p->uniq_raw[u], first_dst);
        for (int k = 1; k < job.count; ++k) {
            memcpy(p->cur_dst + p->miss_items[job.start_idx + k].dst_off, first_dst, 128 * sizeof(float));
        }
        u++;
    }
}

static void *engram_worker_fn(void *arg) {
    EngramWorkerArg *wa = (EngramWorkerArg *)arg;
    MalmEngramPager *p = wa->pager;
    uint64_t seen_gen = 0;

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->job_gen == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->job_gen;
        int ucount = p->uniq_count;
        int nworkers = p->active_workers;
        pthread_mutex_unlock(&p->mu);

        if (wa->worker_id < nworkers) {
            engram_process_worker_slice(p, wa->worker_id, nworkers, wa->scratch);

            if (atomic_fetch_sub_explicit(&p->remaining_workers, 1, memory_order_acq_rel) == 1) {
                // Signal GPU MTLSharedEvent BEFORE cache_insert so Layer 1 compute overlaps LFU-LRU cache updates!
                if (p->on_done) {
                    p->on_done(p->on_done_ctx);
                }
                for (int u = 0; u < ucount; ++u) {
                    if (p->uniq_ok[u]) {
                        cache_insert(p, p->uniq_jobs[u].row_id, p->uniq_raw[u]);
                    }
                }
                pthread_mutex_lock(&p->mu);
                p->job_complete = 1;
                pthread_cond_signal(&p->cv_done);
                pthread_mutex_unlock(&p->mu);
            }
        }
    }
    return NULL;
}

MalmEngramPager *malm_engram_create(const char *shard2_path, uint64_t data_offset, uint64_t cache_bytes) {
    int fd = open(shard2_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "malm_engram: failed to open %s\n", shard2_path);
        return NULL;
    }
    (void)fcntl(fd, F_NOCACHE, 1);
#ifdef F_GLOBAL_NOCACHE
    (void)fcntl(fd, F_GLOBAL_NOCACHE, 1);
#endif
    (void)fcntl(fd, F_RDAHEAD, 0);

    MalmEngramPager *p = (MalmEngramPager *)calloc(1, sizeof(MalmEngramPager));
    if (!p) { close(fd); return NULL; }
    p->fd = fd;
    p->data_offset = data_offset;
    p->prev_tok[0] = -1;
    p->prev_tok[1] = -1;
    p->job_complete = 1;

    // Power-of-2 number of 4-way sets
    if (cache_bytes >= 320 * 1024) {
        uint64_t max_sets = cache_bytes / (4ULL * sizeof(EngramSlot));
        uint64_t sets = 1;
        while ((sets << 1) <= max_sets) sets <<= 1;
        p->slots = (EngramSlot *)malloc((size_t)(sets * 4ULL * sizeof(EngramSlot)));
        if (p->slots) {
            p->num_sets = sets;
            uint64_t half_life = sets * 16ULL;
            if (half_life < 524288ULL) half_life = 524288ULL; // >= 32K tokens so 18K prefill scan never ages hot items
            uint32_t shift = 0u;
            while (shift < 25u && (1ULL << shift) < half_life) shift++;
            p->decay_shift = shift;
            for (uint64_t i = 0; i < sets * 4ULL; ++i) {
                p->slots[i].row_id = ENGRAM_EMPTY_ROW;
                p->slots[i].meta = 0u;
            }
        }
    }

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
#ifdef __APPLE__
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    int target_threads = ENGRAM_THREADS;
    const char *env_thr = getenv("MALM_ENGRAM_THREADS");
    if (env_thr && env_thr[0] != '\0') {
        char *endp = NULL;
        long v = strtol(env_thr, &endp, 10);
        if (endp != env_thr && v >= 0) {
            if (v > ENGRAM_THREADS) v = ENGRAM_THREADS;
            target_threads = (int)v;
        }
    }

    p->num_threads = 0;
    for (int i = 0; i < target_threads; ++i) {
        int wid = p->num_threads;
        p->wargs[wid].pager = p;
        p->wargs[wid].worker_id = wid;
        if (posix_memalign((void **)&p->wargs[wid].scratch, 16384, ENGRAM_RUN_SCRATCH) != 0) {
            p->wargs[wid].scratch = NULL;
            fprintf(stderr, "malm_engram: scratch alloc failed for worker %d; running with %d worker(s)\n",
                    wid, p->num_threads);
            break;
        }
        int rc = pthread_create(&p->threads[wid], &attr, engram_worker_fn, &p->wargs[wid]);
        if (rc != 0) {
            fprintf(stderr, "malm_engram: pthread_create failed for worker %d (err=%d); running with %d worker(s)\n",
                    wid, rc, p->num_threads);
            free(p->wargs[wid].scratch);
            p->wargs[wid].scratch = NULL;
            break;
        }
        p->num_threads++;
    }
    pthread_attr_destroy(&attr);
    if (p->num_threads == 0) {
        if (posix_memalign((void **)&p->inline_scratch, 16384, ENGRAM_RUN_SCRATCH) != 0) {
            p->inline_scratch = NULL;
        }
    }
    return p;
}

void malm_engram_destroy(MalmEngramPager *p) {
    if (!p) return;
    malm_engram_wait(p);
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->num_threads; ++i) {
        pthread_join(p->threads[i], NULL);
        free(p->wargs[i].scratch);
    }
    free(p->inline_scratch);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    free(p->slots);
    close(p->fd);
    free(p);
}

void malm_engram_reset(MalmEngramPager *p) {
    if (!p) return;
    malm_engram_wait(p);
    p->prev_tok[0] = -1;
    p->prev_tok[1] = -1;
}

void malm_engram_wait(MalmEngramPager *p) {
    if (!p) return;
    pthread_mutex_lock(&p->mu);
    while (!p->job_complete) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

void malm_engram_save_state(MalmEngramPager *p, int32_t prev_out[2]) {
    if (!p || !prev_out) return;
    malm_engram_wait(p);
    prev_out[0] = p->prev_tok[0];
    prev_out[1] = p->prev_tok[1];
}

void malm_engram_restore_state(MalmEngramPager *p, const int32_t prev_in[2]) {
    if (!p || !prev_in) return;
    malm_engram_wait(p);
    p->prev_tok[0] = prev_in[0];
    p->prev_tok[1] = prev_in[1];
}

static void engram_dispatch_misses(
    MalmEngramPager *p,
    int mcount,
    float * __restrict dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
) {
    if (mcount == 0) {
        if (on_done) on_done(on_done_ctx);
        return;
    }

    // Sort by row_id (ascending NVMe file offset) & deduplicate identical misses within the batch!
    if (mcount > 1) {
        qsort(p->miss_items, (size_t)mcount, sizeof(EngramMissItem), cmp_miss_item);
    }
    int ucount = 0;
    for (int i = 0; i < mcount; ) {
        uint32_t r = p->miss_items[i].row_id;
        int j = i + 1;
        while (j < mcount && p->miss_items[j].row_id == r) j++;
        p->uniq_jobs[ucount].row_id    = r;
        p->uniq_jobs[ucount].start_idx = i;
        p->uniq_jobs[ucount].count     = j - i;
        ucount++;
        i = j;
    }

    if (p->num_threads <= 0) {
        p->miss_count = mcount;
        p->uniq_count = ucount;
        p->cur_dst = dst_f32;
        engram_process_worker_slice(p, 0, 1, p->inline_scratch);
        if (on_done) on_done(on_done_ctx);
        for (int u = 0; u < ucount; ++u) {
            if (p->uniq_ok[u]) {
                cache_insert(p, p->uniq_jobs[u].row_id, p->uniq_raw[u]);
            }
        }
        return;
    }

    int nworkers = (ucount < p->num_threads) ? ucount : p->num_threads;

    pthread_mutex_lock(&p->mu);
    p->miss_count = mcount;
    p->uniq_count = ucount;
    p->active_workers = nworkers;
    p->cur_dst = dst_f32;
    p->on_done = on_done;
    p->on_done_ctx = on_done_ctx;
    atomic_store_explicit(&p->remaining_workers, nworkers, memory_order_release);
    p->job_complete = 0;
    p->job_gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
}

void malm_engram_fetch_batch_async(
    MalmEngramPager *p,
    const uint32_t *token_ids,
    uint32_t count,
    float * __restrict dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
) {
    if (!p) {
        if (on_done) on_done(on_done_ctx);
        return;
    }
    malm_engram_wait(p);
    if (count == 0) {
        if (on_done) on_done(on_done_ctx);
        return;
    }
    if (!token_ids || !dst_f32) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        if (on_done) on_done(on_done_ctx);
        return;
    }
    if (count > ENGRAM_MAX_BATCH) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        count = ENGRAM_MAX_BATCH;
    }

    int mcount = 0;
    for (uint32_t t = 0; t < count; ++t) {
        uint32_t token_id = token_ids[t];
        uint32_t rows[ENGRAM_HEADS];
        engram_hash_ngram_rows(token_id, p->prev_tok[1], p->prev_tok[0], rows);
        p->prev_tok[0] = p->prev_tok[1];
        p->prev_tok[1] = (int32_t)token_id;

        int base_off = (int)(t * 2048u);
        for (int h = 0; h < ENGRAM_HEADS; ++h) {
            if (cache_lookup(p, rows[h], dst_f32 + base_off + h * 128)) {
                atomic_fetch_add_explicit(&p->hits, 1ULL, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&p->misses, 1ULL, memory_order_relaxed);
                p->miss_items[mcount].row_id  = rows[h];
                p->miss_items[mcount].dst_off = base_off + h * 128;
                mcount++;
            }
        }
    }

    engram_dispatch_misses(p, mcount, dst_f32, on_done, on_done_ctx);
}

void malm_engram_fetch_async(
    MalmEngramPager *p,
    uint32_t token_id,
    float *dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
) {
    malm_engram_fetch_batch_async(p, &token_id, 1u, dst_f32, on_done, on_done_ctx);
}

void malm_engram_fetch_tree_async(
    MalmEngramPager *p,
    const uint32_t *token_ids,
    const int32_t *parent,
    uint32_t count,
    float * __restrict dst_f32,
    void (*on_done)(void *),
    void *on_done_ctx
) {
    if (!p) {
        if (on_done) on_done(on_done_ctx);
        return;
    }
    malm_engram_wait(p);
    if (count == 0) {
        if (on_done) on_done(on_done_ctx);
        return;
    }
    if (!token_ids || !parent || !dst_f32) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        if (on_done) on_done(on_done_ctx);
        return;
    }
    if (count > ENGRAM_MAX_BATCH) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        count = ENGRAM_MAX_BATCH;
    }

    int32_t hist0 = p->prev_tok[0];
    int32_t hist1 = p->prev_tok[1];

    int mcount = 0;
    for (uint32_t t = 0; t < count; ++t) {
        uint32_t token_id = token_ids[t];
        int32_t p1_idx = parent[t];
        int32_t preds[2];
        if (p1_idx < 0) {
            preds[0] = hist1;
            preds[1] = hist0;
        } else if (p1_idx >= (int32_t)t) {
            atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
            preds[0] = hist1;
            preds[1] = hist0;
        } else {
            preds[0] = (int32_t)token_ids[p1_idx];
            int32_t p2_idx = parent[p1_idx];
            if (p2_idx < 0) {
                preds[1] = hist1;
            } else if (p2_idx >= p1_idx) {
                atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
                preds[1] = hist1;
            } else {
                preds[1] = (int32_t)token_ids[p2_idx];
            }
        }

        uint32_t rows[ENGRAM_HEADS];
        engram_hash_ngram_rows(token_id, preds[0], preds[1], rows);

        int base_off = (int)(t * 2048u);
        for (int h = 0; h < ENGRAM_HEADS; ++h) {
            if (cache_lookup(p, rows[h], dst_f32 + base_off + h * 128)) {
                atomic_fetch_add_explicit(&p->hits, 1ULL, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&p->misses, 1ULL, memory_order_relaxed);
                p->miss_items[mcount].row_id  = rows[h];
                p->miss_items[mcount].dst_off = base_off + h * 128;
                mcount++;
            }
        }
    }

    engram_dispatch_misses(p, mcount, dst_f32, on_done, on_done_ctx);
}

void malm_engram_fetch_multislot_async(
    MalmEngramPager *p,
    uint32_t n_slots,
    const uint32_t *slot_row0,
    const uint32_t *slot_cnt,
    int32_t (*slot_prev)[2],
    const uint32_t *tokens,
    uint32_t B,
    uint32_t update_prev,
    float * __restrict out_ple_batch,
    void *shared_event,
    uint64_t signal_value
) {
    if (!p) {
        if (shared_event) engram_signal_shared_event(shared_event, signal_value);
        return;
    }
    malm_engram_wait(p);
    if (B == 0u || n_slots == 0u) {
        if (shared_event) engram_signal_shared_event(shared_event, signal_value);
        return;
    }
    if (!slot_row0 || !slot_cnt || !slot_prev || !tokens || !out_ple_batch) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        if (shared_event) engram_signal_shared_event(shared_event, signal_value);
        return;
    }
    if (B > ENGRAM_MAX_BATCH) {
        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
        B = ENGRAM_MAX_BATCH;
    }

    int mcount = 0;
    for (uint32_t s = 0u; s < n_slots; ++s) {
        uint32_t row0 = slot_row0[s];
        uint32_t cnt  = slot_cnt[s];
        if (cnt == 0u) continue;
        if (row0 >= B) {
            atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
            continue;
        }
        if (cnt > B - row0) {
            atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
            cnt = B - row0;
        }

        int32_t cur_prev[2] = { slot_prev[s][0], slot_prev[s][1] };
        for (uint32_t k = 0u; k < cnt; ++k) {
            uint32_t row = row0 + k;
            uint32_t token_id = tokens[row];
            uint32_t rows[ENGRAM_HEADS];
            engram_hash_ngram_rows(token_id, cur_prev[1], cur_prev[0], rows);
            cur_prev[0] = cur_prev[1];
            cur_prev[1] = (int32_t)token_id;

            int base_off = (int)(row * 2048u);
            for (int h = 0; h < ENGRAM_HEADS; ++h) {
                if (cache_lookup(p, rows[h], out_ple_batch + base_off + h * 128)) {
                    atomic_fetch_add_explicit(&p->hits, 1ULL, memory_order_relaxed);
                } else {
                    atomic_fetch_add_explicit(&p->misses, 1ULL, memory_order_relaxed);
                    if (mcount < ENGRAM_MAX_MISSES) {
                        p->miss_items[mcount].row_id  = rows[h];
                        p->miss_items[mcount].dst_off = base_off + h * 128;
                        mcount++;
                    } else {
                        atomic_fetch_add_explicit(&p->io_errors, 1ULL, memory_order_release);
                    }
                }
            }
        }
        if (update_prev) {
            slot_prev[s][0] = cur_prev[0];
            slot_prev[s][1] = cur_prev[1];
        }
    }

    void (*cb)(void *) = NULL;
    void *cb_ctx = NULL;
    if (shared_event) {
        p->signal_ctx.shared_event = shared_event;
        p->signal_ctx.signal_value = signal_value;
        cb     = engram_signal_ctx_cb;
        cb_ctx = &p->signal_ctx;
    }
    engram_dispatch_misses(p, mcount, out_ple_batch, cb, cb_ctx);
}

void malm_engram_stats(MalmEngramPager *p, uint64_t *hits_out, uint64_t *misses_out) {
    if (!p) {
        if (hits_out) *hits_out = 0;
        if (misses_out) *misses_out = 0;
        return;
    }
    if (hits_out) *hits_out = atomic_load_explicit(&p->hits, memory_order_relaxed);
    if (misses_out) *misses_out = atomic_load_explicit(&p->misses, memory_order_relaxed);
}

uint64_t malm_engram_io_errors(MalmEngramPager *p) {
    if (!p) return 0ULL;
    return atomic_load_explicit(&p->io_errors, memory_order_acquire);
}
