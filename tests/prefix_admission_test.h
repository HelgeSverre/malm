#pragma once

// CPU-backed stand-in: prefix admission restores shared-memory state without
// needing a GPU command queue, so this regression also runs on headless CI.
@interface PrefixStateBuffer : NSObject
@property NSUInteger length;
@property void *contents;
@end
@implementation PrefixStateBuffer
- (void)dealloc { free(_contents); }
@end

static MalmPrefixSnapshot prefix_admission_snapshot(const MalmDiskCacheCompat *c, uint32_t len, uint8_t marker) {
    MalmPrefixSnapshot s = {0};
    s.len = len;
    s.cap = malm_dc_round_cap(len);
    s.tokens = calloc(s.cap, sizeof(uint32_t));
    assert(s.tokens);
    for (uint32_t i = 0; i < len; ++i) s.tokens[i] = 1000u + i;
    s.gdn_S = calloc(1, malm_dc_gdn_s_bytes(c));
    s.gdn_cstate = calloc(1, malm_dc_gdn_cstate_bytes(c));
    s.ple_hist = calloc(1, MALM_DC_PLE_HIST_BYTES);
    s.mtp_h_pending = calloc(1, MALM_DC_MTP_HPEND_BYTES);
    assert(s.gdn_S && s.gdn_cstate && s.ple_hist && s.mtp_h_pending);
    ((uint8_t *)s.gdn_S)[0] = marker;
    for (uint32_t l = 0; l < c->n_qsa_layers; ++l) {
        s.K_cache[l] = calloc(s.cap, 512);
        s.V_cache[l] = calloc(s.cap, 512);
        s.K_scales[l] = calloc(s.cap, 32);
        s.V_scales[l] = calloc(s.cap, 32);
        assert(s.K_cache[l] && s.V_cache[l] && s.K_scales[l] && s.V_scales[l]);
    }
    s.idx_k_raw = calloc(1, MALM_DC_IDX_RAW_TOTAL_BYTES);
    assert(s.idx_k_raw);
    for (uint32_t l = 0; l < 11; ++l) {
        s.idx_k_pool[l] = calloc(s.cap >> 2, 256);
        assert(s.idx_k_pool[l]);
    }
    s.bytes_used = malm_prefix_snapshot_bytes_for_cap(c, s.cap, 0, 0);
    return s;
}

static void test_rejected_prefix_import(uint32_t disk_len, uint32_t ram_len, uint32_t protected_len) {
    char dir[] = "/tmp/malm-prefix-admission-XXXXXX";
    assert(mkdtemp(dir));
    MalmDiskCacheCompat compat = {0};
    compat.model_fingerprint = 0xAD1117;
    compat.ctx_cap = 65536;
    compat.kv_q8 = compat.gdn_bf16 = compat.has_indexer = 1;
    compat.n_qsa_layers = 10;
    compat.n_gdn_layers = 30;
    MalmDiskCacheInitOpts opts = {0};
    opts.dir_path = dir;
    opts.has_max_bytes = 1;
    opts.max_bytes = 1024ULL * 1024ULL * 1024ULL;
    MalmQwen4Engine *e = [MalmQwen4Engine new];
    assert(malm_disk_cache_init(&e->disk_cache, &compat, &opts) == MALM_DISK_CACHE_OK);
    MalmPrefixSnapshot disk = prefix_admission_snapshot(&compat, disk_len, 0xD2);
    if (!protected_len) assert(disk.bytes_used > malm_prefix_max_bytes_limit());
    else assert(disk.bytes_used <= malm_prefix_max_bytes_limit());
    assert(malm_disk_cache_save(e->disk_cache, &disk) == MALM_DISK_CACHE_OK);
    size_t disk_bytes = disk.bytes_used;
    malm_prefix_snapshot_free(&disk);

    e->prefix_slots[0] = prefix_admission_snapshot(&compat, ram_len, 0xA5);
    e->prefix_cache_bytes = e->prefix_slots[0].bytes_used;
    e->ms_active = e->is_resident = e->has_indexer = 1;
    e->max_ctx = 65536;
    malm_pkv_init(&e->ms_pool, 256);
    uint32_t sid;
    assert(malm_pkv_slot_acquire(&e->ms_pool, &sid) && sid == 0u);
    e->ms_slots[sid].active = 1;
    e->ms_slots[sid].tokens = calloc(e->max_ctx, sizeof(uint32_t));
    assert(e->ms_slots[sid].tokens);

    if (protected_len) {
        e->prefix_slots[1] = prefix_admission_snapshot(&compat, protected_len, 0xB6);
        e->prefix_cache_bytes += e->prefix_slots[1].bytes_used;
        assert(e->prefix_cache_bytes <= malm_prefix_max_bytes_limit());
        assert(disk_bytes + e->prefix_slots[1].bytes_used > malm_prefix_max_bytes_limit());
        uint32_t sibling;
        assert(malm_pkv_slot_acquire(&e->ms_pool, &sibling) && sibling == 1u);
        MalmPageCopyOp copy;
        uint32_t has_copy;
        assert(malm_pkv_slot_ensure_writable(&e->ms_pool, sibling, 0, protected_len, &copy, &has_copy));
        e->ms_pool.slot_len[sibling] = protected_len;
        e->ms_slots[sibling].active = 1;
        e->ms_slots[sibling].len = protected_len;
        e->ms_slots[sibling].tokens = calloc(e->max_ctx, sizeof(uint32_t));
        assert(e->ms_slots[sibling].tokens);
        memcpy(e->ms_slots[sibling].tokens, e->prefix_slots[1].tokens, protected_len * sizeof(uint32_t));
    }

    PrefixStateBuffer *state = [PrefixStateBuffer new];
    state.length = ms_gdn_s_slot_bytes();
    state.contents = calloc(1, state.length);
    assert(state.contents);
    ((uint8_t *)state.contents)[0] = 0xE7;
    e->b_ms_gdn_S = (id<MTLBuffer>)state;
    uint32_t *query = calloc(disk_len + 1u, sizeof(uint32_t));
    assert(query);
    for (uint32_t i = 0; i <= disk_len; ++i) query[i] = 1000u + i;
    uint32_t matched = 0, source = 0;
    assert(malm_qwen4_slot_prepare_prefix((uintptr_t)(__bridge void *)e, sid, query, disk_len + 1u, 0, &matched, &source));
    assert(matched == ram_len && source == 1u);
    assert(e->prefix_slots[0].len == ram_len);
    assert(e->ms_slots[sid].len == ram_len && e->ms_pool.slot_len[sid] == ram_len);
    assert(((uint8_t *)state.contents)[0] == 0xA5);
    assert(e->prefix_cache_bytes <= malm_prefix_max_bytes_limit());

    free(query);
    ms_force_reset_all(e);
    malm_disk_cache_flush(e->disk_cache);
    malm_disk_cache_clear(e->disk_cache, NULL, NULL);
    malm_disk_cache_free(e->disk_cache);
    e->disk_cache = NULL;
    for (uint32_t i = 0; i < MALM_PREFIX_SLOTS; ++i) malm_prefix_snapshot_free(&e->prefix_slots[i]);
    assert(rmdir(dir) == 0);
}

static void test_prefix_admission(void) {
    @autoreleasepool {
        const char *original = getenv("MALM_CACHE_MAX_MB");
        char *saved = original ? strdup(original) : NULL;
        assert(!original || saved);
        setenv("MALM_CACHE_MAX_MB", "256", 1);
        test_rejected_prefix_import(24576u, 64u, 0u);
        test_rejected_prefix_import(16384u, 8192u, 4096u);
        if (saved) { setenv("MALM_CACHE_MAX_MB", saved, 1); free(saved); }
        else unsetenv("MALM_CACHE_MAX_MB");
        puts("Prefix admission preserves fallback state for oversized and protected-budget disk imports: ok");
    }
}
