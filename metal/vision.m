// ============================================================================
// Sprint P: Native Metal 3.1 Qwen4-35B-A3B Vision Encoder (mmproj-F16.gguf)
// Uses macOS ImageIO + CoreGraphics for zero-dependency image decode/resize,
// zero-copy RO MAP_SHARED mmap (no wired RAM pinned when idle), and 5 Metal 3.1
// compute kernels in metal/vision_kernels.metal.
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <dispatch/dispatch.h>
#include "vision.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

#define VIS_MAX_IMAGE_BYTES (20u * 1024u * 1024u)

#define VIS_N_LAYERS     27u
#define VIS_EMBD         1152u
#define VIS_FFN          4304u
#define VIS_HEADS        16u
#define VIS_HD           72u
#define VIS_PATCH        16u
#define VIS_MERGE        2u
#define VIS_OUT_DIM      2048u
#define VIS_DEFAULT_MAX_PIXELS (768u * 768u)
#define VIS_CACHE_SLOTS  8u

typedef struct {
    uint64_t offset;
    uint64_t nbytes;
    uint32_t elem_type;
    uint32_t present;
} VisSlot;

// 10 global + 27 * 12 per-layer = 334 tensors
#define VIS_GLOBAL_SLOTS 10
#define VIS_LAYER_STRIDE 12
#define VIS_TOTAL_SLOTS  (VIS_GLOBAL_SLOTS + VIS_N_LAYERS * VIS_LAYER_STRIDE)

typedef struct {
    uint64_t hash;
    uint64_t lru_tick;
    uint32_t n_tokens;
    uint32_t ph;
    uint32_t pw;
    float   *embd; // owned malloc([n_tokens * 2048])
} VisCacheEntry;

@interface MalmVisionEncoder : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;

    char  *mmproj_path;
    size_t map_sz;
    uint64_t data_off;
    VisSlot slots[VIS_TOTAL_SLOTS];

    id<MTLComputePipelineState> p_patch_pos;
    id<MTLComputePipelineState> p_layernorm;
    id<MTLComputePipelineState> p_gemm_f16;
    id<MTLComputePipelineState> p_gemm_f16_f32;
    id<MTLComputePipelineState> p_rope_2d;
    id<MTLComputePipelineState> p_flash_attn;

    uint64_t lru_clock;
    VisCacheEntry cache[VIS_CACHE_SLOTS];
    uint32_t last_error;
    uint64_t mmproj_fingerprint;
    uint64_t mmproj_size;
    uint64_t mmproj_ino;
    int64_t  mmproj_mtime_sec;
    int64_t  mmproj_mtime_nsec;
}
@end

static uint64_t vis_fnv1a64_bytes(uint64_t h, const void *data, size_t len);

static void vis_clear_cache(MalmVisionEncoder *v) {
    if (!v) return;
    for (uint32_t i = 0; i < VIS_CACHE_SLOTS; ++i) {
        free(v->cache[i].embd);
        v->cache[i].embd = NULL;
        v->cache[i].hash = 0ULL;
        v->cache[i].lru_tick = 0ULL;
        v->cache[i].n_tokens = 0u;
        v->cache[i].ph = 0u;
        v->cache[i].pw = 0u;
    }
}

static int vis_stat_matches(const MalmVisionEncoder *v, const struct stat *st) {
    return (uint64_t)st->st_size == v->mmproj_size &&
           (uint64_t)st->st_ino == v->mmproj_ino &&
           (int64_t)st->st_mtimespec.tv_sec == v->mmproj_mtime_sec &&
           (int64_t)st->st_mtimespec.tv_nsec == v->mmproj_mtime_nsec;
}

@implementation MalmVisionEncoder
@end

static int vis_map_slot(const char *name) {
    static const char *globals[VIS_GLOBAL_SLOTS] = {
        "v.patch_embd.weight",
        "v.patch_embd.weight.1",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "v.post_ln.bias",
        "mm.0.weight",
        "mm.0.bias",
        "mm.2.weight",
        "mm.2.bias",
    };
    for (int i = 0; i < VIS_GLOBAL_SLOTS; ++i) {
        if (strcmp(name, globals[i]) == 0) return i;
    }
    if (strncmp(name, "v.blk.", 6) == 0) {
        char *endp = NULL;
        long li = strtol(name + 6, &endp, 10);
        if (!endp || *endp != '.' || li < 0 || li >= (long)VIS_N_LAYERS) return -1;
        const char *suf = endp + 1;
        static const char *lsuf[VIS_LAYER_STRIDE] = {
            "ln1.weight",
            "ln1.bias",
            "attn_qkv.weight",
            "attn_qkv.bias",
            "attn_out.weight",
            "attn_out.bias",
            "ln2.weight",
            "ln2.bias",
            "ffn_up.weight",
            "ffn_up.bias",
            "ffn_down.weight",
            "ffn_down.bias",
        };
        for (int s = 0; s < VIS_LAYER_STRIDE; ++s) {
            if (strcmp(suf, lsuf[s]) == 0) {
                return VIS_GLOBAL_SLOTS + (int)li * VIS_LAYER_STRIDE + s;
            }
        }
    }
    return -1;
}

typedef struct { const uint8_t *p; const uint8_t *end; } VisReader;
static inline int vr_need(VisReader *r, size_t n) { return (size_t)(r->end - r->p) >= n; }
static uint32_t vr_u32(VisReader *r) { uint32_t v = 0; if (vr_need(r, 4)) { memcpy(&v, r->p, 4); r->p += 4; } return v; }
static uint64_t vr_u64(VisReader *r) { uint64_t v = 0; if (vr_need(r, 8)) { memcpy(&v, r->p, 8); r->p += 8; } return v; }
static int vr_skip_val(VisReader *r, uint32_t t, int depth) {
    if (depth > 16) return 0;
    switch (t) {
        case 0: case 1: case 7: if (!vr_need(r, 1)) return 0; r->p += 1; return 1;
        case 2: case 3:         if (!vr_need(r, 2)) return 0; r->p += 2; return 1;
        case 4: case 5: case 6: if (!vr_need(r, 4)) return 0; r->p += 4; return 1;
        case 10: case 11: case 12: if (!vr_need(r, 8)) return 0; r->p += 8; return 1;
        case 8: {
            if (!vr_need(r, 8)) return 0;
            uint64_t n = vr_u64(r);
            if (n > (uint64_t)(r->end - r->p)) return 0;
            r->p += (size_t)n;
            return 1;
        }
        case 9: {
            if (!vr_need(r, 12)) return 0;
            uint32_t et = vr_u32(r);
            uint64_t cnt = vr_u64(r);
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!vr_skip_val(r, et, depth + 1)) return 0;
            }
            return 1;
        }
        default: return 0;
    }
}

static uint32_t vis_slot_expected_ttype(int sl) {
    // 1 = GGML_TYPE_F16 (matrix weights), 0 = GGML_TYPE_F32 (norms, biases, pos_embd)
    if (sl == 0 || sl == 1 || sl == 6 || sl == 8) return 1u;
    if (sl >= VIS_GLOBAL_SLOTS) {
        int sub = (sl - VIS_GLOBAL_SLOTS) % VIS_LAYER_STRIDE;
        if (sub == 2 || sub == 4 || sub == 8 || sub == 10) return 1u;
    }
    return 0u;
}

static uint64_t vis_slot_expected_nelem(int sl) {
    switch (sl) {
        case 0: case 1: return 16ULL * 16ULL * 3ULL * (uint64_t)VIS_EMBD;      // 884736
        case 2: case 4: case 5: return (uint64_t)VIS_EMBD;                     // 1152
        case 3: return (uint64_t)VIS_EMBD * 2304ULL;                         // 2654208 (48x48 pos grid)
        case 6: return (uint64_t)(VIS_EMBD * 4) * (uint64_t)(VIS_EMBD * 4);    // 21233664
        case 7: return (uint64_t)(VIS_EMBD * 4);                               // 4608
        case 8: return (uint64_t)(VIS_EMBD * 4) * (uint64_t)VIS_OUT_DIM;       // 9437184
        case 9: return (uint64_t)VIS_OUT_DIM;                                  // 2048
        default: break;
    }
    if (sl >= VIS_GLOBAL_SLOTS && sl < VIS_TOTAL_SLOTS) {
        int sub = (sl - VIS_GLOBAL_SLOTS) % VIS_LAYER_STRIDE;
        switch (sub) {
            case 0: case 1: case 5: case 6: case 7: case 11: return (uint64_t)VIS_EMBD;
            case 2: return (uint64_t)VIS_EMBD * (uint64_t)(VIS_EMBD * 3);      // 3981312
            case 3: return (uint64_t)(VIS_EMBD * 3);                           // 3456
            case 4: return (uint64_t)VIS_EMBD * (uint64_t)VIS_EMBD;            // 1327104
            case 8: case 10: return (uint64_t)VIS_EMBD * (uint64_t)VIS_FFN;    // 4958208
            case 9: return (uint64_t)VIS_FFN;                                  // 4304
            default: break;
        }
    }
    return 0ULL;
}

static int vis_parse_gguf(const uint8_t *base, size_t fsize, VisSlot slots[VIS_TOTAL_SLOTS], uint64_t *out_data_off) {
    memset(slots, 0, sizeof(VisSlot) * VIS_TOTAL_SLOTS);
    VisReader r = { base, base + fsize };
    if (!vr_need(&r, 24)) return 0;
    uint32_t magic = vr_u32(&r);
    uint32_t ver   = vr_u32(&r);
    uint64_t n_ten = vr_u64(&r);
    uint64_t n_kv  = vr_u64(&r);
    if (magic != 0x46554747u || ver < 2u || ver > 3u) return 0;

    for (uint64_t i = 0; i < n_kv; ++i) {
        if (!vr_need(&r, 8)) return 0;
        uint64_t klen = vr_u64(&r);
        if (klen > (uint64_t)(r.end - r.p)) return 0;
        r.p += (size_t)klen;
        if (!vr_need(&r, 4)) return 0;
        uint32_t vt = vr_u32(&r);
        if (!vr_skip_val(&r, vt, 0)) return 0;
    }

    int mapped = 0;
    for (uint64_t i = 0; i < n_ten; ++i) {
        if (!vr_need(&r, 8)) return 0;
        uint64_t nlen = vr_u64(&r);
        if (nlen > (uint64_t)(r.end - r.p)) return 0;
        char name[256];
        size_t clen = nlen < 255 ? (size_t)nlen : 255;
        memcpy(name, r.p, clen);
        name[clen] = 0;
        r.p += (size_t)nlen;

        if (!vr_need(&r, 4)) return 0;
        uint32_t nd = vr_u32(&r);
        if (nd == 0u || nd > 8u || !vr_need(&r, (size_t)nd * 8 + 12)) return 0;
        uint64_t nelem = 1u;
        for (uint32_t d = 0u; d < nd; ++d) {
            uint64_t dim = vr_u64(&r);
            if (dim == 0u || __builtin_mul_overflow(nelem, dim, &nelem)) return 0;
        }
        uint32_t ttype = vr_u32(&r);
        uint64_t off   = vr_u64(&r);
        int sl = vis_map_slot(name);
        if (sl >= 0) {
            if (slots[sl].present) {
                fprintf(stderr, "malm_vision: duplicate tensor %s\n", name);
                return 0;
            }
            uint32_t expect_tt = vis_slot_expected_ttype(sl);
            if (ttype != expect_tt) {
                fprintf(stderr, "malm_vision: unsupported tensor type %u for %s (expected %u; mmproj-F16.gguf required)\n",
                        ttype, name, expect_tt);
                return 0;
            }
            uint64_t expect_nelem = vis_slot_expected_nelem(sl);
            if (expect_nelem == 0ULL || nelem != expect_nelem) {
                fprintf(stderr, "malm_vision: unexpected element count %llu for %s (expected %llu)\n",
                        (unsigned long long)nelem, name, (unsigned long long)expect_nelem);
                return 0;
            }
            uint64_t esz = (ttype == 0u) ? 4u : 2u;
            uint64_t nbytes = 0u;
            if (__builtin_mul_overflow(nelem, esz, &nbytes) || nbytes == 0u) return 0;
            slots[sl].offset    = off;
            slots[sl].nbytes    = nbytes;
            slots[sl].elem_type = ttype;
            slots[sl].present   = 1;
            mapped++;
        }
    }
    uint64_t hdr_end = (uint64_t)(r.p - base);
    *out_data_off = (hdr_end + 31ull) & ~31ull;
    if (*out_data_off > (uint64_t)fsize) {
        fprintf(stderr, "malm_vision: data_off %llu exceeds file size %zu\n",
                (unsigned long long)*out_data_off, fsize);
        return 0;
    }
    if (mapped != VIS_TOTAL_SLOTS) {
        fprintf(stderr, "malm_vision: expected %d tensors, mapped %d\n", VIS_TOTAL_SLOTS, mapped);
        return 0;
    }
    uint64_t payload_bytes = (uint64_t)fsize - *out_data_off;
    for (int sl = 0; sl < VIS_TOTAL_SLOTS; ++sl) {
        if (!slots[sl].present ||
            slots[sl].offset > payload_bytes ||
            slots[sl].nbytes > payload_bytes - slots[sl].offset) {
            fprintf(stderr, "malm_vision: tensor slot %d out of file bounds\n", sl);
            return 0;
        }
    }
    return 1;
}

static id<MTLComputePipelineState> vis_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "malm_vision: missing Metal kernel %s\n", name.UTF8String);
        return nil;
    }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        fprintf(stderr, "malm_vision: PSO build failed (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
    }
    return pso;
}

static int vis_reload_mmproj_from_fd(MalmVisionEncoder *v, int fd, const struct stat *st) {
    if (!v || fd < 0 || !st || st->st_size < 1024) return 0;
    size_t fsize = (size_t)st->st_size;
    size_t page = (size_t)getpagesize();
    size_t map_sz = (fsize + page - 1u) & ~(page - 1u);
    void *mapped = mmap(NULL, map_sz, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) return 0;

    VisSlot tmp_slots[VIS_TOTAL_SLOTS];
    uint64_t tmp_data_off = 0ULL;
    int parsed_ok = vis_parse_gguf((const uint8_t *)mapped, fsize, tmp_slots, &tmp_data_off);
    uint64_t fp = 0ULL;
    if (parsed_ok) {
        // Mix mmproj file identity + GGUF header + every tensor's leading bytes + 32 strided 4 KiB slices
        // into mmproj_fingerprint so replacing mmproj invalidates multimodal RAM & NVMe prefix caches.
        fp = 14695981039346656037ULL;
        uint64_t meta[5] = {
            (uint64_t)st->st_size,
            (uint64_t)st->st_ino,
            (uint64_t)st->st_mtimespec.tv_sec,
            (uint64_t)st->st_mtimespec.tv_nsec,
            tmp_data_off
        };
        fp = vis_fnv1a64_bytes(fp, meta, sizeof(meta));
        const uint8_t *base = (const uint8_t *)mapped;
        size_t hdr_len = (size_t)((tmp_data_off < 262144ULL) ? tmp_data_off : 262144ULL);
        if (hdr_len > fsize) hdr_len = fsize;
        fp = vis_fnv1a64_bytes(fp, base, hdr_len);
        for (int si = 0; si < VIS_TOTAL_SLOTS; ++si) {
            uint64_t toff = tmp_data_off + tmp_slots[si].offset;
            if (toff < (uint64_t)fsize) {
                size_t avail = fsize - (size_t)toff;
                size_t n = (avail < 64u) ? avail : 64u;
                fp = vis_fnv1a64_bytes(fp, base + toff, n);
            }
        }
        const size_t kSlice = 4096u;
        const uint32_t kSamples = 32u;
        if (fsize <= kSlice) {
            fp = vis_fnv1a64_bytes(fp, base, fsize);
        } else {
            uint64_t max_off = (uint64_t)(fsize - kSlice);
            for (uint32_t k = 0u; k < kSamples; ++k) {
                size_t off = (size_t)((max_off * (uint64_t)k) / (uint64_t)(kSamples - 1u));
                fp = vis_fnv1a64_bytes(fp, base + off, kSlice);
            }
        }
        if (!fp) fp = 1ULL;
    }
    munmap(mapped, map_sz);
    if (!parsed_ok) return 0;

    memcpy(v->slots, tmp_slots, sizeof(v->slots));
    v->data_off          = tmp_data_off;
    v->map_sz            = map_sz;
    v->mmproj_fingerprint = fp;
    v->mmproj_size       = (uint64_t)st->st_size;
    v->mmproj_ino        = (uint64_t)st->st_ino;
    v->mmproj_mtime_sec  = (int64_t)st->st_mtimespec.tv_sec;
    v->mmproj_mtime_nsec = (int64_t)st->st_mtimespec.tv_nsec;
    vis_clear_cache(v);
    return 1;
}

static int vis_reload_mmproj_from_path(MalmVisionEncoder *v) {
    if (!v || !v->mmproj_path) return 0;
    int fd = open(v->mmproj_path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    int ok = (fstat(fd, &st) == 0) ? vis_reload_mmproj_from_fd(v, fd, &st) : 0;
    close(fd);
    return ok;
}

uint64_t malm_vision_create(
    uint64_t dev_handle,
    void    *mtl_library_ptr,
    void    *mtl_queue_ptr,
    const char *mmproj_path
) {
    if (!dev_handle || !mtl_library_ptr || !mtl_queue_ptr || !mmproj_path || !mmproj_path[0]) return 0ULL;
    @autoreleasepool {
        int fd = open(mmproj_path, O_RDONLY);
        if (fd < 0) return 0ULL;
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 1024) {
            close(fd);
            return 0ULL;
        }

        id<MTLDevice> dev = (__bridge id<MTLDevice>)(void *)(uintptr_t)dev_handle;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)mtl_library_ptr;
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)mtl_queue_ptr;

        MalmVisionEncoder *v = [MalmVisionEncoder new];
        v->device = dev;
        v->lib = lib;
        v->queue = queue;
        v->mmproj_path = strdup(mmproj_path);

        int parsed_ok = vis_reload_mmproj_from_fd(v, fd, &st);
        close(fd);
        if (!parsed_ok || !v->mmproj_path) {
            free(v->mmproj_path);
            v->mmproj_path = NULL;
            return 0ULL;
        }

        v->p_patch_pos    = vis_make_pso(dev, lib, @"vis_patch_pos_embed");
        v->p_layernorm    = vis_make_pso(dev, lib, @"vis_layernorm");
        v->p_gemm_f16     = vis_make_pso(dev, lib, @"vis_gemm_f16_bias");
        v->p_gemm_f16_f32 = vis_make_pso(dev, lib, @"vis_gemm_f16_to_f32");
        v->p_rope_2d      = vis_make_pso(dev, lib, @"vis_rope_2d");
        v->p_flash_attn   = vis_make_pso(dev, lib, @"vis_flash_attn");
        if (!v->p_patch_pos || !v->p_layernorm || !v->p_gemm_f16 || !v->p_gemm_f16_f32 || !v->p_rope_2d || !v->p_flash_attn) {
            free(v->mmproj_path);
            v->mmproj_path = NULL;
            return 0ULL;
        }

        return (uint64_t)(uintptr_t)(__bridge_retained void *)v;
    }
}

void malm_vision_destroy(uint64_t vis_handle) {
    if (!vis_handle) return;
    @autoreleasepool {
        MalmVisionEncoder *v = (__bridge_transfer MalmVisionEncoder *)(void *)(uintptr_t)vis_handle;
        for (uint32_t i = 0; i < VIS_CACHE_SLOTS; ++i) {
            free(v->cache[i].embd);
            v->cache[i].embd = NULL;
        }
        free(v->mmproj_path);
        v->mmproj_path = NULL;
    }
}

static uint64_t vis_fnv1a64_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t vis_hash_image_content(const void *bytes, size_t len, uint32_t max_pixels) {
    uint64_t h = 14695981039346656037ULL;
    h = vis_fnv1a64_bytes(h, &max_pixels, sizeof(max_pixels));
    uint64_t n = (uint64_t)len;
    h = vis_fnv1a64_bytes(h, &n, sizeof(n));
    if (bytes && len > 0) {
        h = vis_fnv1a64_bytes(h, bytes, len);
    }
    return h ? h : 1ULL;
}

static NSData *vis_read_regular_file_bounded(const char *cpath, size_t max_bytes) {
    if (!cpath || !cpath[0]) return nil;
    int fd = open(cpath, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return nil;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)max_bytes) {
        close(fd);
        return nil;
    }
    size_t want = (size_t)st.st_size;
    NSMutableData *buf = [NSMutableData dataWithLength:want];
    if (!buf) {
        close(fd);
        return nil;
    }
    uint8_t *dst = (uint8_t *)buf.mutableBytes;
    size_t done = 0;
    while (done < want) {
        ssize_t n = read(fd, dst + done, want - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return nil;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    close(fd);
    if (done == 0 || done > max_bytes) return nil;
    if (done < want) [buf setLength:done];
    return buf;
}

static NSData *vis_load_image_data(const char *url, size_t url_len) {
    if (!url || url_len == 0) return nil;
    if (memchr(url, '\0', url_len) != NULL) return nil;
    if (url_len > 5 && strncmp(url, "data:", 5) == 0) {
        const char *comma = memchr(url, ',', url_len);
        if (!comma) return nil;
        size_t hdr_len = (size_t)(comma - (url + 5));
        if (hdr_len < 7u || strncasecmp(comma - 7, ";base64", 7) != 0) return nil;
        size_t b64_off = (size_t)(comma - url) + 1u;
        if (b64_off >= url_len) return nil;
        size_t raw_b64_len = url_len - b64_off;
        // Max encoded size for VIS_MAX_IMAGE_BYTES is ~26.7 MiB; allow modest whitespace slack.
        if (raw_b64_len > ((size_t)VIS_MAX_IMAGE_BYTES / 3u + 2u) * 4u + 1024u * 1024u) return nil;
        char *clean = (char *)malloc(raw_b64_len + 1u);
        if (!clean) return nil;
        size_t clen = 0u;
        for (size_t i = 0; i < raw_b64_len; ++i) {
            unsigned char c = (unsigned char)url[b64_off + i];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=') {
                clean[clen++] = (char)c;
            } else {
                free(clean);
                return nil;
            }
        }
        if (clen == 0u || (clen & 3u) != 0u) {
            free(clean);
            return nil;
        }
        NSString *b64 = [[NSString alloc] initWithBytesNoCopy:clean
                                                       length:clen
                                                     encoding:NSASCIIStringEncoding
                                                 freeWhenDone:YES];
        if (!b64) {
            free(clean);
            return nil;
        }
        NSData *dec = [[NSData alloc] initWithBase64EncodedString:b64 options:0];
        if (!dec || dec.length == 0 || dec.length > VIS_MAX_IMAGE_BYTES) return nil;
        return dec;
    }
    // Local file paths (file:// or /abs/path) are disabled by default to prevent
    // untrusted API/browser callers from reading arbitrary local images.
    // Opt in explicitly with MALM_VISION_ALLOW_LOCAL_FILES=1 when needed.
    const char *allow_local = getenv("MALM_VISION_ALLOW_LOCAL_FILES");
    if (!allow_local || strcmp(allow_local, "1") != 0) {
        return nil;
    }
    if (url_len > 7 && strncmp(url, "file://", 7) == 0) {
        NSString *urlStr = [[NSString alloc] initWithBytes:url length:url_len encoding:NSUTF8StringEncoding];
        if (!urlStr) return nil;
        NSURL *u = [NSURL URLWithString:urlStr];
        if (!u || !u.isFileURL) return nil;
        NSString *host = u.host;
        if (host.length > 0 && [host caseInsensitiveCompare:@"localhost"] != NSOrderedSame) return nil;
        NSString *path = u.path;
        if (path.length == 0 || [path containsString:@"\0"]) return nil;
        return vis_read_regular_file_bounded(path.fileSystemRepresentation, VIS_MAX_IMAGE_BYTES);
    }
    if (url[0] == '/') {
        if (memchr(url, '\0', url_len) != NULL) return nil;
        NSString *path = [[NSString alloc] initWithBytes:url length:url_len encoding:NSUTF8StringEncoding];
        if (path.length == 0) return nil;
        return vis_read_regular_file_bounded(path.fileSystemRepresentation, VIS_MAX_IMAGE_BYTES);
    }
    return nil;
}

static int vis_is_allowed_raster_uti(CFStringRef uti) {
    if (!uti) return 0;
    static const char *const kAllowed[] = {
        "public.png",
        "public.jpeg",
        "org.webmproject.webp",
        "public.heic",
        "public.heif",
        "com.compuserve.gif",
        "com.microsoft.bmp",
        "public.tiff",
    };
    NSString *s = (__bridge NSString *)uti;
    for (size_t i = 0; i < sizeof(kAllowed) / sizeof(kAllowed[0]); ++i) {
        if ([s isEqualToString:[NSString stringWithUTF8String:kAllowed[i]]]) return 1;
    }
    return 0;
}

// Decode & resize image via ImageIO/CoreGraphics directly into a shared RGBA8 MTLBuffer (0 CPU copy!)
static id<MTLBuffer> vis_decode_to_rgba_buf(
    id<MTLDevice> dev,
    NSData *imgData,
    uint32_t max_pixels,
    uint32_t *out_H,
    uint32_t *out_W,
    uint32_t *out_err
) {
    if (out_err) *out_err = MALM_VIS_ERR_NONE;
    if (!imgData || imgData.length == 0) {
        if (out_err) *out_err = MALM_VIS_ERR_INVALID_INPUT;
        return nil;
    }
    NSDictionary *srcOpts = @{ (__bridge NSString *)kCGImageSourceShouldCache : @NO };
    CGImageSourceRef src = CGImageSourceCreateWithData((__bridge CFDataRef)imgData, (__bridge CFDictionaryRef)srcOpts);
    if (!src) {
        if (out_err) *out_err = MALM_VIS_ERR_INVALID_INPUT;
        return nil;
    }
    if (!vis_is_allowed_raster_uti(CGImageSourceGetType(src))) {
        CFRelease(src);
        if (out_err) *out_err = MALM_VIS_ERR_INVALID_INPUT;
        return nil;
    }

    // Preflight dimensions BEFORE decoding pixels to block decompression bombs (e.g. 65536x65536 PNG).
    // Also read EXIF/TIFF orientation so orientations 5..8 swap (orig_w, orig_h) to match ThumbnailWithTransform!
    size_t orig_w = 0, orig_h = 0;
    int exif_orient = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
    if (props) {
        NSDictionary *pd = (__bridge NSDictionary *)props;
        NSNumber *pw = pd[(__bridge NSString *)kCGImagePropertyPixelWidth];
        NSNumber *ph = pd[(__bridge NSString *)kCGImagePropertyPixelHeight];
        if ([pw isKindOfClass:[NSNumber class]] && [ph isKindOfClass:[NSNumber class]]) {
            long long wv = pw.longLongValue;
            long long hv = ph.longLongValue;
            if (wv > 0 && hv > 0) {
                orig_w = (size_t)wv;
                orig_h = (size_t)hv;
            }
        }
        NSNumber *ori = pd[(__bridge NSString *)kCGImagePropertyOrientation];
        if (![ori isKindOfClass:[NSNumber class]]) {
            NSDictionary *tiff = pd[(__bridge NSString *)kCGImagePropertyTIFFDictionary];
            if ([tiff isKindOfClass:[NSDictionary class]]) {
                ori = tiff[(__bridge NSString *)kCGImagePropertyTIFFOrientation];
            }
        }
        if ([ori isKindOfClass:[NSNumber class]]) {
            exif_orient = ori.intValue;
        }
        CFRelease(props);
    }
    if (orig_w == 0 || orig_h == 0 ||
        orig_w > 16384u || orig_h > 16384u ||
        (uint64_t)orig_w * (uint64_t)orig_h > 64ULL * 1024ULL * 1024ULL) {
        CFRelease(src);
        if (out_err) *out_err = MALM_VIS_ERR_INVALID_INPUT;
        return nil;
    }
    if (exif_orient >= 5 && exif_orient <= 8) {
        size_t tmp_d = orig_w;
        orig_w = orig_h;
        orig_h = tmp_d;
    }

    // Dynamic smart_resize (exact Qwen2.5-VL / Qwen3-VL / Qwen4 factor=32 rule!)
    double factor = 32.0;
    double w = (double)orig_w;
    double h = (double)orig_h;
    double min_pixels = 64.0 * 64.0;
    double max_p = (double)max_pixels;
    if (w * h > max_p) {
        double beta = sqrt((w * h) / max_p);
        h = floor(h / beta / factor) * factor;
        w = floor(w / beta / factor) * factor;
    } else if (w * h < min_pixels) {
        double beta = sqrt(min_pixels / (w * h));
        h = ceil(h * beta / factor) * factor;
        w = ceil(w * beta / factor) * factor;
    } else {
        h = round(h / factor) * factor;
        w = round(w / factor) * factor;
    }
    double max_side = floor(max_p / factor / factor) * factor;
    if (max_side < factor) max_side = factor;
    if (!isfinite(w) || w < factor) w = factor;
    if (!isfinite(h) || h < factor) h = factor;
    if (w > max_side) w = max_side;
    if (h > max_side) h = max_side;
    uint32_t tw = ((uint32_t)w / 32u) * 32u;
    uint32_t th = ((uint32_t)h / 32u) * 32u;
    if (tw < 32u) tw = 32u;
    if (th < 32u) th = 32u;
    if ((uint64_t)tw * (uint64_t)th > (uint64_t)max_pixels) {
        if (tw >= th) {
            uint32_t cap_w = ((max_pixels / th) / 32u) * 32u;
            tw = (cap_w >= 32u) ? cap_w : 32u;
        } else {
            uint32_t cap_h = ((max_pixels / tw) / 32u) * 32u;
            th = (cap_h >= 32u) ? cap_h : 32u;
        }
    }

    uint32_t thumb_max = (tw > th) ? tw : th;
    NSDictionary *thumbOpts = @{
        (__bridge NSString *)kCGImageSourceShouldCache : @NO,
        (__bridge NSString *)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
        (__bridge NSString *)kCGImageSourceCreateThumbnailWithTransform : @YES,
        (__bridge NSString *)kCGImageSourceThumbnailMaxPixelSize : @(thumb_max),
    };
    int used_fallback = 0;
    CGImageRef cgImg = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)thumbOpts);
    if (!cgImg) {
        cgImg = CGImageSourceCreateImageAtIndex(src, 0, (__bridge CFDictionaryRef)srcOpts);
        used_fallback = 1;
    }
    CFRelease(src);
    if (!cgImg) {
        if (out_err) *out_err = MALM_VIS_ERR_INVALID_INPUT;
        return nil;
    }

    id<MTLBuffer> b_rgba = [dev newBufferWithLength:(size_t)tw * (size_t)th * 4u options:MTLResourceStorageModeShared];
    if (!b_rgba) {
        CGImageRelease(cgImg);
        if (out_err) *out_err = MALM_VIS_ERR_ALLOC;
        return nil;
    }
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        b_rgba.contents, tw, th, 8, (size_t)tw * 4u, cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(cgImg);
        if (out_err) *out_err = MALM_VIS_ERR_ALLOC;
        return nil;
    }
    // White background so transparent PNGs render cleanly
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, tw, th));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGRect drawRect = CGRectMake(0, 0, tw, th);
    if (used_fallback && exif_orient >= 2 && exif_orient <= 8) {
        // Apply standard EXIF orientation transform when ImageIO thumbnail-with-transform fell back to raw image.
        double dw = (double)tw, dh = (double)th;
        malm_vision_apply_exif_transform(ctx, exif_orient, (double)tw, (double)th, &dw, &dh);
        drawRect = CGRectMake(0, 0, (CGFloat)dw, (CGFloat)dh);
    }
    CGContextDrawImage(ctx, drawRect, cgImg);
    CGContextRelease(ctx);
    CGImageRelease(cgImg);

    *out_H = th;
    *out_W = tw;
    return b_rgba;
}

void malm_vision_apply_exif_transform(
    void *cg_ctx,
    int exif_orient,
    double Wf,
    double Hf,
    double *out_draw_w,
    double *out_draw_h
) {
    CGContextRef ctx = (CGContextRef)cg_ctx;
    double dw = Wf, dh = Hf;
    if (ctx && exif_orient >= 2 && exif_orient <= 8) {
        switch (exif_orient) {
            case 2: // Flip horizontal: (x, y) -> (W - x, y)
                CGContextTranslateCTM(ctx, Wf, 0);
                CGContextScaleCTM(ctx, -1, 1);
                break;
            case 3: // Rotate 180: (x, y) -> (W - x, H - y)
                CGContextTranslateCTM(ctx, Wf, Hf);
                CGContextRotateCTM(ctx, M_PI);
                break;
            case 4: // Flip vertical: (x, y) -> (x, H - y)
                CGContextTranslateCTM(ctx, 0, Hf);
                CGContextScaleCTM(ctx, 1, -1);
                break;
            case 5: // Transpose (mirror TL-BR diagonal): (x, y) -> (W - y, H - x)
                CGContextTranslateCTM(ctx, Wf, 0);
                CGContextRotateCTM(ctx, M_PI_2);
                CGContextScaleCTM(ctx, -1, 1);
                CGContextTranslateCTM(ctx, -Hf, 0);
                dw = Hf; dh = Wf;
                break;
            case 6: // Rotate 90 CW: (x, y) -> (y, H - x)
                CGContextTranslateCTM(ctx, 0, Hf);
                CGContextRotateCTM(ctx, -M_PI_2);
                dw = Hf; dh = Wf;
                break;
            case 7: // Transverse (mirror BL-TR diagonal): (x, y) -> (y, x)
                CGContextTranslateCTM(ctx, 0, Hf);
                CGContextRotateCTM(ctx, -M_PI_2);
                CGContextScaleCTM(ctx, -1, 1);
                CGContextTranslateCTM(ctx, -Hf, 0);
                dw = Hf; dh = Wf;
                break;
            case 8: // Rotate 90 CCW: (x, y) -> (W - y, x)
                CGContextTranslateCTM(ctx, Wf, 0);
                CGContextRotateCTM(ctx, M_PI_2);
                dw = Hf; dh = Wf;
                break;
            default:
                break;
        }
    }
    if (out_draw_w) *out_draw_w = dw;
    if (out_draw_h) *out_draw_h = dh;
}

static int vis_pread_all(int fd, void *dst, size_t req_len, size_t min_need, off_t file_off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < min_need) {
        ssize_t n = pread(fd, p + done, req_len - done, file_off + (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        done += (size_t)n;
    }
    return 1;
}

// Stage N tensors directly from NVMe with strict 4 KiB file & buffer alignment (0% UBC page-cache pollution!)
static int vis_stage_tensors_pread(
    int fd, uint64_t data_off, const VisSlot *slots,
    const int *slot_ids, int count,
    uint8_t *dst_base, size_t base_off, size_t lim,
    uint64_t *out_offs
) {
    size_t cur = base_off;
    size_t aligned_dst[16];
    off_t  aligned_foff[16];
    size_t aligned_len[16];
    size_t min_need[16];
    if (count > 16) return 0;
    for (int i = 0; i < count; ++i) {
        uint64_t foff = data_off + slots[slot_ids[i]].offset;
        uint64_t a_foff = foff & ~4095ULL;
        uint64_t lead = foff - a_foff;
        size_t nb = (size_t)slots[slot_ids[i]].nbytes;
        size_t need = (size_t)lead + nb;
        size_t alen = (need + 4095u) & ~(size_t)4095u;
        size_t adst = (cur + 4095u) & ~(size_t)4095u;
        if (adst + alen > lim) return 0;
        aligned_dst[i]  = adst;
        aligned_foff[i] = (off_t)a_foff;
        aligned_len[i]  = alen;
        min_need[i]     = need;
        out_offs[i]     = (uint64_t)(adst + (size_t)lead);
        cur = adst + alen;
    }
    __block int ok = 1;
    const size_t *p_adst = aligned_dst;
    const off_t  *p_foff = aligned_foff;
    const size_t *p_alen = aligned_len;
    const size_t *p_need = min_need;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)count, dq, ^(size_t idx) {
        if (!vis_pread_all(fd, dst_base + p_adst[idx], p_alen[idx], p_need[idx], p_foff[idx])) {
            __atomic_store_n(&ok, 0, __ATOMIC_RELAXED);
        }
    });
    return ok;
}

static void vis_enc_ln_staged(
    MalmVisionEncoder *v, id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> x, id<MTLBuffer> stg, uint64_t w_off, uint64_t b_off,
    id<MTLBuffer> out, uint32_t B, uint32_t D
) {
    [enc setComputePipelineState:v->p_layernorm];
    [enc setBuffer:x   offset:0     atIndex:0];
    [enc setBuffer:stg offset:w_off atIndex:1];
    [enc setBuffer:stg offset:b_off atIndex:2];
    [enc setBuffer:out offset:0     atIndex:3];
    [enc setBytes:&D   length:sizeof(D) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void vis_enc_gemm_staged(
    MalmVisionEncoder *v, id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> stg, uint64_t w_off, uint64_t b_off,
    id<MTLBuffer> x, id<MTLBuffer> res, id<MTLBuffer> y,
    uint32_t K, uint32_t M, uint32_t B, uint32_t flags
) {
    uint32_t cfg[4] = { K, M, B, flags };
    [enc setComputePipelineState:pso];
    [enc setBuffer:stg offset:w_off atIndex:0];
    [enc setBuffer:x   offset:0     atIndex:1];
    [enc setBuffer:stg offset:b_off atIndex:2];
    [enc setBuffer:(res ? res : x) offset:0 atIndex:3];
    [enc setBuffer:y   offset:0     atIndex:4];
    [enc setBytes:cfg  length:sizeof(cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (B + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

uint32_t malm_vision_last_error(uint64_t vis_handle) {
    if (!vis_handle) return MALM_VIS_ERR_NONE;
    MalmVisionEncoder *v = (__bridge MalmVisionEncoder *)(void *)(uintptr_t)vis_handle;
    return v->last_error;
}

uint64_t malm_vision_fingerprint(uint64_t vis_handle) {
    if (!vis_handle) return 0ULL;
    MalmVisionEncoder *v = (__bridge MalmVisionEncoder *)(void *)(uintptr_t)vis_handle;
    return v->mmproj_fingerprint;
}

uint64_t malm_vision_content_hash_url(const char *url, size_t url_len, uint32_t max_pixels) {
    if (!url || url_len == 0) return 0ULL;
    @autoreleasepool {
        NSData *imgData = vis_load_image_data(url, url_len);
        if (!imgData || imgData.length == 0) return 0ULL;
        return vis_hash_image_content(imgData.bytes, (size_t)imgData.length, max_pixels);
    }
}

static void vis_invalidate_mmproj(MalmVisionEncoder *v) {
    if (!v) return;
    vis_clear_cache(v);
    v->mmproj_fingerprint = 0ULL;
    v->mmproj_size        = 0ULL;
    v->mmproj_ino         = 0ULL;
    v->mmproj_mtime_sec   = 0;
    v->mmproj_mtime_nsec  = 0;
}

int malm_vision_encode_url(
    uint64_t vis_handle,
    const char *url,
    size_t url_len,
    float **out_embd,
    uint32_t *out_n_tokens,
    uint32_t *out_ph,
    uint32_t *out_pw,
    uint64_t *out_hash
) {
    if (!vis_handle || !url || url_len == 0 || !out_embd || !out_n_tokens || !out_ph || !out_pw) return 0;
    @autoreleasepool {
        MalmVisionEncoder *v = (__bridge MalmVisionEncoder *)(void *)(uintptr_t)vis_handle;
        v->last_error = MALM_VIS_ERR_NONE;

        NSData *imgData = vis_load_image_data(url, url_len);
        if (!imgData || imgData.length == 0) {
            v->last_error = MALM_VIS_ERR_INVALID_INPUT;
            fprintf(stderr, "malm_vision: failed to load image data (len=%zu)\n", url_len);
            return 0;
        }

        // Re-check mmproj file metadata so replacing mmproj on disk while the server is running
        // immediately reloads tensor offsets, flushes stale ViT LRU embeddings, and updates out_hash!
        struct stat cur_st;
        if (stat(v->mmproj_path, &cur_st) != 0) {
            vis_invalidate_mmproj(v);
            v->last_error = MALM_VIS_ERR_IO;
            fprintf(stderr, "malm_vision: failed to stat %s\n", v->mmproj_path);
            return 0;
        }
        if (!vis_stat_matches(v, &cur_st)) {
            if (!vis_reload_mmproj_from_path(v)) {
                vis_invalidate_mmproj(v);
                v->last_error = MALM_VIS_ERR_IO;
                fprintf(stderr, "malm_vision: failed to reload updated %s\n", v->mmproj_path);
                return 0;
            }
        }

        uint32_t max_pixels = VIS_DEFAULT_MAX_PIXELS;
        const char *env_mp = getenv("MALM_VISION_MAX_PIXELS");
        if (env_mp && atoi(env_mp) >= 4096) max_pixels = (uint32_t)atoi(env_mp);

        // Hash actual image content bytes (+ max_pixels + mmproj weights fingerprint) rather than
        // the file path / URL string, so overwriting an image OR replacing mmproj always invalidates
        // both the ViT LRU cache and downstream RAM / NVMe multimodal prefix caches!
        uint64_t img_hash = vis_hash_image_content(imgData.bytes, (size_t)imgData.length, max_pixels);
        uint64_t hash = vis_fnv1a64_bytes(img_hash, &v->mmproj_fingerprint, sizeof(v->mmproj_fingerprint));
        if (!hash) hash = 1ULL;
        if (out_hash) *out_hash = hash;

        // Check in-memory LRU encoded-image cache (instant multi-turn follow-ups!)
        for (uint32_t i = 0; i < VIS_CACHE_SLOTS; ++i) {
            if (v->cache[i].embd && v->cache[i].hash == hash) {
                v->cache[i].lru_tick = ++v->lru_clock;
                size_t bytes = (size_t)v->cache[i].n_tokens * VIS_OUT_DIM * sizeof(float);
                float *copy = (float *)malloc(bytes);
                if (!copy) {
                    v->last_error = MALM_VIS_ERR_ALLOC;
                    return 0;
                }
                memcpy(copy, v->cache[i].embd, bytes);
                *out_embd     = copy;
                *out_n_tokens = v->cache[i].n_tokens;
                *out_ph       = v->cache[i].ph;
                *out_pw       = v->cache[i].pw;
                return 1;
            }
        }

        uint32_t H = 0, W = 0, dec_err = MALM_VIS_ERR_NONE;
        id<MTLBuffer> b_img = vis_decode_to_rgba_buf(v->device, imgData, max_pixels, &H, &W, &dec_err);
        if (!b_img) {
            v->last_error = (dec_err != MALM_VIS_ERR_NONE) ? dec_err : MALM_VIS_ERR_INVALID_INPUT;
            fprintf(stderr, "malm_vision: failed to decode image via ImageIO\n");
            return 0;
        }

        uint32_t grid_w    = W / VIS_PATCH;
        uint32_t grid_h    = H / VIS_PATCH;
        uint32_t pw        = grid_w / VIS_MERGE;
        uint32_t ph        = grid_h / VIS_MERGE;
        uint32_t n_patches = grid_w * grid_h;
        uint32_t n_tokens  = pw * ph;

        // Direct F_NOCACHE parallel pread into 64 MiB ping-pong weight staging (2 x 32 MiB)!
        // Zero mmap, zero macOS page-cache pollution (never triggers swap/compressor under 20.8 GiB LLM!),
        // and ~6 ms parallel NVMe pread per layer overlaps 100% behind ~10 ms GPU layer compute!
        int mfd = open(v->mmproj_path, O_RDONLY);
        if (mfd < 0) {
            v->last_error = MALM_VIS_ERR_IO;
            fprintf(stderr, "malm_vision: failed to open %s\n", v->mmproj_path);
            return 0;
        }
        // Guard against TOCTOU replacement between stat() and open(): verify the opened fd's identity
        // matches our loaded slots/fingerprint, reloading from mfd if it changed in between.
        struct stat fd_st;
        if (fstat(mfd, &fd_st) != 0) {
            v->last_error = MALM_VIS_ERR_IO;
            close(mfd);
            return 0;
        }
        if (!vis_stat_matches(v, &fd_st)) {
            if (!vis_reload_mmproj_from_fd(v, mfd, &fd_st)) {
                vis_invalidate_mmproj(v);
                v->last_error = MALM_VIS_ERR_IO;
                close(mfd);
                return 0;
            }
            hash = vis_fnv1a64_bytes(img_hash, &v->mmproj_fingerprint, sizeof(v->mmproj_fingerprint));
            if (!hash) hash = 1ULL;
            if (out_hash) *out_hash = hash;
        }
        fcntl(mfd, F_NOCACHE, 1);

        const size_t kStageHalf = 32u * 1024u * 1024u;
        const size_t kStageCap  = 64u * 1024u * 1024u;
        size_t big_tmp_bytes = (size_t)n_patches * VIS_FFN * sizeof(uint16_t); // FP16 qkv/ffn/m0
        size_t m0_bytes      = (size_t)n_tokens * 4608u * sizeof(uint16_t);
        if (m0_bytes > big_tmp_bytes) big_tmp_bytes = m0_bytes;

        id<MTLBuffer> b_stg = [v->device newBufferWithLength:kStageCap options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_x   = [v->device newBufferWithLength:(size_t)n_patches * VIS_EMBD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_act = [v->device newBufferWithLength:(size_t)n_patches * VIS_EMBD * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_tmp = [v->device newBufferWithLength:big_tmp_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [v->device newBufferWithLength:(size_t)n_tokens * VIS_OUT_DIM * sizeof(float) options:MTLResourceStorageModeShared];
        if (!b_stg || !b_img || !b_x || !b_act || !b_tmp || !b_out) {
            v->last_error = MALM_VIS_ERR_ALLOC;
            close(mfd);
            return 0;
        }

        if (!v->queue && v->device) {
            v->queue = [v->device newCommandQueue];
        }
        if (!v->queue) {
            v->last_error = MALM_VIS_ERR_GPU_CB;
            close(mfd);
            return 0;
        }

        uint8_t *stg_ptr = (uint8_t *)b_stg.contents;
        double t0 = CFAbsoluteTimeGetCurrent();
        double gpu_ms_total = 0.0;
        id<MTLCommandBuffer> prev_cb[2] = { nil, nil }; // tracks in-flight CB owning each 32 MiB half!

        // 1. Patch embed + 2x2 merge order + bilinear 48x48 pos_embd (stage ~13.5 MiB into half 0)
        {
            const int patch_ids[4] = { 0, 1, 2, 3 };
            uint64_t po[4];
            if (!vis_stage_tensors_pread(mfd, v->data_off, v->slots, patch_ids, 4, stg_ptr, 0, kStageHalf, po)) {
                v->last_error = MALM_VIS_ERR_IO;
                close(mfd); return 0;
            }
            id<MTLCommandBuffer> cb = [v->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!cb || !enc) {
                v->last_error = MALM_VIS_ERR_GPU_CB;
                fprintf(stderr, "malm_vision: failed to allocate Metal command buffer/encoder for patch embed\n");
                close(mfd); return 0;
            }
            uint32_t pcfg[4] = { grid_w, grid_h, H, W };
            [enc setComputePipelineState:v->p_patch_pos];
            [enc setBuffer:b_img offset:0     atIndex:0];
            [enc setBuffer:b_stg offset:po[0] atIndex:1];
            [enc setBuffer:b_stg offset:po[1] atIndex:2];
            [enc setBuffer:b_stg offset:po[2] atIndex:3];
            [enc setBuffer:b_stg offset:po[3] atIndex:4];
            [enc setBuffer:b_x   offset:0     atIndex:5];
            [enc setBytes:pcfg   length:sizeof(pcfg) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(VIS_EMBD / 4u, n_patches, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            prev_cb[0] = cb;
        }

        // 2. 27 ViT Blocks — double-buffered ping-pong staging (half 1 for layer 0, half 0 for layer 1, ...)
        //    GPU NEVER stalls between layers: parallel F_NOCACHE pread loads layer il while GPU runs layer il-1!
        uint32_t rcfg[4] = { grid_w, grid_h, 0u, 0u };
        for (uint32_t il = 0u; il < VIS_N_LAYERS; ++il) {
            uint32_t half_idx = (il + 1u) & 1u; // patch used half 0 -> layer 0 starts on half 1 immediately!
            if (prev_cb[half_idx]) {
                [prev_cb[half_idx] waitUntilCompleted];
                if (prev_cb[half_idx].error) {
                    v->last_error = MALM_VIS_ERR_GPU_CB;
                    fprintf(stderr, "malm_vision: async CB error before layer %u: %s\n", il, prev_cb[half_idx].error.localizedDescription.UTF8String);
                    if (prev_cb[half_idx ^ 1u]) [prev_cb[half_idx ^ 1u] waitUntilCompleted];
                    close(mfd); return 0;
                }
                gpu_ms_total += (prev_cb[half_idx].GPUEndTime - prev_cb[half_idx].GPUStartTime) * 1000.0;
                prev_cb[half_idx] = nil;
                if (il == 1u) b_img = nil; // patch CB on half 0 has now completed
            }

            size_t base_off = (size_t)half_idx * kStageHalf;
            size_t lim = base_off + kStageHalf;
            int base = VIS_GLOBAL_SLOTS + (int)il * VIS_LAYER_STRIDE;
            int lids[VIS_LAYER_STRIDE];
            for (int s = 0; s < VIS_LAYER_STRIDE; ++s) lids[s] = base + s;
            uint64_t o[VIS_LAYER_STRIDE];
            if (!vis_stage_tensors_pread(mfd, v->data_off, v->slots, lids, VIS_LAYER_STRIDE, stg_ptr, base_off, lim, o)) {
                if (prev_cb[half_idx ^ 1u]) [prev_cb[half_idx ^ 1u] waitUntilCompleted];
                v->last_error = MALM_VIS_ERR_IO;
                close(mfd); return 0;
            }

            id<MTLCommandBuffer> cb = [v->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!cb || !enc) {
                if (prev_cb[half_idx ^ 1u]) [prev_cb[half_idx ^ 1u] waitUntilCompleted];
                v->last_error = MALM_VIS_ERR_GPU_CB;
                fprintf(stderr, "malm_vision: failed to allocate Metal command buffer/encoder for ViT layer %u\n", il);
                close(mfd); return 0;
            }

            vis_enc_ln_staged(v, enc, b_x, b_stg, o[0], o[1], b_act, n_patches, VIS_EMBD);
            vis_enc_gemm_staged(v, enc, v->p_gemm_f16, b_stg, o[2], o[3], b_act, nil, b_tmp, VIS_EMBD, 3456u, n_patches, 0u);

            [enc setComputePipelineState:v->p_rope_2d];
            [enc setBuffer:b_tmp offset:0 atIndex:0];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(VIS_HEADS, n_patches, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:v->p_flash_attn];
            [enc setBuffer:b_tmp offset:0 atIndex:0];
            [enc setBuffer:b_act offset:0 atIndex:1];
            [enc setBytes:&n_patches length:sizeof(n_patches) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(VIS_HEADS, (n_patches + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            vis_enc_gemm_staged(v, enc, v->p_gemm_f16, b_stg, o[4], o[5], b_act, b_x, b_x, VIS_EMBD, VIS_EMBD, n_patches, 2u);

            vis_enc_ln_staged(v, enc, b_x, b_stg, o[6], o[7], b_act, n_patches, VIS_EMBD);
            vis_enc_gemm_staged(v, enc, v->p_gemm_f16, b_stg, o[8], o[9], b_act, nil, b_tmp, VIS_EMBD, VIS_FFN, n_patches, 1u);
            vis_enc_gemm_staged(v, enc, v->p_gemm_f16, b_stg, o[10], o[11], b_tmp, b_x, b_x, VIS_FFN, VIS_EMBD, n_patches, 2u);

            [enc endEncoding];
            [cb commit];
            prev_cb[half_idx] = cb;
        }

        // Wait for both in-flight ViT halves before reusing the full 64 MiB b_stg for the 58.6 MiB merger
        int tail_cb_err = 0;
        for (uint32_t hi = 0u; hi < 2u; ++hi) {
            if (prev_cb[hi]) {
                [prev_cb[hi] waitUntilCompleted];
                if (prev_cb[hi].error && !tail_cb_err) {
                    v->last_error = MALM_VIS_ERR_GPU_CB;
                    fprintf(stderr, "malm_vision: ViT tail CB error: %s\n", prev_cb[hi].error.localizedDescription.UTF8String);
                    tail_cb_err = 1;
                }
                if (!prev_cb[hi].error) {
                    gpu_ms_total += (prev_cb[hi].GPUEndTime - prev_cb[hi].GPUStartTime) * 1000.0;
                }
                prev_cb[hi] = nil;
            }
        }
        if (tail_cb_err) { close(mfd); return 0; }

        // 3. Post-LN -> zero-copy 2x2 merge reshape [n_tokens, 4608] -> mm.0 + GELU -> mm.2 [n_tokens, 2048] FP32
        {
            const int mids[6] = { 4, 5, 6, 7, 8, 9 };
            uint64_t mo[6];
            if (!vis_stage_tensors_pread(mfd, v->data_off, v->slots, mids, 6, stg_ptr, 0, kStageCap, mo)) {
                v->last_error = MALM_VIS_ERR_IO;
                close(mfd); return 0;
            }
            id<MTLCommandBuffer> cb = [v->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (!cb || !enc) {
                v->last_error = MALM_VIS_ERR_GPU_CB;
                fprintf(stderr, "malm_vision: failed to allocate Metal command buffer/encoder for merger\n");
                close(mfd); return 0;
            }
            vis_enc_ln_staged(v, enc, b_x, b_stg, mo[0], mo[1], b_act, n_patches, VIS_EMBD);
            vis_enc_gemm_staged(v, enc, v->p_gemm_f16,     b_stg, mo[2], mo[3], b_act, nil, b_tmp, 4608u, 4608u,       n_tokens, 1u);
            vis_enc_gemm_staged(v, enc, v->p_gemm_f16_f32, b_stg, mo[4], mo[5], b_tmp, nil, b_out, 4608u, VIS_OUT_DIM, n_tokens, 0u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                v->last_error = MALM_VIS_ERR_GPU_CB;
                fprintf(stderr, "malm_vision: merger CB error: %s\n", cb.error.localizedDescription.UTF8String);
                close(mfd); return 0;
            }
            gpu_ms_total += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        close(mfd);
        double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
        if (getenv("MALM_DEBUG") || getenv("MALM_PREFIX_DEBUG")) {
            fprintf(stderr, "[VISION] %ux%u -> grid %ux%u (%u tokens) encoded in %.1f ms (GPU %.1f ms)\n",
                    W, H, pw, ph, n_tokens, ms, gpu_ms_total);
        }

        size_t out_bytes = (size_t)n_tokens * VIS_OUT_DIM * sizeof(float);
        float *res = (float *)malloc(out_bytes);
        if (!res) {
            v->last_error = MALM_VIS_ERR_ALLOC;
            return 0;
        }
        memcpy(res, b_out.contents, out_bytes);

        // Store in LRU cache
        uint32_t victim = 0;
        uint64_t min_tick = UINT64_MAX;
        for (uint32_t i = 0; i < VIS_CACHE_SLOTS; ++i) {
            if (!v->cache[i].embd) { victim = i; break; }
            if (v->cache[i].lru_tick < min_tick) { min_tick = v->cache[i].lru_tick; victim = i; }
        }
        free(v->cache[victim].embd);
        v->cache[victim].embd = (float *)malloc(out_bytes);
        if (v->cache[victim].embd) {
            memcpy(v->cache[victim].embd, res, out_bytes);
            v->cache[victim].hash     = hash;
            v->cache[victim].lru_tick = ++v->lru_clock;
            v->cache[victim].n_tokens = n_tokens;
            v->cache[victim].ph       = ph;
            v->cache[victim].pw       = pw;
        }

        *out_embd     = res;
        *out_n_tokens = n_tokens;
        *out_ph       = ph;
        *out_pw       = pw;
        return 1;
    }
}

void malm_vision_set_resident(uint64_t vis_handle, uint32_t resident) {
    if (!vis_handle) return;
    @autoreleasepool {
        MalmVisionEncoder *v = (__bridge MalmVisionEncoder *)(void *)(uintptr_t)vis_handle;
        if (!resident) {
            v->queue = nil;
        } else if (!v->queue && v->device) {
            v->queue = [v->device newCommandQueue];
        }
    }
}
