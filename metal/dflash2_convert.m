#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include "bridge.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>

// ============================================================================
// Native DFlash2 Safetensors -> Malm GGUF v3 Converter (Zero Python/NumPy)
// Exact mirror of tools/convert_dflash2.py, parallelized via libdispatch.
// ============================================================================

#define DF2_GGUF_MAGIC   0x46554747u
#define DF2_GGUF_VERSION 3u
#define DF2_GGUF_ALIGN   32u

#define DF2_KV_UINT32  4u
#define DF2_KV_INT32   5u
#define DF2_KV_FLOAT32 6u
#define DF2_KV_BOOL    7u
#define DF2_KV_STRING  8u
#define DF2_KV_ARRAY   9u

#define DF2_GGML_F32  0u
#define DF2_GGML_Q8_0 8u
#define DF2_GGML_Q4_K 12u
#define DF2_GGML_I32  26u

#define DF2_NARROW_BASE_VOCAB 95744u
#define DF2_NARROW_SPEC_START 248000u
#define DF2_NARROW_SPEC_COUNT 320u

static inline uint64_t df2_align_up(uint64_t v, uint64_t align) {
    return ((v + align - 1u) / align) * align;
}

static inline uint16_t df2_f32_to_f16_bits(float x) {
    __fp16 h = (__fp16)x;
    uint16_t bits = 0;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float df2_f16_bits_to_f32(uint16_t bits) {
    __fp16 h = 0;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static inline float df2_bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float df2_clampf(float v, float lo, float hi) {
    if (!isfinite(v)) return 0.0f;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static void df2_buf_append(NSMutableData *buf, const void *src, size_t len) {
    [buf appendBytes:src length:len];
}

static void df2_buf_u8(NSMutableData *buf, uint8_t v)   { df2_buf_append(buf, &v, sizeof(v)); }
static void df2_buf_u32(NSMutableData *buf, uint32_t v) { df2_buf_append(buf, &v, sizeof(v)); }
static void df2_buf_u64(NSMutableData *buf, uint64_t v) { df2_buf_append(buf, &v, sizeof(v)); }
static void df2_buf_f32(NSMutableData *buf, float v)    { df2_buf_append(buf, &v, sizeof(v)); }

static void df2_buf_str(NSMutableData *buf, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    df2_buf_u64(buf, n);
    df2_buf_append(buf, s, (size_t)n);
}

static void df2_kv_str(NSMutableData *buf, const char *k, const char *v) {
    df2_buf_str(buf, k);
    df2_buf_u32(buf, DF2_KV_STRING);
    df2_buf_str(buf, v);
}

static void df2_kv_u32(NSMutableData *buf, const char *k, uint32_t v) {
    df2_buf_str(buf, k);
    df2_buf_u32(buf, DF2_KV_UINT32);
    df2_buf_u32(buf, v);
}

static void df2_kv_f32(NSMutableData *buf, const char *k, float v) {
    df2_buf_str(buf, k);
    df2_buf_u32(buf, DF2_KV_FLOAT32);
    df2_buf_f32(buf, v);
}

static void df2_kv_bool(NSMutableData *buf, const char *k, BOOL v) {
    df2_buf_str(buf, k);
    df2_buf_u32(buf, DF2_KV_BOOL);
    df2_buf_u8(buf, v ? 1u : 0u);
}

static void df2_kv_u32_array(NSMutableData *buf, const char *k, const uint32_t *vals, uint64_t count) {
    df2_buf_str(buf, k);
    df2_buf_u32(buf, DF2_KV_ARRAY);
    df2_buf_u32(buf, DF2_KV_UINT32);
    df2_buf_u64(buf, count);
    for (uint64_t i = 0; i < count; i++) {
        df2_buf_u32(buf, vals[i]);
    }
}

static BOOL df2_ends_with_any(NSString *name, const char *const *suffixes, size_t n) {
    const char *s = name.UTF8String;
    size_t slen = strlen(s);
    for (size_t i = 0; i < n; i++) {
        size_t flen = strlen(suffixes[i]);
        if (slen >= flen && memcmp(s + slen - flen, suffixes[i], flen) == 0) {
            return YES;
        }
    }
    return NO;
}

static BOOL df2_is_codebook(NSString *name) {
    return [name isEqualToString:@"candidate_selector.predecessor_codebook"] ||
           [name isEqualToString:@"candidate_selector.successor_codebook"];
}

static uint32_t df2_choose_ggml_type(NSString *name, NSString *srcDtype, const uint64_t *shape, uint32_t ndim) {
    if ([srcDtype isEqualToString:@"I64"] || [srcDtype isEqualToString:@"I32"]) {
        return DF2_GGML_I32;
    }
    static const char *const kF32Suffixes[] = {
        "base_kernel",
        "hidden_norm.weight",
        "norm.weight",
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "q_norm.weight",
        "k_norm.weight",
    };
    if (ndim == 1u || df2_ends_with_any(name, kF32Suffixes, sizeof(kF32Suffixes) / sizeof(kF32Suffixes[0]))) {
        return DF2_GGML_F32;
    }
    uint64_t ne0 = shape[ndim - 1u];
    static const char *const kQ8Suffixes[] = {
        "kernel_projection.weight",
        "hidden_projection.weight",
        "predecessor_codebook",
        "successor_codebook",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    };
    if (df2_ends_with_any(name, kQ8Suffixes, sizeof(kQ8Suffixes) / sizeof(kQ8Suffixes[0]))) {
        if ((ne0 % 32u) == 0u) return DF2_GGML_Q8_0;
    }
    if ((ne0 % 256u) == 0u) return DF2_GGML_Q4_K;
    if ((ne0 % 32u) == 0u)  return DF2_GGML_Q8_0;
    return DF2_GGML_F32;
}

static uint64_t df2_dtype_elem_bytes(NSString *dtype) {
    if ([dtype isEqualToString:@"BF16"] || [dtype isEqualToString:@"F16"]) return 2u;
    if ([dtype isEqualToString:@"F32"]  || [dtype isEqualToString:@"I32"]) return 4u;
    if ([dtype isEqualToString:@"I64"]) return 8u;
    return 0u;
}

static BOOL df2_parse_json_u64(id obj, uint64_t *outVal, BOOL allowZero) {
    if (![obj isKindOfClass:[NSNumber class]]) return NO;
    if (CFGetTypeID((__bridge CFTypeRef)obj) == CFBooleanGetTypeID()) return NO;
    NSNumber *num = (NSNumber *)obj;
    const char *t = num.objCType;
    if (!t) return NO;
    if (t[0] == 'f' || t[0] == 'd') {
        double dv = num.doubleValue;
        if (!isfinite(dv) || dv < 0.0 || dv > 9007199254740992.0 || floor(dv) != dv) {
            return NO;
        }
    }
    if ([num compare:@(0)] == NSOrderedAscending) return NO;
    uint64_t v = num.unsignedLongLongValue;
    if ([num compare:[NSNumber numberWithUnsignedLongLong:v]] != NSOrderedSame) return NO;
    if (!allowZero && v == 0u) return NO;
    *outVal = v;
    return YES;
}

static BOOL df2_payload_size_checked(uint64_t n_elems, uint32_t ggml_type, uint64_t *outBytes) {
    if (ggml_type == DF2_GGML_F32 || ggml_type == DF2_GGML_I32) {
        return !__builtin_mul_overflow(n_elems, (uint64_t)4u, outBytes);
    }
    if (ggml_type == DF2_GGML_Q8_0) {
        if ((n_elems % 32u) != 0u) return NO;
        return !__builtin_mul_overflow(n_elems / 32u, (uint64_t)34u, outBytes);
    }
    if (ggml_type == DF2_GGML_Q4_K) {
        if ((n_elems % 256u) != 0u) return NO;
        return !__builtin_mul_overflow(n_elems / 256u, (uint64_t)144u, outBytes);
    }
    return NO;
}

// Encode one 32-float block to 34-byte Q8_0 (exact match to metal/kernels.metal)
static inline void df2_encode_q8_0_block(const float *x, uint8_t *dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    uint16_t d_bits = df2_f32_to_f16_bits(amax / 127.0f);
    float d = df2_f16_bits_to_f32(d_bits);
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    memcpy(dst, &d_bits, 2);
    int8_t *qs = (int8_t *)(dst + 2);
    for (int i = 0; i < 32; i++) {
        qs[i] = (int8_t)df2_clampf(rintf(x[i] * inv_d), -127.0f, 127.0f);
    }
}

// Encode one 256-float superblock to 144-byte Q4_K (exact match to tools/convert_dflash2.py)
static inline void df2_encode_q4_k_superblock(const float *x256, uint8_t *dst) {
    float scales[8];
    float mins[8];
    float max_sc = 0.0f;
    float max_mn = 0.0f;

    for (int j = 0; j < 8; j++) {
        const float *xb = x256 + j * 32;
        float w[32];
        float w_sum = 0.0f;
        float xmin = 0.0f;
        float xmax = xb[0];
        for (int i = 0; i < 32; i++) {
            float v = xb[i];
            float wi = v * v;
            w[i] = wi;
            w_sum += wi;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        if (w_sum <= 1e-30f) {
            for (int i = 0; i < 32; i++) w[i] = 1.0f;
            w_sum = 32.0f;
        }
        float span = xmax - xmin;
        float scale = (span > 1e-30f) ? (span / 15.0f) : 0.0f;
        float m = -xmin;

        float sum_wx = 0.0f;
        for (int i = 0; i < 32; i++) sum_wx += w[i] * xb[i];

        for (int it = 0; it < 2; it++) {
            float inv_s = (scale > 1e-30f) ? (1.0f / scale) : 0.0f;
            float sum_wq = 0.0f, sum_wqq = 0.0f, sum_wqx = 0.0f;
            for (int i = 0; i < 32; i++) {
                float q = df2_clampf(rintf((xb[i] + m) * inv_s), 0.0f, 15.0f);
                float wq = w[i] * q;
                sum_wq += wq;
                sum_wqq += wq * q;
                sum_wqx += wq * xb[i];
            }
            float det = w_sum * sum_wqq - sum_wq * sum_wq;
            if (det > 1e-20f) {
                float new_scale = (w_sum * sum_wqx - sum_wq * sum_wx) / det;
                float new_xmin  = (sum_wqq * sum_wx - sum_wq * sum_wqx) / det;
                if (new_xmin > 0.0f) {
                    new_xmin = 0.0f;
                    if (sum_wqq > 1e-20f) new_scale = sum_wqx / sum_wqq;
                }
                if (new_scale < 0.0f) new_scale = 0.0f;
                scale = new_scale;
                m = -new_xmin;
            }
        }
        scales[j] = scale;
        mins[j] = m;
        if (scale > max_sc) max_sc = scale;
        if (m > max_mn) max_mn = m;
    }

    uint16_t d_bits    = df2_f32_to_f16_bits(max_sc / 63.0f);
    uint16_t dmin_bits = df2_f32_to_f16_bits(max_mn / 63.0f);
    float d    = df2_f16_bits_to_f32(d_bits);
    float dmin = df2_f16_bits_to_f32(dmin_bits);
    float inv_d    = (d > 0.0f)    ? (1.0f / d)    : 0.0f;
    float inv_dmin = (dmin > 0.0f) ? (1.0f / dmin) : 0.0f;

    uint8_t sc_q[8];
    uint8_t mn_q[8];
    uint8_t q8[8][32];
    for (int j = 0; j < 8; j++) {
        sc_q[j] = (uint8_t)df2_clampf(rintf(scales[j] * inv_d), 0.0f, 63.0f);
        mn_q[j] = (uint8_t)df2_clampf(rintf(mins[j] * inv_dmin), 0.0f, 63.0f);
        float d_eff = d * (float)sc_q[j];
        float m_eff = dmin * (float)mn_q[j];
        float inv_deff = (d_eff > 1e-30f) ? (1.0f / d_eff) : 0.0f;
        const float *xb = x256 + j * 32;
        for (int i = 0; i < 32; i++) {
            q8[j][i] = (uint8_t)df2_clampf(rintf((xb[i] + m_eff) * inv_deff), 0.0f, 15.0f);
        }
    }

    memcpy(dst + 0, &d_bits, 2);
    memcpy(dst + 2, &dmin_bits, 2);
    uint8_t *sc_b = dst + 4;
    for (int j = 0; j < 4; j++) {
        sc_b[j]     = (uint8_t)((sc_q[j] & 63u) | ((sc_q[j + 4] >> 4u) << 6u));
        sc_b[j + 4] = (uint8_t)((mn_q[j] & 63u) | ((mn_q[j + 4] >> 4u) << 6u));
        sc_b[j + 8] = (uint8_t)((sc_q[j + 4] & 0x0Fu) | ((mn_q[j + 4] & 0x0Fu) << 4u));
    }
    uint8_t *qs = dst + 16;
    for (int p = 0; p < 4; p++) {
        uint8_t *qp = qs + p * 32;
        for (int i = 0; i < 32; i++) {
            qp[i] = (uint8_t)(q8[2 * p][i] | (q8[2 * p + 1][i] << 4u));
        }
    }
}

static double df2_verify_q8_0(const float *ref, const uint8_t *raw, uint64_t n_elems) {
    uint64_t nb = n_elems / 32u;
    double dot = 0.0, nr = 0.0, na = 0.0;
    for (uint64_t b = 0; b < nb; b++) {
        const uint8_t *blk = raw + b * 34u;
        uint16_t d_bits = 0;
        memcpy(&d_bits, blk, 2);
        float d = df2_f16_bits_to_f32(d_bits);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *r = ref + b * 32u;
        for (int i = 0; i < 32; i++) {
            double rv = (double)r[i];
            double av = (double)(d * (float)qs[i]);
            dot += rv * av;
            nr += rv * rv;
            na += av * av;
        }
    }
    return (nr > 0.0 && na > 0.0) ? (dot / sqrt(nr * na))
         : ((nr == 0.0 && na == 0.0) ? 1.0 : 0.0);
}

static double df2_verify_q4_k(const float *ref, const uint8_t *raw, uint64_t n_elems) {
    uint64_t nsb = n_elems / 256u;
    double dot = 0.0, nr = 0.0, na = 0.0;
    for (uint64_t b = 0; b < nsb; b++) {
        const uint8_t *blk = raw + b * 144u;
        uint16_t d_bits = 0, dmin_bits = 0;
        memcpy(&d_bits, blk + 0, 2);
        memcpy(&dmin_bits, blk + 2, 2);
        float d = df2_f16_bits_to_f32(d_bits);
        float dmin = df2_f16_bits_to_f32(dmin_bits);
        const uint8_t *sc_b = blk + 4;
        float sc[8], mn[8];
        for (int j = 0; j < 4; j++) {
            sc[j]     = (float)(sc_b[j] & 63u);
            mn[j]     = (float)(sc_b[j + 4] & 63u);
            sc[j + 4] = (float)((sc_b[j + 8] & 0x0Fu) | ((sc_b[j] >> 6u) << 4u));
            mn[j + 4] = (float)((sc_b[j + 8] >> 4u) | ((sc_b[j + 4] >> 6u) << 4u));
        }
        const uint8_t *qs = blk + 16;
        const float *r256 = ref + b * 256u;
        for (int p = 0; p < 4; p++) {
            const uint8_t *qp = qs + p * 32;
            const float *r0 = r256 + (2 * p) * 32;
            const float *r1 = r256 + (2 * p + 1) * 32;
            float s0 = d * sc[2 * p],     m0 = dmin * mn[2 * p];
            float s1 = d * sc[2 * p + 1], m1 = dmin * mn[2 * p + 1];
            for (int i = 0; i < 32; i++) {
                double rv0 = (double)r0[i];
                double av0 = (double)(s0 * (float)(qp[i] & 0x0Fu) - m0);
                double rv1 = (double)r1[i];
                double av1 = (double)(s1 * (float)(qp[i] >> 4u) - m1);
                dot += rv0 * av0 + rv1 * av1;
                nr  += rv0 * rv0 + rv1 * rv1;
                na  += av0 * av0 + av1 * av1;
            }
        }
    }
    return (nr > 0.0 && na > 0.0) ? (dot / sqrt(nr * na))
         : ((nr == 0.0 && na == 0.0) ? 1.0 : 0.0);
}

static BOOL df2_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            return NO;
        }
        p += (size_t)n;
        rem -= (size_t)n;
    }
    return YES;
}

static uint32_t df2_cfg_u32(NSDictionary *d, NSString *key, uint32_t fallback) {
    id v = d[key];
    return [v isKindOfClass:[NSNumber class]] ? [v unsignedIntValue] : fallback;
}

static float df2_cfg_f32(NSDictionary *d, NSString *key, float fallback) {
    id v = d[key];
    return [v isKindOfClass:[NSNumber class]] ? [v floatValue] : fallback;
}

static BOOL df2_cfg_bool(NSDictionary *d, NSString *key, BOOL fallback) {
    id v = d[key];
    return [v isKindOfClass:[NSNumber class]] ? [v boolValue] : fallback;
}

typedef struct {
    NSString *__unsafe_unretained name;
    NSString *__unsafe_unretained srcDtype;
    uint64_t srcShape[4];
    uint64_t shape[4];
    uint32_t ndim;
    uint64_t nElems;
    uint32_t ggmlType;
    uint64_t dstOffset;
    uint64_t byteLen;
    uint64_t srcOff0;
    uint64_t srcOff1;
    BOOL isCodebook;
} Df2PlanItem;

// flags:
//   bit 0 (1): skip accuracy verification
static BOOL df2_read_exact(int fd, void *dst, size_t len);

int32_t malm_io_convert_dflash2(
    const uint8_t *in_dir_bytes, uint64_t in_dir_len,
    const uint8_t *out_path_bytes, uint64_t out_path_len,
    uint32_t flags
) {
    @autoreleasepool {
        if (!in_dir_bytes || in_dir_len == 0 || memchr(in_dir_bytes, '\0', (size_t)in_dir_len) != NULL) {
            fprintf(stderr, "malm convert-dflash2: missing or invalid input directory\n");
            return -1;
        }
        BOOL doVerify = ((flags & 1u) == 0u);

        NSString *inDir = [[NSString alloc] initWithBytes:in_dir_bytes
                                                   length:(NSUInteger)in_dir_len
                                                 encoding:NSUTF8StringEncoding];
        if (!inDir) {
            fprintf(stderr, "malm convert-dflash2: invalid UTF-8 input directory\n");
            return -1;
        }
        NSString *outPath = nil;
        if (out_path_bytes && out_path_len > 0) {
            if (memchr(out_path_bytes, '\0', (size_t)out_path_len) != NULL) {
                fprintf(stderr, "malm convert-dflash2: invalid output path\n");
                return -1;
            }
            outPath = [[NSString alloc] initWithBytes:out_path_bytes
                                               length:(NSUInteger)out_path_len
                                             encoding:NSUTF8StringEncoding];
            if (!outPath) {
                fprintf(stderr, "malm convert-dflash2: invalid UTF-8 output path\n");
                return -1;
            }
        } else {
            outPath = [inDir stringByAppendingPathComponent:@"dflash2-q4_k.gguf"];
        }

        NSString *cfgPath = [inDir stringByAppendingPathComponent:@"config.json"];
        NSString *stPath  = [inDir stringByAppendingPathComponent:@"model.safetensors"];

        NSError *err = nil;
        NSData *cfgData = nil;
        {
            int cfgFd = open(cfgPath.UTF8String, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            if (cfgFd >= 0) {
                struct stat cst;
                if (fstat(cfgFd, &cst) == 0 && S_ISREG(cst.st_mode) &&
                    cst.st_size > 0 && cst.st_size <= (off_t)(16ULL * 1024ULL * 1024ULL)) {
                    int cfl = fcntl(cfgFd, F_GETFL, 0);
                    if (cfl >= 0 && (cfl & O_NONBLOCK)) (void)fcntl(cfgFd, F_SETFL, cfl & ~O_NONBLOCK);
                    NSMutableData *buf = [NSMutableData dataWithLength:(NSUInteger)cst.st_size];
                    if (buf && df2_read_exact(cfgFd, buf.mutableBytes, (size_t)cst.st_size)) {
                        cfgData = buf;
                    }
                }
                close(cfgFd);
            }
        }
        if (!cfgData) {
            fprintf(stderr, "malm convert-dflash2: missing or unreadable %s\n", cfgPath.UTF8String);
            return -2;
        }
        NSDictionary *cfg = [NSJSONSerialization JSONObjectWithData:cfgData options:0 error:&err];
        if (![cfg isKindOfClass:[NSDictionary class]]) {
            fprintf(stderr, "malm convert-dflash2: invalid config.json\n");
            return -3;
        }

        int stFd = open(stPath.UTF8String, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
        if (stFd < 0) {
            fprintf(stderr, "malm convert-dflash2: cannot open %s: %s\n",
                    stPath.UTF8String, strerror(errno));
            return -4;
        }
        struct stat stStat;
        if (fstat(stFd, &stStat) != 0 || !S_ISREG(stStat.st_mode) || stStat.st_size < 16) {
            close(stFd);
            fprintf(stderr, "malm convert-dflash2: invalid safetensors size\n");
            return -5;
        }
        int sfl = fcntl(stFd, F_GETFL, 0);
        if (sfl >= 0 && (sfl & O_NONBLOCK)) (void)fcntl(stFd, F_SETFL, sfl & ~O_NONBLOCK);
        size_t stSize = (size_t)stStat.st_size;
        const uint8_t *stMap = (const uint8_t *)mmap(NULL, stSize, PROT_READ, MAP_SHARED, stFd, 0);
        close(stFd);
        if (stMap == MAP_FAILED) {
            fprintf(stderr, "malm convert-dflash2: mmap failed: %s\n", strerror(errno));
            return -6;
        }

        uint64_t hdrLen = 0;
        memcpy(&hdrLen, stMap, sizeof(hdrLen));
        if (hdrLen == 0u || hdrLen > (uint64_t)stSize - 8u || hdrLen > 64ULL * 1024ULL * 1024ULL) {
            munmap((void *)stMap, stSize);
            fprintf(stderr, "malm convert-dflash2: corrupt or oversized safetensors header\n");
            return -7;
        }
        uint64_t dataBase = 8u + hdrLen;
        NSData *hdrJson = [NSData dataWithBytesNoCopy:(void *)(stMap + 8u)
                                               length:(NSUInteger)hdrLen
                                         freeWhenDone:NO];
        NSDictionary *stHeader = [NSJSONSerialization JSONObjectWithData:hdrJson options:0 error:&err];
        if (![stHeader isKindOfClass:[NSDictionary class]]) {
            munmap((void *)stMap, stSize);
            fprintf(stderr, "malm convert-dflash2: invalid safetensors JSON header\n");
            return -8;
        }

        NSMutableArray<NSString *> *names = [NSMutableArray arrayWithCapacity:stHeader.count];
        for (id k in stHeader) {
            if (![k isKindOfClass:[NSString class]]) {
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: non-string key in safetensors header\n");
                return -8;
            }
            NSString *ks = (NSString *)k;
            if ([ks containsString:@"\0"]) {
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: NUL byte in safetensors tensor key\n");
                return -8;
            }
            if (![ks isEqualToString:@"__metadata__"]) [names addObject:ks];
        }
        if (names.count == 0) {
            munmap((void *)stMap, stSize);
            fprintf(stderr, "malm convert-dflash2: no tensors in safetensors header\n");
            return -8;
        }
        [names sortUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
            int c = strcmp(a.UTF8String, b.UTF8String);
            return (c < 0) ? NSOrderedAscending : ((c > 0) ? NSOrderedDescending : NSOrderedSame);
        }];

        NSUInteger nTensors = names.count;
        Df2PlanItem *plan = (Df2PlanItem *)calloc(nTensors, sizeof(Df2PlanItem));
        if (!plan) {
            munmap((void *)stMap, stSize);
            return -9;
        }

        uint64_t curOff = 0u;
        for (NSUInteger i = 0; i < nTensors; i++) {
            NSString *name = names[i];
            id rawEntry = stHeader[name];
            if (![rawEntry isKindOfClass:[NSDictionary class]]) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: malformed tensor entry for %s\n", name.UTF8String);
                return -10;
            }
            NSDictionary *entry = (NSDictionary *)rawEntry;
            id rawDtype = entry[@"dtype"];
            id rawShape = entry[@"shape"];
            id rawOff   = entry[@"data_offsets"];
            if (![rawDtype isKindOfClass:[NSString class]] ||
                ![rawShape isKindOfClass:[NSArray class]] ||
                ![rawOff isKindOfClass:[NSArray class]]) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: malformed tensor metadata for %s\n", name.UTF8String);
                return -10;
            }
            NSString *dtype = (NSString *)rawDtype;
            NSArray *shapeArr = (NSArray *)rawShape;
            NSArray *offArr = (NSArray *)rawOff;
            if (shapeArr.count == 0 || shapeArr.count > 4 || offArr.count != 2) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: invalid tensor shape/offsets count for %s\n", name.UTF8String);
                return -10;
            }

            uint64_t srcElemBytes = df2_dtype_elem_bytes(dtype);
            if (srcElemBytes == 0u) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: unsupported dtype %s for %s\n",
                        dtype.UTF8String, name.UTF8String);
                return -10;
            }

            Df2PlanItem *it = &plan[i];
            it->name = name;
            it->srcDtype = dtype;
            it->ndim = (uint32_t)shapeArr.count;

            uint64_t srcElems = 1u;
            for (uint32_t d = 0; d < it->ndim; d++) {
                uint64_t dim = 0u;
                if (!df2_parse_json_u64(shapeArr[d], &dim, NO)) {
                    free(plan);
                    munmap((void *)stMap, stSize);
                    fprintf(stderr, "malm convert-dflash2: invalid shape dim for %s\n", name.UTF8String);
                    return -10;
                }
                it->srcShape[d] = dim;
                it->shape[d] = dim;
                if (__builtin_mul_overflow(srcElems, dim, &srcElems)) {
                    free(plan);
                    munmap((void *)stMap, stSize);
                    fprintf(stderr, "malm convert-dflash2: source element count overflow for %s\n", name.UTF8String);
                    return -10;
                }
            }

            uint64_t srcBytes = 0u;
            if (__builtin_mul_overflow(srcElems, srcElemBytes, &srcBytes)) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: source byte size overflow for %s\n", name.UTF8String);
                return -10;
            }

            if (!df2_parse_json_u64(offArr[0], &it->srcOff0, YES) ||
                !df2_parse_json_u64(offArr[1], &it->srcOff1, YES)) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: invalid data_offsets for %s\n", name.UTF8String);
                return -12;
            }
            if (it->srcOff0 > it->srcOff1 ||
                it->srcOff1 > (uint64_t)stSize - dataBase ||
                (it->srcOff1 - it->srcOff0) != srcBytes) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: out-of-range or mismatched tensor offset for %s\n",
                        name.UTF8String);
                return -12;
            }

            it->isCodebook = df2_is_codebook(name);
            if (it->isCodebook) {
                BOOL isFloatDtype = [dtype isEqualToString:@"BF16"] ||
                                    [dtype isEqualToString:@"F16"] ||
                                    [dtype isEqualToString:@"F32"];
                if (!isFloatDtype ||
                    it->ndim != 2u ||
                    it->srcShape[0] < (uint64_t)(DF2_NARROW_SPEC_START + DF2_NARROW_SPEC_COUNT) ||
                    it->srcShape[1] == 0u) {
                    free(plan);
                    munmap((void *)stMap, stSize);
                    fprintf(stderr, "malm convert-dflash2: unexpected codebook shape/dtype for %s\n", name.UTF8String);
                    return -11;
                }
                it->shape[0] = (uint64_t)(DF2_NARROW_BASE_VOCAB + DF2_NARROW_SPEC_COUNT);
            }

            uint64_t ne = 1u;
            for (uint32_t d = 0; d < it->ndim; d++) {
                if (__builtin_mul_overflow(ne, it->shape[d], &ne)) {
                    free(plan);
                    munmap((void *)stMap, stSize);
                    fprintf(stderr, "malm convert-dflash2: target element count overflow for %s\n", name.UTF8String);
                    return -10;
                }
            }
            it->nElems = ne;
            it->ggmlType = df2_choose_ggml_type(name, dtype, it->shape, it->ndim);

            uint64_t workBytes = 0u;
            if (__builtin_mul_overflow(ne, (uint64_t)sizeof(float), &workBytes) ||
                !df2_payload_size_checked(ne, it->ggmlType, &it->byteLen)) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: target byte size overflow for %s\n", name.UTF8String);
                return -10;
            }
            if (curOff > UINT64_MAX - (DF2_GGUF_ALIGN - 1u)) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: output offset overflow for %s\n", name.UTF8String);
                return -10;
            }
            curOff = df2_align_up(curOff, DF2_GGUF_ALIGN);
            it->dstOffset = curOff;
            if (__builtin_add_overflow(curOff, it->byteLen, &curOff)) {
                free(plan);
                munmap((void *)stMap, stSize);
                fprintf(stderr, "malm convert-dflash2: output byte size overflow for %s\n", name.UTF8String);
                return -10;
            }
        }

        // Build GGUF v3 header (exact 31 KVs matching tools/convert_dflash2.py)
        NSDictionary *dfl = [cfg[@"dflash_config"] isKindOfClass:[NSDictionary class]]
            ? cfg[@"dflash_config"] : @{};
        uint32_t fullVocab = df2_cfg_u32(cfg, @"vocab_size", 248320u);
        uint32_t cbVocab   = DF2_NARROW_BASE_VOCAB + DF2_NARROW_SPEC_COUNT;
        uint32_t headDim   = df2_cfg_u32(cfg, @"head_dim", 128u);

        uint32_t defaultTargetIds[5] = {19u, 23u, 27u, 31u, 35u};
        uint32_t targetIds[16];
        uint64_t nTargetIds = 5u;
        memcpy(targetIds, defaultTargetIds, sizeof(defaultTargetIds));
        if ([dfl[@"target_layer_ids"] isKindOfClass:[NSArray class]]) {
            NSArray *arr = dfl[@"target_layer_ids"];
            if (arr.count > 0 && arr.count <= 16) {
                uint32_t tmpIds[16];
                BOOL allValid = YES;
                for (NSUInteger k = 0; k < arr.count; k++) {
                    uint64_t tid = 0u;
                    if (!df2_parse_json_u64(arr[k], &tid, YES) || tid > UINT32_MAX) {
                        allValid = NO;
                        break;
                    }
                    tmpIds[k] = (uint32_t)tid;
                }
                if (allValid) {
                    nTargetIds = (uint64_t)arr.count;
                    memcpy(targetIds, tmpIds, (size_t)nTargetIds * sizeof(uint32_t));
                }
            }
        }

        NSMutableData *hdr = [NSMutableData dataWithCapacity:16384];
        df2_buf_u32(hdr, DF2_GGUF_MAGIC);
        df2_buf_u32(hdr, DF2_GGUF_VERSION);
        df2_buf_u64(hdr, (uint64_t)nTensors);
        df2_buf_u64(hdr, 31u);

        df2_kv_str(hdr,  "general.architecture", "qwen4_dflash2");
        df2_kv_str(hdr,  "general.name", "Qwen4-35B-A3B-DFlash2");
        df2_kv_u32(hdr,  "general.file_type", 15u);
        df2_kv_u32(hdr,  "general.quantization_version", 2u);
        df2_kv_u32(hdr,  "general.alignment", DF2_GGUF_ALIGN);
        df2_kv_u32(hdr,  "qwen4_dflash2.block_count", df2_cfg_u32(cfg, @"num_hidden_layers", 5u));
        df2_kv_u32(hdr,  "qwen4_dflash2.embedding_length", df2_cfg_u32(cfg, @"hidden_size", 2048u));
        df2_kv_u32(hdr,  "qwen4_dflash2.feed_forward_length", df2_cfg_u32(cfg, @"intermediate_size", 6144u));
        df2_kv_u32(hdr,  "qwen4_dflash2.context_length", df2_cfg_u32(cfg, @"max_position_embeddings", 1048576u));
        df2_kv_u32(hdr,  "qwen4_dflash2.vocab_size", fullVocab);
        df2_kv_u32(hdr,  "qwen4_dflash2.attention.head_count", df2_cfg_u32(cfg, @"num_attention_heads", 16u));
        df2_kv_u32(hdr,  "qwen4_dflash2.attention.head_count_kv", df2_cfg_u32(cfg, @"num_key_value_heads", 2u));
        df2_kv_u32(hdr,  "qwen4_dflash2.attention.key_length", headDim);
        df2_kv_u32(hdr,  "qwen4_dflash2.attention.sliding_window", df2_cfg_u32(cfg, @"sliding_window", 2048u));
        df2_kv_bool(hdr, "qwen4_dflash2.attention.is_causal", df2_cfg_bool(cfg, @"is_causal", YES));
        df2_kv_f32(hdr,  "qwen4_dflash2.attention.layer_norm_rms_epsilon", df2_cfg_f32(cfg, @"rms_norm_eps", 1e-6f));
        df2_kv_u32(hdr,  "qwen4_dflash2.rope.dimension_count", headDim);
        df2_kv_f32(hdr,  "qwen4_dflash2.rope.freq_base", df2_cfg_f32(cfg, @"rope_theta", 1e7f));
        df2_kv_bool(hdr, "qwen4_dflash2.rope.is_neox_style", df2_cfg_bool(cfg, @"rope_is_neox_style", YES));
        df2_kv_u32(hdr,  "dflash2.block_size", df2_cfg_u32(dfl, @"block_size", 8u));
        df2_kv_u32(hdr,  "dflash2.mask_token_id", df2_cfg_u32(dfl, @"mask_token_id", 248077u));
        df2_kv_u32_array(hdr, "dflash2.target_layer_ids", targetIds, nTargetIds);
        df2_kv_u32(hdr,  "dflash2.conv_kernel_size", df2_cfg_u32(dfl, @"conv_kernel_size", 2u));
        df2_kv_u32(hdr,  "dflash2.conv_group_size", df2_cfg_u32(dfl, @"conv_group_size", 16u));
        df2_kv_u32(hdr,  "dflash2.selector_rank", df2_cfg_u32(dfl, @"selector_rank", 256u));
        df2_kv_u32(hdr,  "dflash2.selector_top_k", df2_cfg_u32(dfl, @"selector_top_k", 16u));
        df2_kv_f32(hdr,  "dflash2.output_multiplier", df2_cfg_f32(dfl, @"output_multiplier", 1.0f));
        df2_kv_u32(hdr,  "dflash2.codebook_vocab_size", cbVocab);
        df2_kv_u32(hdr,  "dflash2.narrow_base_vocab", DF2_NARROW_BASE_VOCAB);
        df2_kv_u32(hdr,  "dflash2.narrow_spec_start", DF2_NARROW_SPEC_START);
        df2_kv_u32(hdr,  "dflash2.narrow_spec_count", DF2_NARROW_SPEC_COUNT);

        for (NSUInteger i = 0; i < nTensors; i++) {
            const Df2PlanItem *it = &plan[i];
            df2_buf_str(hdr, it->name.UTF8String);
            df2_buf_u32(hdr, it->ndim);
            for (int d = (int)it->ndim - 1; d >= 0; d--) {
                df2_buf_u64(hdr, it->shape[d]);
            }
            df2_buf_u32(hdr, it->ggmlType);
            df2_buf_u64(hdr, it->dstOffset);
        }

        uint64_t dataOffset = df2_align_up((uint64_t)hdr.length, DF2_GGUF_ALIGN);
        if (dataOffset > (uint64_t)hdr.length) {
            uint8_t zeros[DF2_GGUF_ALIGN] = {0};
            df2_buf_append(hdr, zeros, (size_t)(dataOffset - (uint64_t)hdr.length));
        }

        NSString *parentDir = [outPath stringByDeletingLastPathComponent];
        if (parentDir.length > 0) {
            [[NSFileManager defaultManager] createDirectoryAtPath:parentDir
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];
        }
        NSString *tmpTmpl = [NSString stringWithFormat:@"%@.tmp.XXXXXX", outPath];
        char *tmpBuf = strdup(tmpTmpl.UTF8String);
        if (!tmpBuf) {
            free(plan);
            munmap((void *)stMap, stSize);
            return -13;
        }
        int outFd = mkstemp(tmpBuf);
        if (outFd < 0) {
            fprintf(stderr, "malm convert-dflash2: cannot create %s: %s\n",
                    tmpBuf, strerror(errno));
            free(tmpBuf);
            free(plan);
            munmap((void *)stMap, stSize);
            return -13;
        }
        (void)fchmod(outFd, 0644);
        NSString *tmpPath = [NSString stringWithUTF8String:tmpBuf];
        free(tmpBuf);

        NSDate *t0 = [NSDate date];
        BOOL ok = df2_write_all(outFd, hdr.bytes, hdr.length);
        uint64_t writtenRel = 0u;
        uint8_t padZeros[DF2_GGUF_ALIGN] = {0};
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        double minCosQ4 = 1.0, minCosQ8 = 1.0;

        for (NSUInteger i = 0; ok && i < nTensors; i++) {
            const Df2PlanItem *it = &plan[i];
            if (it->dstOffset > writtenRel) {
                uint64_t pad = it->dstOffset - writtenRel;
                ok = df2_write_all(outFd, padZeros, (size_t)pad);
                writtenRel = it->dstOffset;
                if (!ok) break;
            }

            const uint8_t *srcRaw = stMap + dataBase + it->srcOff0;
            uint64_t nElems = it->nElems;

            if (it->ggmlType == DF2_GGML_I32) {
                int32_t *outI32 = (int32_t *)malloc((size_t)(nElems * 4u));
                if (!outI32) { ok = NO; break; }
                if ([it->srcDtype isEqualToString:@"I64"]) {
                    for (uint64_t k = 0; k < nElems; k++) {
                        int64_t v = 0;
                        memcpy(&v, srcRaw + k * sizeof(int64_t), sizeof(v));
                        if (v < (int64_t)INT32_MIN || v > (int64_t)INT32_MAX) {
                            fprintf(stderr, "malm convert-dflash2: I64 value %lld out of I32 range on %s\n",
                                    (long long)v, it->name.UTF8String);
                            ok = NO;
                            break;
                        }
                        outI32[k] = (int32_t)v;
                    }
                } else {
                    memcpy(outI32, srcRaw, (size_t)(nElems * 4u));
                }
                if (ok) ok = df2_write_all(outFd, outI32, (size_t)(nElems * 4u));
                free(outI32);
                if (ok) writtenRel += it->byteLen;
                continue;
            }

            // Decode source tensor (applying narrow codebook slice if needed) into float32
            float *fbuf = (float *)malloc((size_t)(nElems * sizeof(float)));
            if (!fbuf) { ok = NO; break; }

            BOOL isBF16 = [it->srcDtype isEqualToString:@"BF16"];
            BOOL isF16  = [it->srcDtype isEqualToString:@"F16"];
            BOOL isF32  = [it->srcDtype isEqualToString:@"F32"];
            if (!isBF16 && !isF16 && !isF32) {
                free(fbuf);
                fprintf(stderr, "malm convert-dflash2: unsupported dtype %s on %s\n",
                        it->srcDtype.UTF8String, it->name.UTF8String);
                ok = NO;
                break;
            }

            if (it->isCodebook) {
                uint64_t cols = it->shape[1];
                uint64_t baseRows = DF2_NARROW_BASE_VOCAB;
                uint64_t specStart = DF2_NARROW_SPEC_START;
                uint64_t specRows = DF2_NARROW_SPEC_COUNT;
                if (isBF16) {
                    uint64_t baseCount = baseRows * cols;
                    uint64_t specCount = specRows * cols;
                    for (uint64_t k = 0; k < baseCount; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcRaw + k * sizeof(uint16_t), sizeof(bits));
                        fbuf[k] = df2_bf16_bits_to_f32(bits);
                    }
                    const uint8_t *srcSpec = srcRaw + (specStart * cols) * sizeof(uint16_t);
                    float *dstSpec = fbuf + baseCount;
                    for (uint64_t k = 0; k < specCount; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcSpec + k * sizeof(uint16_t), sizeof(bits));
                        dstSpec[k] = df2_bf16_bits_to_f32(bits);
                    }
                } else if (isF16) {
                    uint64_t baseCount = baseRows * cols;
                    uint64_t specCount = specRows * cols;
                    for (uint64_t k = 0; k < baseCount; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcRaw + k * sizeof(uint16_t), sizeof(bits));
                        fbuf[k] = df2_f16_bits_to_f32(bits);
                    }
                    const uint8_t *srcSpec = srcRaw + (specStart * cols) * sizeof(uint16_t);
                    float *dstSpec = fbuf + baseCount;
                    for (uint64_t k = 0; k < specCount; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcSpec + k * sizeof(uint16_t), sizeof(bits));
                        dstSpec[k] = df2_f16_bits_to_f32(bits);
                    }
                } else {
                    memcpy(fbuf, srcRaw, (size_t)(baseRows * cols * sizeof(float)));
                    memcpy(fbuf + baseRows * cols, srcRaw + (specStart * cols) * sizeof(float),
                           (size_t)(specRows * cols * sizeof(float)));
                }
            } else {
                if (isBF16) {
                    for (uint64_t k = 0; k < nElems; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcRaw + k * sizeof(uint16_t), sizeof(bits));
                        fbuf[k] = df2_bf16_bits_to_f32(bits);
                    }
                } else if (isF16) {
                    for (uint64_t k = 0; k < nElems; k++) {
                        uint16_t bits = 0;
                        memcpy(&bits, srcRaw + k * sizeof(uint16_t), sizeof(bits));
                        fbuf[k] = df2_f16_bits_to_f32(bits);
                    }
                } else {
                    memcpy(fbuf, srcRaw, (size_t)(nElems * sizeof(float)));
                }
            }

            if (it->ggmlType == DF2_GGML_F32) {
                ok = df2_write_all(outFd, fbuf, (size_t)it->byteLen);
                free(fbuf);
                writtenRel += it->byteLen;
                continue;
            }

            uint8_t *payload = (uint8_t *)malloc((size_t)it->byteLen);
            if (!payload) { free(fbuf); ok = NO; break; }

            if (it->ggmlType == DF2_GGML_Q8_0) {
                uint64_t nb = nElems / 32u;
                size_t chunk = 2048u;
                size_t nChunks = (size_t)((nb + chunk - 1u) / chunk);
                dispatch_apply(nChunks, q, ^(size_t c) {
                    uint64_t b0 = (uint64_t)c * chunk;
                    uint64_t b1 = b0 + chunk;
                    if (b1 > nb) b1 = nb;
                    for (uint64_t b = b0; b < b1; b++) {
                        df2_encode_q8_0_block(fbuf + b * 32u, payload + b * 34u);
                    }
                });
                if (doVerify) {
                    double cos = df2_verify_q8_0(fbuf, payload, nElems);
                    if (isnan(cos) || cos < minCosQ8) minCosQ8 = cos;
                    if (!(cos > 0.9999)) {
                        fprintf(stderr, "malm convert-dflash2: Q8_0 verification failed on %s (cos=%.6f)\n",
                                it->name.UTF8String, cos);
                        ok = NO;
                    }
                }
            } else if (it->ggmlType == DF2_GGML_Q4_K) {
                uint64_t nsb = nElems / 256u;
                size_t chunk = 256u;
                size_t nChunks = (size_t)((nsb + chunk - 1u) / chunk);
                dispatch_apply(nChunks, q, ^(size_t c) {
                    uint64_t b0 = (uint64_t)c * chunk;
                    uint64_t b1 = b0 + chunk;
                    if (b1 > nsb) b1 = nsb;
                    for (uint64_t b = b0; b < b1; b++) {
                        df2_encode_q4_k_superblock(fbuf + b * 256u, payload + b * 144u);
                    }
                });
                if (doVerify) {
                    double cos = df2_verify_q4_k(fbuf, payload, nElems);
                    if (isnan(cos) || cos < minCosQ4) minCosQ4 = cos;
                    if (!(cos > 0.995)) {
                        fprintf(stderr, "malm convert-dflash2: Q4_K verification failed on %s (cos=%.6f)\n",
                                it->name.UTF8String, cos);
                        ok = NO;
                    }
                }
            }

            if (ok) {
                ok = df2_write_all(outFd, payload, (size_t)it->byteLen);
                writtenRel += it->byteLen;
            }
            free(payload);
            free(fbuf);
        }

        if (ok && fsync(outFd) != 0) {
            fprintf(stderr, "malm convert-dflash2: fsync failed for %s: %s\n",
                    tmpPath.UTF8String, strerror(errno));
            ok = NO;
        }
        int closeRc = close(outFd);
        if (ok && closeRc != 0) {
            fprintf(stderr, "malm convert-dflash2: close failed for %s: %s\n",
                    tmpPath.UTF8String, strerror(errno));
            ok = NO;
        }
        free(plan);
        munmap((void *)stMap, stSize);

        if (!ok) {
            unlink(tmpPath.UTF8String);
            return -14;
        }
        if (rename(tmpPath.UTF8String, outPath.UTF8String) != 0) {
            fprintf(stderr, "malm convert-dflash2: rename failed: %s\n", strerror(errno));
            unlink(tmpPath.UTF8String);
            return -15;
        }

        double elapsed = -[t0 timeIntervalSinceNow];
        uint64_t totalBytes = dataOffset + writtenRel;
        if (doVerify) {
            printf("malm: converted DFlash2 -> %s (%.2f MiB, %lu tensors, Q4_K min cos=%.6f, Q8_0 min cos=%.6f) in %.2fs\n",
                   outPath.UTF8String, (double)totalBytes / 1048576.0,
                   (unsigned long)nTensors, minCosQ4, minCosQ8, elapsed);
        } else {
            printf("malm: converted DFlash2 -> %s (%.2f MiB, %lu tensors) in %.2fs\n",
                   outPath.UTF8String, (double)totalBytes / 1048576.0,
                   (unsigned long)nTensors, elapsed);
        }
        fflush(stdout);
        return 0;
    }
}

// ============================================================================
// Native Model Fetcher (`malm fetch`):
//   Uses `hf` if present (Xet multi-stream), else `huggingface-cli`,
//   else built-in macOS `/usr/bin/curl -fL -C -` with atomic `.part` rename.
//   Auto-converts DFlash2 natively via malm_io_convert_dflash2 (zero Python).
// ============================================================================

static NSString *df2_find_executable(NSString *name) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *pathEnv = NSProcessInfo.processInfo.environment[@"PATH"];
    NSMutableArray<NSString *> *dirs = [NSMutableArray array];
    if (pathEnv.length > 0) {
        [dirs addObjectsFromArray:[pathEnv componentsSeparatedByString:@":"]];
    }
    [dirs addObject:@"/opt/homebrew/bin"];
    [dirs addObject:@"/usr/local/bin"];
    [dirs addObject:@"/usr/bin"];
    for (NSString *d in dirs) {
        if (d.length == 0) continue;
        NSString *cand = [d stringByAppendingPathComponent:name];
        if ([fm isExecutableFileAtPath:cand]) return cand;
    }
    return nil;
}

static int df2_run_tool_env(NSString *exe, NSArray<NSString *> *args, NSDictionary<NSString *, NSString *> *extraEnv) {
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:exe];
    task.arguments = args;
    if (extraEnv.count > 0) {
        NSMutableDictionary<NSString *, NSString *> *env =
            [NSProcessInfo.processInfo.environment mutableCopy];
        for (NSString *k in extraEnv) {
            if (!env[k]) env[k] = extraEnv[k];
        }
        task.environment = env;
    }
    task.standardInput  = [NSFileHandle fileHandleWithStandardInput];
    task.standardOutput = [NSFileHandle fileHandleWithStandardOutput];
    task.standardError  = [NSFileHandle fileHandleWithStandardError];
    NSError *err = nil;
    if (![task launchAndReturnError:&err]) {
        fprintf(stderr, "malm fetch: failed to launch %s: %s\n",
                exe.UTF8String, err.localizedDescription.UTF8String);
        return -1;
    }
    [task waitUntilExit];
    if (task.terminationReason != NSTaskTerminationReasonExit) {
        return -128 - (int)task.terminationStatus;
    }
    return task.terminationStatus;
}

static int df2_run_tool(NSString *exe, NSArray<NSString *> *args) {
    return df2_run_tool_env(exe, args, nil);
}

static uint64_t df2_available_bytes(NSString *path) {
    NSString *probe = path;
    NSFileManager *fm = [NSFileManager defaultManager];
    while (probe.length > 1 && ![fm fileExistsAtPath:probe]) {
        NSString *parent = [probe stringByDeletingLastPathComponent];
        if ([parent isEqualToString:probe]) break;
        probe = parent;
    }
    struct statvfs st;
    if (statvfs(probe.UTF8String, &st) != 0) return 0u;
    return (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
}

typedef enum {
    DF2_FILE_ANY = 0,
    DF2_FILE_GGUF,
    DF2_FILE_SAFETENSORS,
} Df2FileKind;

static Df2FileKind df2_file_kind_for_path(NSString *path) {
    NSString *lower = path.lowercaseString;
    if ([lower hasSuffix:@".gguf"]) return DF2_FILE_GGUF;
    if ([lower hasSuffix:@".safetensors"]) return DF2_FILE_SAFETENSORS;
    return DF2_FILE_ANY;
}

static BOOL df2_read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = read(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            return NO;
        }
        if (n == 0) return NO;
        p += (size_t)n;
        rem -= (size_t)n;
    }
    return YES;
}

static BOOL df2_valid_file_as(NSString *path, Df2FileKind kind) {
    int fd = open(path.UTF8String, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return NO;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return NO;
    }
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0 && (fl & O_NONBLOCK)) (void)fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    BOOL ok = YES;
    if (kind == DF2_FILE_GGUF) {
        if (st.st_size < 24) {
            ok = NO;
        } else {
            uint8_t hdr[4];
            ok = df2_read_exact(fd, hdr, sizeof(hdr));
            if (ok) {
                uint32_t magic = 0;
                memcpy(&magic, hdr, sizeof(magic));
                ok = (magic == DF2_GGUF_MAGIC);
            }
        }
    } else if (kind == DF2_FILE_SAFETENSORS) {
        if (st.st_size < 16) {
            ok = NO;
        } else {
            uint8_t hdr[9];
            ok = df2_read_exact(fd, hdr, sizeof(hdr));
            if (ok) {
                uint64_t hdrLen = 0;
                memcpy(&hdrLen, hdr, sizeof(hdrLen));
                ok = (hdrLen > 0u && hdrLen <= (uint64_t)st.st_size - 8u && hdr[8] == '{');
            }
        }
    }
    close(fd);
    return ok;
}

static BOOL df2_valid_file(NSString *path) {
    return df2_valid_file_as(path, df2_file_kind_for_path(path));
}

static BOOL df2_file_exists(NSString *path) {
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && S_ISREG(st.st_mode));
}

static BOOL df2_touch_marker(NSString *path) {
    int fd = open(path.UTF8String, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return NO;
    BOOL ok = df2_write_all(fd, "1\n", 2);
    if (close(fd) != 0) ok = NO;
    return ok;
}

static NSString *df2_escape_curl_config_value(NSString *s) {
    NSMutableString *out = [NSMutableString stringWithCapacity:s.length + 8];
    for (NSUInteger i = 0; i < s.length; ++i) {
        unichar c = [s characterAtIndex:i];
        if (c == '\r' || c == '\n') continue;
        if (c == '\\' || c == '"') [out appendString:@"\\"];
        [out appendFormat:@"%C", c];
    }
    return out;
}

static int df2_run_curl(NSString *url, NSString *partPath, BOOL allowResume, int *outHttpCode) {
    if (outHttpCode) *outHttpCode = 0;
    NSMutableArray<NSString *> *args = [NSMutableArray arrayWithObject:@"-fL"];
    if (allowResume) {
        [args addObjectsFromArray:@[@"-C", @"-"]];
    }
    [args addObjectsFromArray:@[@"--retry", @"3", @"--retry-delay", @"2", @"--progress-bar",
                                @"-w", @"%{http_code}"]];
    NSString *hfToken = NSProcessInfo.processInfo.environment[@"HF_TOKEN"];
    NSData *cfgData = nil;
    if (hfToken.length > 0) {
        // Pass HF_TOKEN via curl -K - stdin config so it never appears in process argv (`ps`).
        NSString *escaped = df2_escape_curl_config_value(hfToken);
        NSString *cfgLine = [NSString stringWithFormat:@"header = \"Authorization: Bearer %@\"\n", escaped];
        cfgData = [cfgLine dataUsingEncoding:NSUTF8StringEncoding];
        [args addObjectsFromArray:@[@"-K", @"-"]];
    }
    [args addObjectsFromArray:@[@"-o", partPath, url]];

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/usr/bin/curl"];
    task.arguments = args;
    NSPipe *inPipe = nil;
    if (cfgData) {
        inPipe = [NSPipe pipe];
        task.standardInput = inPipe;
    } else {
        task.standardInput = [NSFileHandle fileHandleWithNullDevice];
    }
    NSPipe *outPipe = [NSPipe pipe];
    task.standardOutput = outPipe;
    task.standardError = [NSFileHandle fileHandleWithStandardError];

    NSError *err = nil;
    if (![task launchAndReturnError:&err]) {
        fprintf(stderr, "malm fetch: failed to launch /usr/bin/curl: %s\n",
                err.localizedDescription.UTF8String);
        return -1;
    }
    if (inPipe && cfgData) {
        [inPipe.fileHandleForWriting writeData:cfgData];
        [inPipe.fileHandleForWriting closeFile];
    }
    NSData *statusData = [outPipe.fileHandleForReading readDataToEndOfFile];
    [task waitUntilExit];
    if (outHttpCode && statusData.length > 0) {
        NSString *codeStr = [[NSString alloc] initWithData:statusData encoding:NSUTF8StringEncoding];
        if (codeStr.length > 0) {
            *outHttpCode = [codeStr intValue];
        }
    }
    if (task.terminationReason != NSTaskTerminationReasonExit) {
        return -128 - (int)task.terminationStatus;
    }
    return task.terminationStatus;
}

static int df2_curl_file(NSString *repo, NSString *relPath, NSString *destDir) {
    NSString *destPath = [destDir stringByAppendingPathComponent:relPath];
    Df2FileKind kind = df2_file_kind_for_path(destPath);
    if (df2_valid_file_as(destPath, kind)) {
        printf("malm fetch: already present %s\n", destPath.UTF8String);
        fflush(stdout);
        return 0;
    }
    NSString *parent = [destPath stringByDeletingLastPathComponent];
    [[NSFileManager defaultManager] createDirectoryAtPath:parent
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:nil];
    NSString *partPath = [destPath stringByAppendingString:@".part"];
    NSString *url = [NSString stringWithFormat:@"https://huggingface.co/%@/resolve/main/%@", repo, relPath];
    printf("malm fetch: downloading %s -> %s\n", relPath.UTF8String, destPath.UTF8String);
    fflush(stdout);

    struct stat partSt;
    BOOL partExistedBefore = (lstat(partPath.UTF8String, &partSt) == 0);
    int httpCode = 0;
    int rc = df2_run_curl(url, partPath, YES, &httpCode);
    if ((rc == 33 || (rc == 22 && httpCode == 416)) &&
        (partExistedBefore || (stat(partPath.UTF8String, &partSt) == 0 && partSt.st_size > 0))) {
        fprintf(stderr,
                "malm fetch: curl range/resume error (rc=%d, http=%d) with %s; removing partial file and retrying from byte 0\n",
                rc, httpCode, partPath.UTF8String);
        unlink(partPath.UTF8String);
        httpCode = 0;
        rc = df2_run_curl(url, partPath, NO, &httpCode);
    }
    if (rc != 0) {
        fprintf(stderr, "malm fetch: curl failed (%d) for %s\n", rc, url.UTF8String);
        return rc;
    }
    if (!df2_valid_file_as(partPath, kind)) {
        fprintf(stderr, "malm fetch: downloaded file %s failed header validation; removing corrupt file\n",
                partPath.UTF8String);
        unlink(partPath.UTF8String);
        return -22;
    }
    if (rename(partPath.UTF8String, destPath.UTF8String) != 0) {
        fprintf(stderr, "malm fetch: rename failed for %s: %s\n", destPath.UTF8String, strerror(errno));
        return -1;
    }
    return 0;
}

// flags:
//   bit 0 (1): skip Vision (mmproj-F16.gguf)
//   bit 1 (2): skip DFlash2
//   bit 2 (4): keep model.safetensors after converting dflash2-q4_k.gguf
//   bit 3 (8): dry-run (print plan without downloading or converting)
int32_t malm_io_fetch_models(
    const uint8_t *dest_dir_bytes, uint64_t dest_dir_len,
    const uint8_t *quant_bytes, uint64_t quant_len,
    uint32_t flags
) {
    @autoreleasepool {
        BOOL noVision        = ((flags & 1u) != 0u);
        BOOL noDflash        = ((flags & 2u) != 0u);
        BOOL keepSafetensors = ((flags & 4u) != 0u);
        BOOL dryRun          = ((flags & 8u) != 0u);

        NSString *destRoot = nil;
        if (dest_dir_bytes && dest_dir_len > 0) {
            if (memchr(dest_dir_bytes, '\0', (size_t)dest_dir_len) != NULL) {
                fprintf(stderr, "malm fetch: invalid destination directory\n");
                return -1;
            }
            destRoot = [[NSString alloc] initWithBytes:dest_dir_bytes
                                                length:(NSUInteger)dest_dir_len
                                              encoding:NSUTF8StringEncoding];
            if (!destRoot) {
                fprintf(stderr, "malm fetch: invalid UTF-8 destination directory\n");
                return -20;
            }
        } else {
            destRoot = [NSHomeDirectory() stringByAppendingPathComponent:
                        @"Library/Application Support/Malm/models"];
        }
        NSString *quant = nil;
        if (quant_bytes && quant_len > 0) {
            quant = [[NSString alloc] initWithBytes:quant_bytes
                                             length:(NSUInteger)quant_len
                                           encoding:NSUTF8StringEncoding];
            if (!quant) {
                fprintf(stderr, "malm fetch: invalid UTF-8 quant name\n");
                return -21;
            }
        } else {
            quant = @"UD-IQ4_XS";
        }

        // Malm's fused Metal 3.1 kernels & auto-discovery are specialized for UD-IQ4_XS.
        // Reject unsupported quant names up front rather than downloading 20+ GB that cannot be served.
        if (![quant isEqualToString:@"UD-IQ4_XS"]) {
            fprintf(stderr,
                    "malm fetch: unsupported quant '%s' — Malm's fused Metal 3.1 kernels require UD-IQ4_XS\n",
                    quant.UTF8String);
            return -21;
        }

        NSString *modelDir       = [destRoot stringByAppendingPathComponent:@"Qwen4-35B-A3B"];
        NSString *dflashDir      = [destRoot stringByAppendingPathComponent:@"Qwen4-35B-A3B-DFlash2"];
        NSString *dflashOut      = [dflashDir stringByAppendingPathComponent:@"dflash2-q4_k.gguf"];
        NSString *dflashSt       = [dflashDir stringByAppendingPathComponent:@"model.safetensors"];
        NSString *dflashStMarker = [dflashDir stringByAppendingPathComponent:@".malm-fetch-temp-safetensors"];

        // Default to built-in macOS curl (zero duplicate ~/.cache/huggingface/xet bloat,
        // half the CPU, atomic .part resume). Opt into `hf` via MALM_FETCH_BACKEND=hf
        // (with Xet chunk caching disabled by default to prevent +12 GiB disk spikes).
        NSString *reqBackend = NSProcessInfo.processInfo.environment[@"MALM_FETCH_BACKEND"];
        BOOL wantHf = ([reqBackend isEqualToString:@"hf"] || [reqBackend isEqualToString:@"huggingface-cli"]);
        NSString *hfExe = wantHf ? df2_find_executable(@"hf") : nil;
        NSString *hfCliExe = (wantHf && !hfExe) ? df2_find_executable(@"huggingface-cli") : nil;
        const char *backend = hfExe ? "hf" : (hfCliExe ? "huggingface-cli" : "curl");
        NSDictionary<NSString *, NSString *> *hfNoXetEnv = @{
            @"HF_HUB_DISABLE_XET": @"1",
            @"HF_XET_CHUNK_CACHE_SIZE_BYTES": @"0",
        };

        printf("malm fetch: destination = %s\n", destRoot.UTF8String);
        printf("malm fetch: downloader  = %s | quant = %s | vision = %s | dflash2 = %s\n",
               backend, quant.UTF8String, noVision ? "off" : "on", noDflash ? "off" : "on");
        fflush(stdout);

        // Estimate remaining bytes to download & warn early if free disk space is tight.
        uint64_t needBytes = 0u;
        if ([quant isEqualToString:@"UD-IQ4_XS"]) {
            NSString *s1 = [modelDir stringByAppendingPathComponent:
                            @"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"];
            NSString *s2 = [modelDir stringByAppendingPathComponent:
                            @"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"];
            if (!df2_valid_file(s1)) needBytes += 20500000000ull;
            if (!df2_valid_file(s2)) needBytes += 11500000000ull;
        }
        if (!noVision && !df2_valid_file([modelDir stringByAppendingPathComponent:@"mmproj-F16.gguf"])) {
            needBytes += 900000000ull;
        }
        if (!noDflash && !df2_valid_file(dflashOut)) {
            needBytes += 1050000000ull; // 790 MB safetensors + 202 MB GGUF peak during conversion
        }
        uint64_t availBytes = df2_available_bytes(destRoot);
        if (needBytes > 0u && availBytes > 0u && availBytes < needBytes + (1024ull * 1024ull * 1024ull)) {
            fprintf(stderr, "malm fetch: warning: %.1f GiB free, ~%.1f GiB needed for remaining files\n",
                    (double)availBytes / 1073741824.0, (double)needBytes / 1073741824.0);
        }

        if (dryRun) {
            printf("  [1] unsloth/Qwen4-35B-A3B-GGUF (%s/*.gguf%s) -> %s\n",
                   quant.UTF8String, noVision ? "" : ", mmproj-F16.gguf", modelDir.UTF8String);
            if (!noDflash) {
                if (df2_valid_file(dflashOut)) {
                    printf("  [2] DFlash2 already present at %s (would skip)\n", dflashOut.UTF8String);
                } else {
                    BOOL stValid = df2_valid_file(dflashSt);
                    BOOL markerExists = df2_file_exists(dflashStMarker);
                    BOOL ownedByFetch = (!stValid || markerExists);
                    printf("  [2] incoai/Qwen4-35B-A3B-DFlash2 -> native Q4_K/Q8_0 GGUF at %s%s\n",
                           dflashOut.UTF8String,
                           (keepSafetensors || !ownedByFetch)
                               ? " (preserves model.safetensors)"
                               : " (cleans up downloaded model.safetensors after convert)");
                }
            }
            fflush(stdout);
            return 0;
        }

        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:modelDir withIntermediateDirectories:YES attributes:nil error:nil];

        // 1. Download main Qwen4-35B-A3B shards (+ optional mmproj-F16.gguf)
        if (hfExe) {
            NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
                @"download", @"unsloth/Qwen4-35B-A3B-GGUF",
                @"--include", [NSString stringWithFormat:@"%@/*.gguf", quant]
            ]];
            if (!noVision) {
                [args addObjectsFromArray:@[@"--include", @"mmproj-F16.gguf"]];
            }
            [args addObjectsFromArray:@[@"--local-dir", modelDir]];
            int rc = df2_run_tool_env(hfExe, args, hfNoXetEnv);
            if (rc != 0) return rc;
        } else if (hfCliExe) {
            NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
                @"download", @"unsloth/Qwen4-35B-A3B-GGUF",
                @"--include", [NSString stringWithFormat:@"%@/*.gguf", quant]
            ]];
            if (!noVision) [args addObject:@"mmproj-F16.gguf"];
            [args addObjectsFromArray:@[@"--local-dir", modelDir]];
            int rc = df2_run_tool_env(hfCliExe, args, hfNoXetEnv);
            if (rc != 0) return rc;
        } else {
            NSArray<NSString *> *shardRelPaths = @[
                @"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                @"UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            ];
            for (NSString *rel in shardRelPaths) {
                int rc = df2_curl_file(@"unsloth/Qwen4-35B-A3B-GGUF", rel, modelDir);
                if (rc != 0) return rc;
            }
            if (!noVision) {
                int rc = df2_curl_file(@"unsloth/Qwen4-35B-A3B-GGUF", @"mmproj-F16.gguf", modelDir);
                if (rc != 0) return rc;
            }
        }

        // 2. Download & natively convert DFlash2 (unless --no-dflash or already converted)
        if (!noDflash) {
            if (df2_valid_file(dflashOut)) {
                printf("malm fetch: DFlash2 already present (%s)\n", dflashOut.UTF8String);
                fflush(stdout);
            } else {
                [fm createDirectoryAtPath:dflashDir withIntermediateDirectories:YES attributes:nil error:nil];
                NSString *cfgPath      = [dflashDir stringByAppendingPathComponent:@"config.json"];
                NSString *stPath       = dflashSt;
                NSString *stMarkerPath = dflashStMarker;
                BOOL cfgValidBefore    = df2_valid_file(cfgPath);
                BOOL stValidBefore     = df2_valid_file(stPath);
                BOOL markerExisted     = df2_file_exists(stMarkerPath);
                BOOL ownedByFetch      = (!stValidBefore || markerExisted);

                if (!cfgValidBefore || !stValidBefore) {
                    if (hfExe) {
                        if (!stValidBefore && !df2_touch_marker(stMarkerPath)) {
                            fprintf(stderr, "malm fetch: warning: cannot create temp marker %s: %s\n",
                                    stMarkerPath.UTF8String, strerror(errno));
                        }
                        NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
                            @"download", @"incoai/Qwen4-35B-A3B-DFlash2"
                        ]];
                        if (!cfgValidBefore) [args addObjectsFromArray:@[@"--include", @"config.json"]];
                        if (!stValidBefore)  [args addObjectsFromArray:@[@"--include", @"model.safetensors"]];
                        [args addObjectsFromArray:@[@"--local-dir", dflashDir]];
                        int rc = df2_run_tool_env(hfExe, args, hfNoXetEnv);
                        if (rc != 0) return rc;
                    } else if (hfCliExe) {
                        if (!stValidBefore && !df2_touch_marker(stMarkerPath)) {
                            fprintf(stderr, "malm fetch: warning: cannot create temp marker %s: %s\n",
                                    stMarkerPath.UTF8String, strerror(errno));
                        }
                        NSMutableArray<NSString *> *args = [NSMutableArray arrayWithArray:@[
                            @"download", @"incoai/Qwen4-35B-A3B-DFlash2", @"--include"
                        ]];
                        if (!cfgValidBefore) [args addObject:@"config.json"];
                        if (!stValidBefore)  [args addObject:@"model.safetensors"];
                        [args addObjectsFromArray:@[@"--local-dir", dflashDir]];
                        int rc = df2_run_tool_env(hfCliExe, args, hfNoXetEnv);
                        if (rc != 0) return rc;
                    } else {
                        if (!cfgValidBefore) {
                            int rc = df2_curl_file(@"incoai/Qwen4-35B-A3B-DFlash2", @"config.json", dflashDir);
                            if (rc != 0) return rc;
                        }
                        if (!stValidBefore) {
                            if (!df2_touch_marker(stMarkerPath)) {
                                fprintf(stderr, "malm fetch: warning: cannot create temp marker %s: %s\n",
                                        stMarkerPath.UTF8String, strerror(errno));
                            }
                            int rc = df2_curl_file(@"incoai/Qwen4-35B-A3B-DFlash2", @"model.safetensors", dflashDir);
                            if (rc != 0) return rc;
                        }
                    }
                }
                const char *dStr = dflashDir.UTF8String;
                const char *oStr = dflashOut.UTF8String;
                int32_t cv = malm_io_convert_dflash2(
                    (const uint8_t *)dStr, (uint64_t)strlen(dStr),
                    (const uint8_t *)oStr, (uint64_t)strlen(oStr),
                    0u
                );
                if (cv != 0) return cv;
                if (ownedByFetch) {
                    if (!keepSafetensors) {
                        unlink(stPath.UTF8String);
                        unlink(stMarkerPath.UTF8String);
                        printf("malm fetch: removed temporary %s (pass --keep-safetensors to retain)\n",
                               stPath.UTF8String);
                        fflush(stdout);
                    } else {
                        unlink(stMarkerPath.UTF8String);
                    }
                } else if (!keepSafetensors) {
                    printf("malm fetch: kept pre-existing %s\n", stPath.UTF8String);
                    fflush(stdout);
                }
            }
        }

        printf("malm fetch: ready! Launch Malm.app (`open -a Malm`) or run `malm serve --port 7420`.\n");
        fflush(stdout);
        return 0;
    }
}
