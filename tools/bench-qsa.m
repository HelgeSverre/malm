// Isolate the attention dispatches and reduction from projection and top-K.
// The baseline metallib must use the same buffer ABI as commit 0492a78.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qsa_splitk.h"
#include <assert.h>
#include <math.h>

typedef id<MTLComputePipelineState> Pipeline;
typedef id<MTLBuffer> Buffer;

static Pipeline pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    assert(fn);
    Pipeline p = [lib.device newComputePipelineStateWithFunction:fn error:&error];
    if (!p) { NSLog(@"%@: %@", name, error); exit(1); }
    return p;
}

typedef struct {
    Pipeline dense, sparse, denseSplit, sparseSplit, reduce;
} Kernels;

static Kernels load(id<MTLDevice> device, const char *path) {
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)] error:&error];
    if (!lib) { NSLog(@"%@", error); exit(1); }
    return (Kernels){
        pipeline(lib, @"qsa_attn_causal_gqa8_batch_q8_v2"), pipeline(lib, @"qsa_attn_sparse_gqa8_batch_q8_v2"),
        pipeline(lib, @"qsa_attn_causal_gqa8_splitk_q8_v2"), pipeline(lib, @"qsa_attn_sparse_gqa8_splitk_q8_v2"),
        pipeline(lib, @"qsa_attn_splitk_reduce")
    };
}

typedef struct {
    Buffer q, gate, k, v, k_sc, v_sc, positions, lengths, out, partial, ml;
} Inputs;

static float sample(void) { return 2.f * rand() / (float)RAND_MAX - 1.f; }

static Inputs inputs(id<MTLDevice> device) {
    const size_t rows = 256, kv = 8192 * 512, sc = 8192 * 16, q = rows * 4096;
#define BUF(bytes) [device newBufferWithLength:(bytes) options:MTLResourceStorageModeShared]
    Inputs a = {
        BUF(q * 4), BUF(q * 4), BUF(kv), BUF(kv), BUF(sc * 2), BUF(sc * 2),
        BUF(rows * 2056 * 4), BUF(rows * 4), BUF(q * 4),
        BUF(MALM_QSA_PARTIAL_SLOTS * 4096 * 4), BUF(MALM_QSA_PARTIAL_SLOTS * 16 * 8)
    };
#undef BUF
    srand(1254);
    for (size_t i = 0; i < kv; i++) {
        ((int8_t *)a.k.contents)[i] = (int8_t)((rand() % 255) - 127);
        ((int8_t *)a.v.contents)[i] = (int8_t)((rand() % 255) - 127);
    }
    for (size_t i = 0; i < sc; i++) {
        ((__fp16 *)a.k_sc.contents)[i] = (__fp16)(0.004f + 0.004f * rand() / (float)RAND_MAX);
        ((__fp16 *)a.v_sc.contents)[i] = (__fp16)(0.004f + 0.004f * rand() / (float)RAND_MAX);
    }
    for (size_t i = 0; i < q; i++) {
        ((float *)a.q.contents)[i] = sample();
        ((float *)a.gate.contents)[i] = sample();
    }
    for (size_t i = 0; i < rows; i++) {
        ((uint32_t *)a.lengths.contents)[i] = 2048 + i % 4;
        for (size_t j = 0; j < 2051; j++) ((uint32_t *)a.positions.contents)[i * 2056 + j] = 3 * j + i;
    }
    return a;
}

static double measure(id<MTLCommandQueue> queue, const Kernels *k, const Inputs *a,
                      uint32_t seq, uint32_t batch, uint32_t splits) {
    assert(splits == 1 || batch * splits <= MALM_QSA_PARTIAL_SLOTS);
    const bool sparse = seq > 2051, split = splits > 1;
    const uint32_t params[] = { seq - batch, splits };
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    const int reps = batch > 64 ? 2 : 10;
    for (int rep = 0; rep < reps; rep++) {
        [enc setComputePipelineState:split ? (sparse ? k->sparseSplit : k->denseSplit)
                                           : (sparse ? k->sparse : k->dense)];
        NSUInteger slot = 0;
#define BIND(field) [enc setBuffer:a->field offset:0 atIndex:slot++]
        BIND(q);
        if (!split) BIND(gate);
        BIND(k);
        BIND(v);
        BIND(k_sc);
        BIND(v_sc);
        if (sparse) { BIND(positions); BIND(lengths); }
        if (split) { BIND(partial); BIND(ml); }
        else BIND(out);
        if (!sparse) [enc setBytes:params length:split ? 8 : 4 atIndex:slot];
        else if (split) [enc setBytes:&splits length:4 atIndex:slot];
        [enc dispatchThreadgroups:MTLSizeMake(2, batch, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (split) {
            [enc setComputePipelineState:k->reduce];
            slot = 0;
            BIND(partial);
            BIND(ml);
            BIND(gate);
            BIND(out);
            [enc setBytes:&splits length:4 atIndex:slot];
            [enc dispatchThreadgroups:MTLSizeMake(16, batch, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
#undef BIND
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { NSLog(@"%@", cb.error); exit(1); }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000. * 10 / reps;
}

static int ascending(const void *lhs, const void *rhs) {
    double a = *(const double *)lhs, b = *(const double *)rhs;
    return (a > b) - (a < b);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s BASELINE.metallib CANDIDATE.metallib\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        assert(queue);
        Kernels k[] = {load(device, argv[1]), load(device, argv[2])};
        Inputs a = inputs(device);
        float *ref = malloc(a.out.length);
        assert(ref);
        const uint32_t seqs[] = {512, 2048, 8192};
        const uint32_t batches[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 17, 20, 24, 32, 33, 34, 35,
            36, 37, 38, 39, 40, 41, 48, 56, 57, 64, 70, 71, 72, 96, 128, 129, 192, 256};
        puts("seq B old_splits new_splits old_ms new_ms reduction max_abs_diff old_min old_max new_min new_max");
        for (size_t i = 0; i < sizeof(seqs)/sizeof(*seqs); i++) {
            for (size_t j = 0; j < sizeof(batches)/sizeof(*batches); j++) {
                const uint32_t seq = seqs[i], b = batches[j];
                const uint32_t old = b <= 2 ? 16 : b <= 7 ? 8 : b <= 16 ? 4 : b <= 32 ? 2 : 1;
                const uint32_t next = qsa_gqa8_splitk_count(b, seq);
                const uint32_t splits[] = {old, next ? next : 1};
                double times[2][7];
                float diff = 0.f;
                // Warm both pipelines, then alternate which build goes first.
                for (int r = 0; r <= 7; r++) {
                    for (int order = 0; order < 2; order++) @autoreleasepool {
                        int v = (order + r) % 2;
                        double ms = measure(queue, &k[v], &a, seq, b, splits[v]);
                        if (r) times[v][r-1] = ms;
                        const float *out = a.out.contents;
                        if (!r && !v) memcpy(ref, out, b * 4096 * sizeof(float));
                        for (size_t x = 0; x < b * 4096; x++) {
                            float d = fabsf(ref[x] - out[x]);
                            if (!isfinite(d) || d > 1e-5f) {
                                fprintf(stderr, "seq=%u B=%u index=%zu diff=%g\n", seq, b, x, d);
                                return 1;
                            }
                            if (d > diff) diff = d;
                        }
                    }
                }
                for (int v = 0; v < 2; v++) qsort(times[v], 7, sizeof(double), ascending);
                printf("%u %u %u %u %.3f %.3f %.1f%% %.1e %.3f %.3f %.3f %.3f\n",
                       seq, b, old, splits[1], times[0][3], times[1][3],
                       100. * (1. - times[1][3] / times[0][3]), diff,
                       times[0][0], times[0][6], times[1][0], times[1][6]);
            }
        }
        free(ref);
    }
    return 0;
}
