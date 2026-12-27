#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "bridge.h"
#include <fcntl.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
} MalmMetalCtx;

static double malm_now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom * 1e-9;
}

uint64_t malm_metal_init(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return 0;
        MalmMetalCtx *ctx = (MalmMetalCtx *)calloc(1, sizeof(MalmMetalCtx));
        if (!ctx) return 0;
        ctx->device = dev;
        ctx->queue = q;
        return (uint64_t)(uintptr_t)ctx;
    }
}

void malm_metal_destroy(uint64_t ctx_handle) {
    if (!ctx_handle) return;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

int32_t malm_metal_device_info(uint64_t ctx_handle, MalmDeviceInfo *out) {
    if (!ctx_handle || !out) return -1;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        out->recommended_working_set_bytes = (uint64_t)ctx->device.recommendedMaxWorkingSetSize;
        out->max_buffer_bytes = (uint64_t)ctx->device.maxBufferLength;
        out->max_threadgroup_mem_bytes = (uint64_t)ctx->device.maxThreadgroupMemoryLength;
        out->has_unified_memory = ctx->device.hasUnifiedMemory ? 1u : 0u;
        out->_pad = 0u;
        return 0;
    }
}

uint64_t malm_metal_device_name(uint64_t ctx_handle, uint8_t *dst, uint64_t cap) {
    if (!ctx_handle || !dst || cap == 0) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        const char *name = ctx->device.name.UTF8String;
        if (!name) return 0;
        size_t len = strlen(name);
        if (len > (size_t)cap) len = (size_t)cap;
        memcpy(dst, name, len);
        return (uint64_t)len;
    }
}

uint64_t malm_metal_compile_kernel(
    uint64_t ctx_handle,
    const uint8_t *src, uint64_t src_len,
    const uint8_t *fn_name, uint64_t fn_len
) {
    if (!ctx_handle || !src || src_len == 0 || !fn_name || fn_len == 0) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        NSString *srcStr = [[NSString alloc] initWithBytes:src length:(NSUInteger)src_len encoding:NSUTF8StringEncoding];
        NSString *fnStr  = [[NSString alloc] initWithBytes:fn_name length:(NSUInteger)fn_len encoding:NSUTF8StringEncoding];
        if (!srcStr || !fnStr) return 0;

        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:srcStr options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "malm_metal: shader compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:fnStr];
        if (!fn) {
            fprintf(stderr, "malm_metal: function '%s' not found\n", fnStr.UTF8String);
            return 0;
        }
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "malm_metal: pipeline failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 0;
        }
        return (uint64_t)(uintptr_t)(__bridge_retained void *)pso;
    }
}

void malm_metal_pipeline_free(uint64_t pipe_handle) {
    if (!pipe_handle) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = (__bridge_transfer id<MTLComputePipelineState>)(void *)(uintptr_t)pipe_handle;
        (void)pso;
    }
}

uint64_t malm_metal_buf_alloc(uint64_t ctx_handle, uint64_t bytes) {
    if (!ctx_handle || bytes == 0) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:(NSUInteger)bytes
                                                     options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        return (uint64_t)(uintptr_t)(__bridge_retained void *)buf;
    }
}

void malm_metal_buf_free(uint64_t buf_handle) {
    if (!buf_handle) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        (void)buf;
    }
}

int32_t malm_metal_buf_write(uint64_t buf_handle, uint64_t offset, const uint8_t *src, uint64_t len) {
    if (!buf_handle || (!src && len > 0)) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        if (offset + len > (uint64_t)buf.length) return -2;
        if (len > 0) memcpy((uint8_t *)buf.contents + offset, src, (size_t)len);
        return 0;
    }
}

int32_t malm_metal_buf_read(uint64_t buf_handle, uint64_t offset, uint8_t *dst, uint64_t len) {
    if (!buf_handle || (!dst && len > 0)) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        if (offset + len > (uint64_t)buf.length) return -2;
        if (len > 0) memcpy(dst, (const uint8_t *)buf.contents + offset, (size_t)len);
        return 0;
    }
}

double malm_metal_dispatch_1d(
    uint64_t ctx_handle,
    uint64_t pipe_handle,
    const uint64_t *buf_handles, uint64_t n_bufs,
    uint32_t grid_x, uint32_t tg_x
) {
    if (!ctx_handle || !pipe_handle || tg_x == 0 || grid_x == 0) return -1.0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)(void *)(uintptr_t)pipe_handle;

        double t0 = malm_now_sec();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return -2.0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3.0;

        [enc setComputePipelineState:pso];
        for (uint64_t i = 0; i < n_bufs; ++i) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handles[i];
            [enc setBuffer:b offset:0 atIndex:(NSUInteger)i];
        }
        [enc dispatchThreads:MTLSizeMake(grid_x, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        double gpu_dt = cb.GPUEndTime - cb.GPUStartTime;
        return (gpu_dt > 0.0) ? gpu_dt : (malm_now_sec() - t0);
    }
}

int32_t malm_io_open_ro(const uint8_t *path, uint64_t path_len, uint32_t nocache) {
    if (!path || path_len == 0 || path_len >= 4096) return -1;
    char cpath[4096];
    memcpy(cpath, path, (size_t)path_len);
    cpath[path_len] = '\0';
    int fd = open(cpath, O_RDONLY);
    if (fd < 0) return -1;
    if (nocache) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
    return (int32_t)fd;
}

int64_t malm_io_file_size(int32_t fd) {
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) return -1;
    return (int64_t)st.st_size;
}

int64_t malm_io_pread(int32_t fd, uint64_t offset, uint8_t *dst, uint64_t len) {
    if (fd < 0 || (!dst && len > 0)) return -1;
    uint64_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, dst + done, (size_t)(len - done), (off_t)(offset + done));
        if (n < 0) return -1;
        if (n == 0) break;
        done += (uint64_t)n;
    }
    return (int64_t)done;
}

void malm_io_close(int32_t fd) {
    if (fd >= 0) close(fd);
}
