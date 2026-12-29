#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include "bridge.h"
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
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
        // High GPU priority (AGXG14XFamilyCommandQueue SPI): cuts WindowServer preemption.
        if ([q respondsToSelector:NSSelectorFromString(@"setGPUPriority:")]) {
            ((void (*)(id, SEL, NSUInteger))objc_msgSend)(q, NSSelectorFromString(@"setGPUPriority:"), (NSUInteger)0);
        }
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
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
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

uint64_t malm_metal_buf_mmap_fd(uint64_t ctx_handle, int32_t fd, uint64_t file_offset, uint64_t len) {
    if (!ctx_handle || fd < 0 || len == 0) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        // Read-only MAP_SHARED maps clean UBC page-cache pages straight into GPU memory with zero COW storm!
        // (Avoids ~10.5s vm_map_wire Copy-on-Write duplication of 18.2 GiB on macOS 15.)
        void *ptr = mmap(NULL, (size_t)len, PROT_READ, MAP_SHARED, fd, (off_t)file_offset);
        id<MTLBuffer> buf = nil;
        if (ptr != MAP_FAILED) {
            buf = [ctx->device newBufferWithBytesNoCopy:ptr
                                                 length:(NSUInteger)len
                                                options:MTLResourceStorageModeShared
                                            deallocator:^(void *p, NSUInteger l) {
                                                munmap(p, (size_t)l);
                                            }];
            if (!buf) {
                munmap(ptr, (size_t)len);
                ptr = MAP_FAILED;
            }
        }
        if (!buf) {
            ptr = mmap(NULL, (size_t)len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, (off_t)file_offset);
            if (ptr == MAP_FAILED) {
                fprintf(stderr, "malm_metal: mmap failed off=%llu len=%llu\n", file_offset, len);
                return 0;
            }
            buf = [ctx->device newBufferWithBytesNoCopy:ptr
                                                 length:(NSUInteger)len
                                                options:MTLResourceStorageModeShared
                                            deallocator:^(void *p, NSUInteger l) {
                                                munmap(p, (size_t)l);
                                            }];
            if (!buf) {
                fprintf(stderr, "malm_metal: newBufferWithBytesNoCopy failed off=%llu len=%llu\n", file_offset, len);
                munmap(ptr, (size_t)len);
                return 0;
            }
        }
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

uint64_t malm_metal_device_allocated_bytes(uint64_t ctx_handle) {
    if (!ctx_handle) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        return (uint64_t)ctx->device.currentAllocatedSize;
    }
}

uint64_t malm_metal_residency_create(uint64_t ctx_handle, const uint64_t *buf_handles, uint64_t n_bufs) {
    if (!ctx_handle || !buf_handles || n_bufs == 0) return 0;
    @autoreleasepool {
        MalmMetalCtx *ctx = (MalmMetalCtx *)(uintptr_t)ctx_handle;
        if (@available(macOS 15.0, *)) {
            // Create 1 MTLResidencySet per slab and requestResidency in parallel across GCD workers.
            // Saturates NVMe (~5.5 GB/s cold) and drops warm restart residency to ~230 ms!
            NSMutableArray *rsets = [NSMutableArray arrayWithCapacity:(NSUInteger)n_bufs];
            for (uint64_t i = 0; i < n_bufs; ++i) [rsets addObject:[NSNull null]];

            __block int failed = 0;
            id<MTLDevice> dev = ctx->device;
            dispatch_apply((size_t)n_bufs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
                @autoreleasepool {
                    id<MTLBuffer> b = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handles[idx];
                    MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
                    desc.initialCapacity = 1;
                    NSError *err = nil;
                    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:desc error:&err];
                    if (!rs) {
                        fprintf(stderr, "malm_metal: residency set[%zu] failed: %s\n",
                                idx, err ? err.localizedDescription.UTF8String : "unknown");
                        failed = 1;
                        return;
                    }
                    [rs addAllocation:b];
                    [rs commit];
                    [rs requestResidency];
                    @synchronized(rsets) {
                        rsets[idx] = rs;
                    }
                }
            });

            if (failed) {
                for (id item in rsets) {
                    if ([item conformsToProtocol:@protocol(MTLResidencySet)]) {
                        [(id<MTLResidencySet>)item endResidency];
                    }
                }
                return 0;
            }
            for (id<MTLResidencySet> rs in rsets) {
                [ctx->queue addResidencySet:rs];
            }
            NSArray<id<MTLResidencySet>> *frozen = [rsets copy];
            return (uint64_t)(uintptr_t)(__bridge_retained void *)frozen;
        }
        return 0;
    }
}

void malm_metal_residency_free(uint64_t ctx_handle, uint64_t rset_handle) {
    if (!rset_handle) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            NSArray<id<MTLResidencySet>> *rsets =
                (__bridge_transfer NSArray<id<MTLResidencySet>> *)(void *)(uintptr_t)rset_handle;
            MalmMetalCtx *ctx = ctx_handle ? (MalmMetalCtx *)(uintptr_t)ctx_handle : NULL;
            for (id<MTLResidencySet> rs in rsets) {
                if (ctx) [ctx->queue removeResidencySet:rs];
                [rs endResidency];
            }
            (void)rsets;
        }
    }
}

// Direct XNU F_NOCACHE pread straight into MTLResourceStorageModeShared buffer contents.
// Aligns edge reads to 4 KiB blocks so XNU cluster_read_direct never falls back to UBC.
int64_t malm_metal_buf_pread_fd(
    uint64_t buf_handle,
    uint64_t buf_offset,
    int32_t fd,
    uint64_t file_offset,
    uint64_t len
) {
    if (!buf_handle || fd < 0) return -1;
    if (len == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        if (buf_offset + len > (uint64_t)buf.length) return -2;
        uint8_t *dst = (uint8_t *)buf.contents + buf_offset;

        // Allocate a 4 MiB 16 KiB-aligned staging buffer if either file_offset or dst is unaligned
        const uint64_t block = 4096ULL;
        const uint64_t chunk = 4ULL * 1024ULL * 1024ULL;
        void *stage = NULL;
        if (posix_memalign(&stage, 16384, (size_t)(chunk + block * 2)) != 0) return -3;

        uint64_t remaining = len;
        uint64_t cur_file = file_offset;
        uint64_t cur_dst = 0;

        while (remaining > 0) {
            uint64_t want = remaining < chunk ? remaining : chunk;
            // Fast path: both dst+cur_dst and cur_file are 4 KiB aligned and want >= block
            if ((((uintptr_t)(dst + cur_dst) & (block - 1)) == 0) &&
                ((cur_file & (block - 1)) == 0) &&
                want >= block) {
                uint64_t aligned_want = want & ~(block - 1);
                uint64_t done = 0;
                while (done < aligned_want) {
                    ssize_t n = pread(fd, dst + cur_dst + done, (size_t)(aligned_want - done), (off_t)(cur_file + done));
                    if (n <= 0) { free(stage); return -4; }
                    done += (uint64_t)n;
                }
                cur_file += aligned_want;
                cur_dst += aligned_want;
                remaining -= aligned_want;
            } else {
                uint64_t aligned_file = cur_file & ~(block - 1);
                uint64_t lead = cur_file - aligned_file;
                uint64_t read_len = ((lead + want) + block - 1) & ~(block - 1);
                uint64_t done = 0;
                while (done < read_len) {
                    ssize_t n = pread(fd, (uint8_t *)stage + done, (size_t)(read_len - done), (off_t)(aligned_file + done));
                    if (n < 0) { free(stage); return -4; }
                    if (n == 0) break;
                    done += (uint64_t)n;
                }
                if (done < lead + want) { free(stage); return -5; }
                memcpy(dst + cur_dst, (uint8_t *)stage + lead, (size_t)want);
                cur_file += want;
                cur_dst += want;
                remaining -= want;
            }
        }
        free(stage);
        return (int64_t)len;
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
        (void)fcntl(fd, F_RDAHEAD, 0);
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

void malm_io_net_ignore_sigpipe(void) {
    signal(SIGPIPE, SIG_IGN);
}

int32_t malm_io_net_configure_client(int32_t fd, uint32_t rcv_timeout_ms) {
    if (fd < 0) return -1;
    int one = 1;
#ifdef SO_NOSIGPIPE
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv;
    tv.tv_sec = (time_t)(rcv_timeout_ms / 1000u);
    tv.tv_usec = (suseconds_t)((rcv_timeout_ms % 1000u) * 1000u);
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    return 0;
}

int32_t malm_io_net_peer_closed(int32_t fd) {
    if (fd < 0) return 0;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDNORM;
    pfd.revents = 0;
    int rc = poll(&pfd, 1, 0);
    if (rc < 0) {
        return (errno == EINTR) ? 0 : 1;
    }
    if (rc == 0) return 0;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
    if (pfd.revents & (POLLIN | POLLRDNORM)) {
        char b = 0;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
}

void malm_io_sleep_ms(uint32_t ms) {
    if (ms == 0u) return;
    usleep((useconds_t)ms * 1000u);
}
