// ane_offload.h — Dynamic-Weight FP16 Apple Neural Engine (ANE) Prefill Offload
// Runs GDN Z (30L, Q5_K [2048->4096]) and QSA G (10L, Q8_0 [2048->4096]) concurrently
// on the M2 Max ANE while Metal computes QKV/conv/GDN-scan or Q/K/V/indexer/kvstore.
//
// Safety invariants:
//   - Zero link-time private framework dependency (runtime dlopen + 15-selector ABI audit).
//   - Only ~41 MiB RAM (double-buffered zero-copy IOSurfaces, 1 single 3.1 KiB MIL program).
//   - Single-CB MTLSharedEvent hardware handoff with mandatory Apple8 anti-starvation fence.
//   - 2 s watchdog + raw FP16 NaN guard -> automatic GPU fallback & process-lifetime retire.

#ifndef MALM_ANE_OFFLOAD_H
#define MALM_ANE_OFFLOAD_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

@protocol MalmANEModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end

@protocol MalmANEClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos error:(NSError **)error;
@end

@protocol MalmANESurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end

@protocol MalmANERequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices
                outputs:(NSArray *)outputs outputIndices:(NSArray *)outputIndices
          weightsBuffer:(id)weights perfStats:(id)stats procedureIndex:(NSNumber *)procedure
           sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end

@protocol MalmANEEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

typedef struct {
    NSUInteger proc_id;
    NSUInteger sym_x;
    NSUInteger sym_w;
    NSUInteger sym_y;
    BOOL valid;
} MalmAneProc;

typedef struct {
    int ready;
    int enabled;
    _Atomic int retired;
    id<MalmANEClient> client;
    id model;
    MalmAneProc p512;
    MalmAneProc p256;

    IOSurfaceRef ioX512;
    IOSurfaceRef ioX256;
    IOSurfaceRef ioW[2];
    IOSurfaceRef ioY512;
    IOSurfaceRef ioY256;

    id<MTLBuffer> mtlX512;
    id<MTLBuffer> mtlX256;
    id<MTLBuffer> mtlW[2];
    id<MTLBuffer> mtlY512;
    id<MTLBuffer> mtlY256;
    id<MTLBuffer> mtlNanFlag;

    id objX512;
    id objX256;
    id objW[2];
    id objY512;
    id objY256;

    id<MTLSharedEvent> ev_ready;
    id<MTLSharedEvent> ev_done;
    uint64_t seq;
    uint32_t chunk_submitted;
    dispatch_group_t inflight_group;
} MalmAneState;

typedef struct {
    const char *owner;
    char kind;
    const char *selector;
    const char *types;
} MalmAneSig;

static const MalmAneSig kMalmAneSigs[] = {
    {"_ANEModel", '+', "modelAtURL:key:", "@@:@@"},
    {"_ANEModel", '-', "modelAttributes", "@@:"},
    {"_ANEClient", '+', "sharedConnection", "@@:"},
    {"_ANEClient", '-', "compileModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "compiledModelExistsFor:", "B@:@"},
    {"_ANEClient", '-', "purgeCompiledModel:", "v@:@"},
    {"_ANEClient", '-', "loadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "unloadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"},
    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
    {"_ANERequest", '+', "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:", "@@:@@@@@@@@@"},
    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
};

static BOOL malm_ane_audit_sigs(void) {
    size_t n = sizeof(kMalmAneSigs) / sizeof(kMalmAneSigs[0]);
    for (size_t i = 0; i < n; i++) {
        const MalmAneSig *s = &kMalmAneSigs[i];
        Class cls = NSClassFromString([NSString stringWithUTF8String:s->owner]);
        if (!cls) return NO;
        SEL sel = sel_registerName(s->selector);
        Method m = (s->kind == '+') ? class_getClassMethod(cls, sel) : class_getInstanceMethod(cls, sel);
        if (!m) return NO;
        const char *enc = method_getTypeEncoding(m);
        char stripped[128] = {0};
        int p = 0;
        for (const char *c = enc; c && *c && p < 127; c++) {
            if (*c < '0' || *c > '9') stripped[p++] = *c;
        }
        if (strcmp(stripped, s->types) != 0) return NO;
    }
    return YES;
}

static size_t malm_ane_align_up(size_t v, size_t a) { return (v + a - 1u) & ~(a - 1u); }

static IOSurfaceRef malm_ane_create_2d_fp16_surface(uint32_t rows, uint32_t width, size_t *out_alloc) {
    uint32_t stride = (uint32_t)malm_ane_align_up((size_t)width * 2u, 64u);
    size_t alloc = malm_ane_align_up((size_t)rows * stride, (size_t)getpagesize());
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(width),
        (id)kIOSurfaceHeight: @(rows),
        (id)kIOSurfaceBytesPerElement: @2,
        (id)kIOSurfaceBytesPerRow: @(stride),
        (id)kIOSurfaceAllocSize: @(alloc),
        (id)kIOSurfacePixelFormat: @(0x4c303068u) // 'L00h'
    });
    if (s) {
        if (IOSurfaceGetBytesPerRow(s) != stride || IOSurfaceGetAllocSize(s) != alloc) {
            CFRelease(s);
            return NULL;
        }
    }
    if (out_alloc) *out_alloc = alloc;
    return s;
}

static MalmAneProc malm_ane_parse_proc(id model, NSString *funcName) {
    MalmAneProc info = {0, 0, 0, 0, NO};
    NSDictionary *attrs = [(id<MalmANEModel>)model modelAttributes];
    NSDictionary *desc  = attrs[@"ANEFModelDescription"];
    NSArray *syms       = desc[@"kANEFModelInputSymbolsArrayKey"];
    NSDictionary *fmap  = desc[@"kANEFModelProcedureNameToIDMapKey"];
    NSArray *procs      = desc[@"ANEFModelProcedures"];
    NSNumber *pidNum = fmap[funcName];
    if (!pidNum) return info;
    info.proc_id = pidNum.unsignedIntegerValue;
    for (NSDictionary *entry in procs) {
        if ([entry[@"ANEFModelProcedureID"] unsignedIntegerValue] == info.proc_id) {
            NSArray *inSyms  = entry[@"ANEFModelInputSymbolIndexArray"];
            NSArray *outSyms = entry[@"ANEFModelOutputSymbolIndexArray"];
            if (inSyms.count != 2 || outSyms.count != 1) return info;
            info.sym_y = [outSyms[0] unsignedIntegerValue];
            for (NSNumber *sn in inSyms) {
                NSString *name = syms[sn.unsignedIntegerValue];
                if ([name isEqualToString:@"x"]) info.sym_x = sn.unsignedIntegerValue;
                else if ([name isEqualToString:@"w"]) info.sym_w = sn.unsignedIntegerValue;
            }
            info.valid = YES;
            return info;
        }
    }
    return info;
}

static NSString *malm_ane_mil_source(void) {
    return
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
        @"{\n"
        @"    func fp16_b512<ios18>("
        @"tensor_buffer<fp16, shape=[1, 1, 2048, 512], strides=[1048576, 1048576, 512, 1], interleave_factors=[1, 1, 1, 1]> x, "
        @"tensor_buffer<fp16, shape=[1, 1, 4096, 2048], strides=[8388608, 8388608, 2048, 1], interleave_factors=[1, 1, 1, 1]> w) {\n"
        @"        tensor<fp16, [1, 1, 2048, 512]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
        @"        tensor<fp16, [1, 1, 4096, 2048]> wt = tensor_buffer_to_tensor<ios17>(input = w);\n"
        @"        tensor<fp16, [1, 1, 4096, 512]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n"
        @"        tensor_buffer<fp16, shape=[1, 1, 4096, 512], strides=[2097152, 2097152, 512, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([2097152, 2097152, 512, 1]));\n"
        @"    } -> (y);\n"
        @"    func fp16_b256<ios18>("
        @"tensor_buffer<fp16, shape=[1, 1, 2048, 256], strides=[524288, 524288, 256, 1], interleave_factors=[1, 1, 1, 1]> x, "
        @"tensor_buffer<fp16, shape=[1, 1, 4096, 2048], strides=[8388608, 8388608, 2048, 1], interleave_factors=[1, 1, 1, 1]> w) {\n"
        @"        tensor<fp16, [1, 1, 2048, 256]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
        @"        tensor<fp16, [1, 1, 4096, 2048]> wt = tensor_buffer_to_tensor<ios17>(input = w);\n"
        @"        tensor<fp16, [1, 1, 4096, 256]> yt = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wt, y = xt);\n"
        @"        tensor_buffer<fp16, shape=[1, 1, 4096, 256], strides=[1048576, 1048576, 256, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([1048576, 1048576, 256, 1]));\n"
        @"    } -> (y);\n"
        @"}\n";
}

static void malm_ane_destroy(MalmAneState *a) {
    if (!a) return;
    if (a->client && a->model) {
        NSError *err = nil;
        [a->client unloadModel:a->model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err];
    }
    a->model = nil;
    a->client = nil;
    a->objX512 = nil; a->objX256 = nil;
    a->objY512 = nil; a->objY256 = nil;
    a->objW[0] = nil; a->objW[1] = nil;
    a->mtlX512 = nil; a->mtlX256 = nil;
    a->mtlY512 = nil; a->mtlY256 = nil;
    a->mtlW[0] = nil; a->mtlW[1] = nil;
    a->mtlNanFlag = nil;
    a->ev_ready = nil;
    a->ev_done = nil;
    a->inflight_group = nil;
    if (a->ioX512) { CFRelease(a->ioX512); a->ioX512 = NULL; }
    if (a->ioX256) { CFRelease(a->ioX256); a->ioX256 = NULL; }
    if (a->ioY512) { CFRelease(a->ioY512); a->ioY512 = NULL; }
    if (a->ioY256) { CFRelease(a->ioY256); a->ioY256 = NULL; }
    for (int s = 0; s < 2; s++) {
        if (a->ioW[s]) { CFRelease(a->ioW[s]); a->ioW[s] = NULL; }
    }
    a->ready = 0;
}

static int malm_ane_init(MalmAneState *a, id<MTLDevice> dev) {
    a->ready = 0;
    a->seq = 0;
    a->chunk_submitted = 0;
    atomic_store(&a->retired, 0);
    const char *env = getenv("MALM_ANE_PREFILL");
    a->enabled = (env && atoi(env) != 0) ? 1 : 0;
    if (!a->enabled) return 0;

    void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    if (!h) return 0;
    if (!malm_ane_audit_sigs()) return 0;

    Class ClsClient = NSClassFromString(@"_ANEClient");
    Class ClsModel  = NSClassFromString(@"_ANEModel");
    Class ClsSurf   = NSClassFromString(@"_ANEIOSurfaceObject");
    id<MalmANEClient> client = [(Class<MalmANEClient>)ClsClient sharedConnection];
    if (!client) return 0;

    NSString *cacheDir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/malm/ane/v1"];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];
    NSString *milPath = [cacheDir stringByAppendingPathComponent:@"model.mil"];
    NSString *mil = malm_ane_mil_source();
    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    NSData *existing = [NSData dataWithContentsOfFile:milPath];
    BOOL milChanged = (!existing || ![existing isEqualToData:milData]);
    if (milChanged) {
        [milData writeToFile:milPath atomically:YES];
    }

    NSURL *dirURL = [NSURL fileURLWithPath:cacheDir isDirectory:YES];
    id model = [(Class<MalmANEModel>)ClsModel modelAtURL:dirURL key:@"malm_prefill_fp16_v1"];
    if (!model) return 0;

    NSError *err = nil;
    NSDictionary *compOpts = @{ @"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil" };
    if (milChanged && [client compiledModelExistsFor:model]) {
        [client purgeCompiledModel:model];
    }
    if (![client compiledModelExistsFor:model]) {
        if (![client compileModel:model options:compOpts qos:QOS_CLASS_USER_INITIATED error:&err]) {
            return 0;
        }
    }
    if (![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
        // Retry once after purge in case cache is stale across macOS updates
        [client purgeCompiledModel:model];
        if (![client compileModel:model options:compOpts qos:QOS_CLASS_USER_INITIATED error:&err] ||
            ![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err]) {
            return 0;
        }
    }

    MalmAneProc p512 = malm_ane_parse_proc(model, @"fp16_b512");
    MalmAneProc p256 = malm_ane_parse_proc(model, @"fp16_b256");
    if (!p512.valid || !p256.valid) {
        [client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&err];
        return 0;
    }

    size_t szX512 = 0, szX256 = 0, szW = 0, szY512 = 0, szY256 = 0;
    a->client = client;
    a->model  = model;
    a->p512   = p512;
    a->p256   = p256;
    a->ioX512 = malm_ane_create_2d_fp16_surface(2048u, 512u, &szX512);
    a->ioX256 = malm_ane_create_2d_fp16_surface(2048u, 256u, &szX256);
    a->ioY512 = malm_ane_create_2d_fp16_surface(4096u, 512u, &szY512);
    a->ioY256 = malm_ane_create_2d_fp16_surface(4096u, 256u, &szY256);
    a->ioW[0] = malm_ane_create_2d_fp16_surface(4096u, 2048u, &szW);
    a->ioW[1] = malm_ane_create_2d_fp16_surface(4096u, 2048u, &szW);

    if (!a->ioX512 || !a->ioX256 || !a->ioY512 || !a->ioY256 || !a->ioW[0] || !a->ioW[1]) {
        malm_ane_destroy(a);
        return 0;
    }

    a->mtlX512 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioX512) length:szX512 options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlX256 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioX256) length:szX256 options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlY512 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioY512) length:szY512 options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlY256 = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioY256) length:szY256 options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlW[0] = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioW[0]) length:szW options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlW[1] = [dev newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(a->ioW[1]) length:szW options:MTLResourceStorageModeShared deallocator:nil];
    a->mtlNanFlag = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];

    if (!a->mtlX512 || !a->mtlX256 || !a->mtlY512 || !a->mtlY256 || !a->mtlW[0] || !a->mtlW[1] || !a->mtlNanFlag) {
        malm_ane_destroy(a);
        return 0;
    }
    *(uint32_t *)a->mtlNanFlag.contents = 0u;

    a->objX512 = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioX512];
    a->objX256 = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioX256];
    a->objY512 = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioY512];
    a->objY256 = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioY256];
    a->objW[0] = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioW[0]];
    a->objW[1] = [(Class<MalmANESurface>)ClsSurf objectWithIOSurface:a->ioW[1]];

    a->ev_ready = [dev newSharedEvent];
    a->ev_done  = [dev newSharedEvent];
    a->inflight_group = dispatch_group_create();
    a->seq = 0;
    a->chunk_submitted = 0;
    atomic_store(&a->retired, 0);
    a->ready = 1;
    fprintf(stderr, "malm_ane: ready (dynamic FP16 B=512/256, 41 MiB IOSurface, MTLSharedEvent)\n");
    return 1;
}

static inline int malm_ane_can_run(MalmAneState *a, uint32_t B) {
    // ANE MIL procedures are compiled for B=512 and B=256 only; strictly reject B > 512.
    return a->ready && !atomic_load_explicit(&a->retired, memory_order_relaxed) && (B == 512u || B == 256u);
}

// Maximum prefill chunk size compatible with active ANE offload (0 = ANE inactive -> full MALM_MAX_BATCH).
static inline uint32_t malm_ane_active_max_batch(const MalmAneState *a) {
    return (a && a->ready && !atomic_load_explicit(&a->retired, memory_order_relaxed)) ? 512u : 0u;
}

// Submit 1 async ANE evaluation for layer slot, returning sequence value (0 on failure -> fallback GPU).
static uint64_t malm_ane_submit_layer(MalmAneState *a, uint32_t B, int *out_slot) {
    if (!malm_ane_can_run(a, B)) return 0;
    uint64_t seq = ++a->seq;
    int slot = (int)(seq & 1u);
    if (out_slot) *out_slot = slot;

    Class ClsReq  = NSClassFromString(@"_ANERequest");
    Class ClsEv   = NSClassFromString(@"_ANESharedEvents");
    Class ClsWait = NSClassFromString(@"_ANESharedWaitEvent");
    Class ClsSig  = NSClassFromString(@"_ANESharedSignalEvent");

    id<MTLSharedEvent> ev_d = a->ev_done;
    id<MTLSharedEvent> ev_r = a->ev_ready;
    id sigEv  = [(Class<MalmANEEvents>)ClsSig signalEventWithValue:seq symbolIndex:0 eventType:0 sharedEvent:ev_d];
    id waitEv = [(Class<MalmANEEvents>)ClsWait waitEventWithValue:seq sharedEvent:ev_r eventType:0];
    id evs    = [(Class<MalmANEEvents>)ClsEv sharedEventsWithSignalEvents:@[sigEv] waitEvents:@[waitEv]];

    const MalmAneProc *p = (B == 512u) ? &a->p512 : &a->p256;
    id oX = (B == 512u) ? a->objX512 : a->objX256;
    id oY = (B == 512u) ? a->objY512 : a->objY256;

    id req = [(Class<MalmANERequest>)ClsReq requestWithInputs:@[oX, a->objW[slot]]
                                                 inputIndices:@[@(p->sym_x), @(p->sym_w)]
                                                      outputs:@[oY]
                                                outputIndices:@[@(p->sym_y)]
                                                weightsBuffer:nil perfStats:nil
                                               procedureIndex:@(p->proc_id)
                                                 sharedEvents:evs transactionHandle:nil];
    if (!req) {
        atomic_store(&a->retired, 1);
        return 0;
    }

    dispatch_group_t grp = a->inflight_group;
    dispatch_group_enter(grp);
    _Atomic int *retired_ptr = &a->retired;
    [(id<MalmANERequest>)req setCompletionHandler:^(BOOL ok, NSError *err) {
        (void)err;
        if (!ok) {
            atomic_store(retired_ptr, 1);
            if (ev_d.signaledValue < seq) {
                ev_d.signaledValue = seq;
            }
        }
        dispatch_group_leave(grp);
    }];

    NSError *err = nil;
    BOOL ok = [a->client evaluateWithModel:a->model options:@{} request:req qos:QOS_CLASS_USER_INITIATED error:&err];
    if (!ok) {
        atomic_store(&a->retired, 1);
        dispatch_group_leave(grp);
        return 0;
    }
    a->chunk_submitted++;
    return seq;
}

static void malm_ane_finish_chunk(MalmAneState *a) {
    if (!a->ready || a->chunk_submitted == 0u) return;
    long rc = dispatch_group_wait(a->inflight_group, dispatch_time(DISPATCH_TIME_NOW, 2LL * NSEC_PER_SEC));
    if (rc != 0) {
        fprintf(stderr, "malm_ane: watchdog timeout — retiring ANE offload for process lifetime\n");
        atomic_store(&a->retired, 1);
        a->ev_done.signaledValue = a->seq + 1024u;
    }
    a->chunk_submitted = 0u;
    uint32_t nan_seen = *(uint32_t *)a->mtlNanFlag.contents;
    if (nan_seen != 0u) {
        fprintf(stderr, "malm_ane: NaN/Inf detected in ANE FP16 output — retiring ANE offload\n");
        *(uint32_t *)a->mtlNanFlag.contents = 0u;
        atomic_store(&a->retired, 1);
    }
}

#endif // MALM_ANE_OFFLOAD_H
