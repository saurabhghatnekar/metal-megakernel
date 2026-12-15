#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <pthread.h>
#import <stdatomic.h>
#import <string.h>
#import <stdio.h>
#import <math.h>
#import <unistd.h>
#import "metal_bridge.h"

static double now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) * 1e-6;
}

typedef struct {
    uint32_t grid_size;
    uint32_t num_barriers;
    uint32_t max_spin;
    uint32_t work_iters;
    uint32_t reg_mode;
} ProgressParamsC;

typedef struct {
    uint32_t arrived_init;
    uint32_t max_concurrent;
    uint32_t active_now;
    uint32_t bar_count;
    uint32_t bar_sense;
    uint32_t timed_out;
    uint32_t completed_tgs;
    uint32_t coherence_errs;
    uint32_t total_spins;
    uint32_t pad[7];
} ProgressOutC;

typedef struct {
    uint32_t num_stages;
    uint32_t rows;
    uint32_t cols;
    uint32_t grid_size;
    uint32_t stage_idx;
    uint32_t weight_stride;
    uint32_t weight_stages;
    uint32_t max_spin;
} StageParamsC;

typedef struct {
    uint64_t icb_id;
    uint64_t pso_id;
    uint64_t w_all_addr;
    uint64_t act_a_addr;
    uint64_t act_b_addr;
    uint64_t stage_params_addr;
    uint32_t num_stages;
    uint32_t grid_size;
    uint32_t tg_size;
    uint32_t _pad;
} IcbArgBufC;

typedef struct {
    uint32_t num_float4;
    uint32_t num_loops;
    uint32_t grid_size;
    uint32_t max_spin;
} SlcParamsC;

@interface MetalCtxObj : NSObject {
@public
    id<MTLDevice>        dev;
    id<MTLCommandQueue>  q3;
    id<MTLLibrary>       lib;

    id<MTLComputePipelineState> pso_prog_low;
    id<MTLComputePipelineState> pso_prog_high;
    id<MTLComputePipelineState> pso_coh_plain;
    id<MTLComputePipelineState> pso_coh_coherent;
    id<MTLComputePipelineState> pso_poll_plain;
    id<MTLComputePipelineState> pso_poll_coherent;
    id<MTLComputePipelineState> pso_stage_disp;
    id<MTLComputePipelineState> pso_encode_icb;
    id<MTLComputePipelineState> pso_pers_gridbar;
    id<MTLComputePipelineState> pso_pers_event;
    id<MTLComputePipelineState> pso_slc_single;
    id<MTLComputePipelineState> pso_slc_pers;
    id<MTLComputePipelineState> pso_compositor;

    id<MTLBuffer> buf_prog_out;
    id<MTLBuffer> buf_pingpong;

    id<MTLBuffer> buf_W;
    id<MTLBuffer> buf_act_init;
    id<MTLBuffer> buf_act_a;
    id<MTLBuffer> buf_act_b;
    id<MTLBuffer> buf_stage_params;
    id<MTLBuffer> buf_events;
    id<MTLBuffer> buf_timed_out;
    id<MTLBuffer> buf_icb_args;
    id<MTLIndirectCommandBuffer> icb_static;
    id<MTLIndirectCommandBuffer> icb_dynamic;
    uint32_t stage_max_stages;
    uint32_t stage_rows;
    uint32_t stage_cols;
    uint32_t stage_weight_stages;
    uint32_t static_icb_built_stages;
    uint32_t static_icb_built_grid;
    uint32_t static_icb_built_tg;

    id<MTLBuffer> buf_slc;
    id<MTLBuffer> buf_slc_sink;
    uint64_t      buf_slc_bytes;

    int has_metal4;
    id  q4;
    id  alloc4;
    id  cmd4;
    id  arg4;
    id  res4;

    id<MTLCommandQueue> q_comp;
    id<MTLBuffer>       buf_comp_a;
    id<MTLBuffer>       buf_comp_b;
    uint32_t            comp_n;
    uint32_t            comp_hz;
    _Atomic int         comp_running;
    _Atomic uint64_t    comp_frames;
    pthread_t           comp_thread;
}
@end

@implementation MetalCtxObj
@end

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, BOOL support_icb
) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal_bridge: missing function %s\n", [name UTF8String]);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = support_icb;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
    if (!pso) {
        fprintf(stderr, "metal_bridge: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static void refresh_metal4_residency(MetalCtxObj* c) {
    if (!c->has_metal4) return;
    if (@available(macOS 26.0, *)) {
        NSError* err = nil;
        MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
        rdesc.initialCapacity = 32;
        id<MTLResidencySet> rset = [c->dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!rset) return;
        id<MTLAllocation> allocs[16];
        NSUInteger n = 0;
        if (c->buf_W)            allocs[n++] = c->buf_W;
        if (c->buf_act_a)        allocs[n++] = c->buf_act_a;
        if (c->buf_act_b)        allocs[n++] = c->buf_act_b;
        if (c->buf_stage_params) allocs[n++] = c->buf_stage_params;
        if (c->buf_events)       allocs[n++] = c->buf_events;
        if (c->buf_timed_out)    allocs[n++] = c->buf_timed_out;
        if (c->buf_prog_out)     allocs[n++] = c->buf_prog_out;
        if (c->buf_icb_args)     allocs[n++] = c->buf_icb_args;
        if (c->icb_static)       allocs[n++] = c->icb_static;
        if (c->icb_dynamic)      allocs[n++] = c->icb_dynamic;
        if (n > 0) [rset addAllocations:allocs count:n];
        [rset commit];
        [rset requestResidency];
        id<MTL4CommandQueue> q4 = c->q4;
        if (c->res4) {
            [q4 removeResidencySet:c->res4];
        }
        [q4 addResidencySet:rset];
        c->res4 = rset;
    }
}

MetalCtx* metal_init(const char* shader_src, DeviceInfo* out_info) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "metal_bridge: no Metal GPU device found\n");
            return NULL;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 26.0, *)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        } else if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        }
        opts.mathMode = MTLMathModeSafe;

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:shader_src];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal_bridge: shader compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        MetalCtxObj* c = [MetalCtxObj new];
        c->dev = dev;
        c->q3  = [dev newCommandQueue];
        c->lib = lib;

        c->pso_prog_low     = make_pso(dev, lib, @"k_probe_progress_low", NO);
        c->pso_prog_high    = make_pso(dev, lib, @"k_probe_progress_highreg", NO);
        c->pso_coh_plain    = make_pso(dev, lib, @"k_probe_coherence_plain", NO);
        c->pso_coh_coherent = make_pso(dev, lib, @"k_probe_coherence_coherent", NO);
        c->pso_poll_plain   = make_pso(dev, lib, @"k_probe_poll_plain", NO);
        c->pso_poll_coherent = make_pso(dev, lib, @"k_probe_poll_coherent", NO);
        c->pso_stage_disp   = make_pso(dev, lib, @"k_stage_dispatch", YES);
        c->pso_encode_icb   = make_pso(dev, lib, @"k_encode_icb", NO);
        c->pso_pers_gridbar = make_pso(dev, lib, @"k_persistent_gridbar", NO);
        c->pso_pers_event   = make_pso(dev, lib, @"k_persistent_event_counter", NO);
        c->pso_slc_single   = make_pso(dev, lib, @"k_slc_pass_single", NO);
        c->pso_slc_pers     = make_pso(dev, lib, @"k_slc_pass_persistent", NO);
        c->pso_compositor   = make_pso(dev, lib, @"k_compositor_frame", NO);

        if (!c->pso_prog_low || !c->pso_prog_high || !c->pso_stage_disp ||
            !c->pso_encode_icb || !c->pso_pers_gridbar || !c->pso_pers_event) {
            return NULL;
        }

        c->buf_prog_out = [dev newBufferWithLength:sizeof(ProgressOutC) options:MTLResourceStorageModeShared];
        // 4096 x 32 u32 slots = 512 KB: two halves of 32 slots per TG, so up to 2048 TGs
        c->buf_pingpong = [dev newBufferWithLength:4096 * 32 * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        c->has_metal4 = 0;
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
            id<MTL4CommandBuffer> cmd4 = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* ad = [MTL4ArgumentTableDescriptor new];
            ad.maxBufferBindCount = 8;
            ad.initializeBindings = YES;
            id<MTL4ArgumentTable> arg4 = [dev newArgumentTableWithDescriptor:ad error:&err];
            if (q4 && alloc4 && cmd4 && arg4) {
                c->has_metal4 = 1;
                c->q4 = q4;
                c->alloc4 = alloc4;
                c->cmd4 = cmd4;
                c->arg4 = arg4;
            }
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->device_name, [[dev name] UTF8String], sizeof(out_info->device_name) - 1);
            out_info->recommended_max_working_set = (uint64_t)[dev recommendedMaxWorkingSetSize];
            out_info->max_threadgroup_mem         = (uint64_t)[dev maxThreadgroupMemoryLength];
            out_info->max_threads_per_tg_low      = (uint32_t)[c->pso_prog_low maxTotalThreadsPerThreadgroup];
            out_info->max_threads_per_tg_high     = (uint32_t)[c->pso_prog_high maxTotalThreadsPerThreadgroup];
            out_info->simd_width                  = (uint32_t)[c->pso_prog_low threadExecutionWidth];
            out_info->has_metal4                  = (uint32_t)c->has_metal4;
            out_info->has_unified_memory          = (uint32_t)[dev hasUnifiedMemory];
            out_info->static_tg_mem_low           = (uint32_t)[c->pso_prog_low staticThreadgroupMemoryLength];
            out_info->static_tg_mem_high          = (uint32_t)[c->pso_prog_high staticThreadgroupMemoryLength];
        }

        return (MetalCtx*)CFBridgingRetain(c);
    }
}

void metal_destroy(MetalCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        metal_compositor_stop(ctx);
        MetalCtxObj* c = (__bridge_transfer MetalCtxObj*)ctx;
        (void)c;
    }
}

ProgressResult metal_run_progress_probe(
    MetalCtx* ctx,
    uint32_t kernel_kind,
    uint32_t grid_size,
    uint32_t tg_size,
    uint32_t tg_mem_bytes,
    uint32_t num_barriers,
    uint32_t max_spin,
    uint32_t work_iters
) {
    ProgressResult res;
    memset(&res, 0, sizeof(res));
    @autoreleasepool {
        MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
        memset([c->buf_prog_out contents], 0, sizeof(ProgressOutC));
        memset([c->buf_pingpong contents], 0, 4096 * 32 * sizeof(uint32_t));

        id<MTLComputePipelineState> pso = c->pso_prog_low;
        uint32_t reg_mode = 0;
        BOOL needs_tg_mem = YES;
        if (kernel_kind == 1) { pso = c->pso_prog_high; reg_mode = 2; }
        else if (kernel_kind == 2) { pso = c->pso_coh_plain;    reg_mode = 0; needs_tg_mem = NO; }
        else if (kernel_kind == 3) { pso = c->pso_coh_plain;    reg_mode = 1; needs_tg_mem = NO; }
        else if (kernel_kind == 4) { pso = c->pso_coh_coherent; reg_mode = 0; needs_tg_mem = NO; }
        else if (kernel_kind == 5) { pso = c->pso_coh_coherent; reg_mode = 1; needs_tg_mem = NO; }
        else if (kernel_kind >= 10 && kernel_kind <= 12) { pso = c->pso_poll_plain;    reg_mode = kernel_kind - 10; needs_tg_mem = NO; }
        else if (kernel_kind >= 13 && kernel_kind <= 15) { pso = c->pso_poll_coherent; reg_mode = kernel_kind - 13; needs_tg_mem = NO; }

        if (tg_size > [pso maxTotalThreadsPerThreadgroup]) {
            res.cmd_status = -1;
            return res;
        }

        ProgressParamsC p = { grid_size, num_barriers, max_spin, work_iters, reg_mode };
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_prog_out offset:0 atIndex:0];
        [enc setBuffer:c->buf_pingpong offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        if (needs_tg_mem) {
            uint32_t alloc_tg = tg_mem_bytes < 16 ? 16 : ((tg_mem_bytes + 15u) & ~15u);
            [enc setThreadgroupMemoryLength:alloc_tg atIndex:0];
        }
        [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];

        double t0 = now_ms();
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = now_ms();

        res.wall_ms = t1 - t0;
        res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        res.cmd_status = (int32_t)[cb status];

        ProgressOutC* out = (ProgressOutC*)[c->buf_prog_out contents];
        res.arrived_init   = out->arrived_init;
        res.max_concurrent = out->max_concurrent;
        res.timed_out      = out->timed_out;
        res.completed_tgs  = out->completed_tgs;
        res.coherence_errs = out->coherence_errs;
        res.total_spins    = out->total_spins;
    }
    return res;
}

int metal_prepare_stage_buffers(
    MetalCtx* ctx,
    uint32_t max_stages,
    uint32_t rows,
    uint32_t cols,
    uint32_t weight_stages
) {
    @autoreleasepool {
        MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
        uint32_t safe_rows = rows < 64 ? 64 : rows;
        uint32_t safe_cols = cols < 64 ? 64 : cols;
        size_t w_stage_bytes = (size_t)safe_rows * (size_t)safe_cols * sizeof(float);
        size_t w_total_bytes = w_stage_bytes * (size_t)(weight_stages > 0 ? weight_stages : 1);
        size_t act_bytes = (size_t)(safe_rows > safe_cols ? safe_rows : safe_cols) * sizeof(float);

        c->buf_W = [c->dev newBufferWithLength:w_total_bytes options:MTLResourceStorageModeShared];
        c->buf_act_init = [c->dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
        c->buf_act_a = [c->dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
        c->buf_act_b = [c->dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
        c->buf_stage_params = [c->dev newBufferWithLength:(size_t)max_stages * sizeof(StageParamsC) options:MTLResourceStorageModeShared];
        c->buf_events = [c->dev newBufferWithLength:(size_t)max_stages * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        c->buf_timed_out = [c->dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        c->buf_icb_args = [c->dev newBufferWithLength:sizeof(IcbArgBufC) options:MTLResourceStorageModeShared];

        if (!c->buf_W || !c->buf_act_a || !c->buf_act_b) return -1;

        // Deterministic weights & initial activation vector
        float* wp = (float*)[c->buf_W contents];
        size_t n_w = w_total_bytes / sizeof(float);
        uint32_t rng = 0x12345678u;
        for (size_t i = 0; i < n_w; i++) {
            rng = rng * 1664525u + 1013904223u;
            wp[i] = ((float)(rng >> 16) * (1.0f / 32768.0f) - 1.0f) * 0.05f;
        }
        float* xp = (float*)[c->buf_act_init contents];
        size_t n_a = act_bytes / sizeof(float);
        for (size_t i = 0; i < n_a; i++) {
            xp[i] = sinf((float)(i + 1) * 0.137f);
        }

        MTLIndirectCommandBufferDescriptor* icb_desc = [MTLIndirectCommandBufferDescriptor new];
        icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        icb_desc.inheritPipelineState = NO;
        icb_desc.inheritBuffers = NO;
        icb_desc.maxKernelBufferBindCount = 4;

        c->icb_static  = [c->dev newIndirectCommandBufferWithDescriptor:icb_desc maxCommandCount:max_stages options:MTLResourceStorageModeShared];
        c->icb_dynamic = [c->dev newIndirectCommandBufferWithDescriptor:icb_desc maxCommandCount:max_stages options:MTLResourceStorageModeShared];
        if (!c->icb_static || !c->icb_dynamic) {
            fprintf(stderr, "metal_bridge: failed to allocate ICB\n");
            return -2;
        }

        c->stage_max_stages = max_stages;
        c->stage_rows = rows;
        c->stage_cols = cols;
        c->stage_weight_stages = weight_stages;
        c->static_icb_built_stages = 0;

        refresh_metal4_residency(c);
        return 0;
    }
}

BenchResult metal_run_stage_tier(
    MetalCtx* ctx,
    uint32_t tier,
    uint32_t num_stages,
    uint32_t rows,
    uint32_t cols,
    uint32_t weight_stages,
    uint32_t grid_size,
    uint32_t tg_size,
    uint32_t max_spin,
    float*   out_act_sample,
    uint32_t sample_len
) {
    BenchResult res;
    memset(&res, 0, sizeof(res));
    @autoreleasepool {
        MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
        uint32_t safe_rows = rows < 64 ? 64 : rows;
        uint32_t safe_cols = cols < 64 ? 64 : cols;
        size_t act_bytes = (size_t)(safe_rows > safe_cols ? safe_rows : safe_cols) * sizeof(float);
        memcpy([c->buf_act_a contents], [c->buf_act_init contents], act_bytes);
        memset([c->buf_act_b contents], 0, act_bytes);

        uint32_t weight_stride = (rows > 0 && cols > 0) ? (rows * (cols >> 2u)) : 0u;
        StageParamsC* sp = (StageParamsC*)[c->buf_stage_params contents];
        for (uint32_t s = 0; s < num_stages; s++) {
            sp[s].num_stages    = num_stages;
            sp[s].rows          = rows;
            sp[s].cols          = cols;
            sp[s].grid_size     = grid_size;
            sp[s].stage_idx     = s;
            sp[s].weight_stride = weight_stride;
            sp[s].weight_stages = weight_stages > 0 ? weight_stages : 1;
            sp[s].max_spin      = max_spin;
        }

        if (tier == 0) {
            // Tier 0: Metal 3 Multi-Encoder (separate computeCommandEncoder per stage!)
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            for (uint32_t s = 0; s < num_stages; s++) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:c->pso_stage_disp];
                [enc setBuffer:c->buf_W offset:0 atIndex:0];
                [enc setBuffer:c->buf_act_a offset:0 atIndex:1];
                [enc setBuffer:c->buf_act_b offset:0 atIndex:2];
                [enc setBuffer:c->buf_stage_params offset:(size_t)s * sizeof(StageParamsC) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
        } else if (tier == 1) {
            // Tier 1a: Metal 3 Single-Encoder + memoryBarrier (BaseRT / llama.cpp style!)
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            [enc setComputePipelineState:c->pso_stage_disp];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_act_a offset:0 atIndex:1];
            [enc setBuffer:c->buf_act_b offset:0 atIndex:2];
            for (uint32_t s = 0; s < num_stages; s++) {
                [enc setBuffer:c->buf_stage_params offset:(size_t)s * sizeof(StageParamsC) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                if (s + 1 < num_stages) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
        } else if (tier == 2) {
            // Tier 1b: Metal 4 Unified MTL4ComputeCommandEncoder + barrierAfterEncoderStages!
            if (!c->has_metal4) {
                res.cmd_status = -99;
                return res;
            }
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue>     q4     = c->q4;
                id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer>    cmd4   = c->cmd4;
                id<MTL4ArgumentTable>    arg4   = c->arg4;

                [alloc4 reset];
                double t0 = now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                if (c->res4) [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];
                [enc setComputePipelineState:c->pso_stage_disp];
                [arg4 setAddress:[c->buf_W gpuAddress] atIndex:0];
                [arg4 setAddress:[c->buf_act_a gpuAddress] atIndex:1];
                [arg4 setAddress:[c->buf_act_b gpuAddress] atIndex:2];
                uint64_t sp_base = [c->buf_stage_params gpuAddress];
                for (uint32_t s = 0; s < num_stages; s++) {
                    [arg4 setAddress:(sp_base + (uint64_t)s * sizeof(StageParamsC)) atIndex:3];
                    [enc setArgumentTable:arg4];
                    [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                    if (s + 1 < num_stages) {
                        [enc barrierAfterEncoderStages:MTLStageDispatch
                                   beforeEncoderStages:MTLStageDispatch
                                     visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                }
                [enc endEncoding];
                [cmd4 endCommandBuffer];

                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                __block double gpu_dur_ms = 0.0;
                __block int32_t st_code = 4;
                MTL4CommitOptions* copts = [MTL4CommitOptions new];
                [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    if ([fb error] != nil) {
                        st_code = 5;
                    }
                    gpu_dur_ms = ([fb GPUEndTime] - [fb GPUStartTime]) * 1000.0;
                    dispatch_semaphore_signal(sem);
                }];
                id<MTL4CommandBuffer> arr[1] = { cmd4 };
                [q4 commit:arr count:1 options:copts];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                double t1 = now_ms();
                res.wall_ms = t1 - t0;
                res.gpu_ms = gpu_dur_ms;
                res.cmd_status = st_code;
            }
        } else if (tier == 3) {
            // Tier 2a: Pre-encoded Static ICB (built once on CPU, executed in 1 command!)
            if (c->static_icb_built_stages != num_stages ||
                c->static_icb_built_grid != grid_size ||
                c->static_icb_built_tg != tg_size) {
                [c->icb_static resetWithRange:NSMakeRange(0, c->stage_max_stages)];
                for (uint32_t s = 0; s < num_stages; s++) {
                    id<MTLIndirectComputeCommand> icmd = [c->icb_static indirectComputeCommandAtIndex:s];
                    [icmd setComputePipelineState:c->pso_stage_disp];
                    [icmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
                    [icmd setKernelBuffer:c->buf_act_a offset:0 atIndex:1];
                    [icmd setKernelBuffer:c->buf_act_b offset:0 atIndex:2];
                    [icmd setKernelBuffer:c->buf_stage_params offset:(size_t)s * sizeof(StageParamsC) atIndex:3];
                    if (s > 0) [icmd setBarrier];
                    [icmd concurrentDispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                                   threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                }
                c->static_icb_built_stages = num_stages;
                c->static_icb_built_grid = grid_size;
                c->static_icb_built_tg = tg_size;
            }
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:c->buf_W usage:MTLResourceUsageRead];
            [enc useResource:c->buf_act_a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_act_b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_stage_params usage:MTLResourceUsageRead];
            [enc executeCommandsInBuffer:c->icb_static withRange:NSMakeRange(0, num_stages)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
        } else if (tier == 4) {
            // Tier 2b: Dynamic GPU-Driven ICB Work-Graph (GPU encodes ICB + executes it in 1 cmdbuf!)
            IcbArgBufC* ia = (IcbArgBufC*)[c->buf_icb_args contents];
            ia->icb_id            = [c->icb_dynamic gpuResourceID]._impl;
            ia->pso_id            = [c->pso_stage_disp gpuResourceID]._impl;
            ia->w_all_addr        = [c->buf_W gpuAddress];
            ia->act_a_addr        = [c->buf_act_a gpuAddress];
            ia->act_b_addr        = [c->buf_act_b gpuAddress];
            ia->stage_params_addr = [c->buf_stage_params gpuAddress];
            ia->num_stages        = num_stages;
            ia->grid_size         = grid_size;
            ia->tg_size           = tg_size;
            ia->_pad              = 0;

            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            // Reset dynamic ICB on GPU blit encoder? Or overwrite all [0..num_stages) directly in k_encode_icb!
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:c->icb_dynamic usage:MTLResourceUsageWrite | MTLResourceUsageRead];
            [enc useResource:c->buf_W usage:MTLResourceUsageRead];
            [enc useResource:c->buf_act_a usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_act_b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_stage_params usage:MTLResourceUsageRead];

            [enc setComputePipelineState:c->pso_encode_icb];
            [enc setBuffer:c->buf_icb_args offset:0 atIndex:0];
            uint32_t enc_tg = num_stages < 64 ? 64 : ((num_stages + 31u) & ~31u);
            [enc dispatchThreads:MTLSizeMake(num_stages, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(enc_tg < 256 ? enc_tg : 256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc executeCommandsInBuffer:c->icb_dynamic withRange:NSMakeRange(0, num_stages)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
        } else if (tier == 5) {
            // Tier 3a: True Persistent Megakernel (Global Sense-Reversing Atomic Barrier!)
            memset([c->buf_prog_out contents], 0, sizeof(ProgressOutC));
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:c->pso_pers_gridbar];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_act_a offset:0 atIndex:1];
            [enc setBuffer:c->buf_act_b offset:0 atIndex:2];
            [enc setBuffer:c->buf_stage_params offset:0 atIndex:3];
            [enc setBuffer:c->buf_prog_out offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
            ProgressOutC* out = (ProgressOutC*)[c->buf_prog_out contents];
            res.timed_out = out->timed_out;
        } else if (tier == 6) {
            // Tier 3b: True Persistent Megakernel (Event-Tensor Monotonic Counters!)
            memset([c->buf_events contents], 0, (size_t)num_stages * sizeof(uint32_t));
            memset([c->buf_timed_out contents], 0, sizeof(uint32_t));
            double t0 = now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:c->pso_pers_event];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_act_a offset:0 atIndex:1];
            [enc setBuffer:c->buf_act_b offset:0 atIndex:2];
            [enc setBuffer:c->buf_stage_params offset:0 atIndex:3];
            [enc setBuffer:c->buf_events offset:0 atIndex:4];
            [enc setBuffer:c->buf_timed_out offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = now_ms();
            res.wall_ms = t1 - t0;
            res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            res.cmd_status = (int32_t)[cb status];
            res.timed_out = *(uint32_t*)[c->buf_timed_out contents];
        }

        // Compute final activation checksum for exactness verification across tiers!
        id<MTLBuffer> final_buf = ((num_stages & 1u) == 0u) ? c->buf_act_a : c->buf_act_b;
        const float* fp = (const float*)[final_buf contents];
        double chk = 0.0;
        for (uint32_t i = 0; i < rows; i++) {
            chk += (double)fp[i] * (1.0 + 0.001 * (double)(i & 31u));
        }
        res.checksum = (float)chk;
        res.first_val = (rows > 0) ? fp[0] : 0.0f;
        if (out_act_sample && sample_len > 0) {
            uint32_t copy_n = sample_len < rows ? sample_len : rows;
            memcpy(out_act_sample, fp, copy_n * sizeof(float));
        }
    }
    return res;
}

BenchResult metal_run_slc_probe(
    MetalCtx* ctx,
    uint32_t persistent,
    uint64_t bytes,
    uint32_t num_loops,
    uint32_t grid_size,
    uint32_t tg_size,
    uint32_t max_spin
) {
    BenchResult res;
    memset(&res, 0, sizeof(res));
    @autoreleasepool {
        MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
        if (!c->buf_slc || c->buf_slc_bytes < bytes) {
            c->buf_slc = [c->dev newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
            c->buf_slc_sink = [c->dev newBufferWithLength:4096 * sizeof(float) options:MTLResourceStorageModeShared];
            c->buf_slc_bytes = bytes;
            float* p = (float*)[c->buf_slc contents];
            size_t nf = bytes / sizeof(float);
            for (size_t i = 0; i < nf; i += 64) p[i] = 1.0f;
        }

        SlcParamsC sp = { (uint32_t)(bytes / 16u), num_loops, grid_size, max_spin };
        memset([c->buf_prog_out contents], 0, sizeof(ProgressOutC));

        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!persistent) {
            [enc setComputePipelineState:c->pso_slc_single];
            [enc setBuffer:c->buf_slc offset:0 atIndex:0];
            [enc setBuffer:c->buf_slc_sink offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            for (uint32_t lp = 0; lp < num_loops; lp++) {
                [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                if (lp + 1 < num_loops) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        } else {
            [enc setComputePipelineState:c->pso_slc_pers];
            [enc setBuffer:c->buf_slc offset:0 atIndex:0];
            [enc setBuffer:c->buf_slc_sink offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc setBuffer:c->buf_prog_out offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(grid_size, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = now_ms();

        res.wall_ms = t1 - t0;
        res.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        res.cmd_status = (int32_t)[cb status];
        if (persistent) {
            ProgressOutC* out = (ProgressOutC*)[c->buf_prog_out contents];
            res.timed_out = out->timed_out;
        }
    }
    return res;
}

static void* compositor_worker(void* arg) {
    MetalCtxObj* c = (__bridge MetalCtxObj*)arg;
    uint32_t sleep_us = (c->comp_hz > 0) ? (1000000u / c->comp_hz) : 0u;
    while (atomic_load(&c->comp_running)) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [c->q_comp commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:c->pso_compositor];
            [enc setBuffer:c->buf_comp_a offset:0 atIndex:0];
            [enc setBuffer:c->buf_comp_b offset:0 atIndex:1];
            uint32_t n = c->comp_n;
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            atomic_fetch_add(&c->comp_frames, 1);
        }
        if (sleep_us > 0) usleep(sleep_us);
    }
    return NULL;
}

void metal_compositor_start(MetalCtx* ctx, uint32_t frame_mb, uint32_t target_hz) {
    @autoreleasepool {
        MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
        if (atomic_load(&c->comp_running)) return;
        size_t bytes = (size_t)frame_mb * 1024ull * 1024ull;
        c->q_comp = [c->dev newCommandQueue];
        c->buf_comp_a = [c->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        c->buf_comp_b = [c->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        c->comp_n = (uint32_t)(bytes / 16u);
        c->comp_hz = target_hz;
        atomic_store(&c->comp_frames, 0);
        atomic_store(&c->comp_running, 1);
        pthread_create(&c->comp_thread, NULL, compositor_worker, (__bridge void*)c);
    }
}

uint64_t metal_compositor_stop(MetalCtx* ctx) {
    MetalCtxObj* c = (__bridge MetalCtxObj*)ctx;
    if (!atomic_exchange(&c->comp_running, 0)) return 0;
    pthread_join(c->comp_thread, NULL);
    return atomic_load(&c->comp_frames);
}
