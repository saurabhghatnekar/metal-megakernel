#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import "qwen3_w12_bridge.h"

static double w12_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) * 1e-6;
}

typedef struct {
    uint32_t tok_id;
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t grid_size;
    uint32_t chain_idx;
    uint32_t write_tok_idx;
    uint32_t _pad[2];
} W12StepArgsC;

typedef struct {
    uint32_t bar_count;
    uint32_t timed_out;
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t surv_count;
    uint32_t pad[3];
} W12BarrierStateC;

@interface Qwen3W12CtxObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> q3;
    id<MTLLibrary> lib;

    id<MTLComputePipelineState> pso_body_pers;
    id<MTLComputePipelineState> pso_pers;
    id<MTLComputePipelineState> pso_pers_bf16h;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_qkv;
    id<MTLComputePipelineState> pso_attn;
    id<MTLComputePipelineState> pso_oproj;
    id<MTLComputePipelineState> pso_mlp_gu;
    id<MTLComputePipelineState> pso_mlp_down;
    id<MTLComputePipelineState> pso_head_bf16;
    id<MTLComputePipelineState> pso_head_s1;
    id<MTLComputePipelineState> pso_head_s2b;
    id<MTLComputePipelineState> pso_head_s2v;
    id<MTLComputePipelineState> pso_argmax;

    id<MTLBuffer> buf_W;
    id<MTLBuffer> buf_md;
    id<MTLBuffer> buf_step_args;
    id<MTLBuffer> buf_cos;
    id<MTLBuffer> buf_sin;
    id<MTLBuffer> buf_kv_k;
    id<MTLBuffer> buf_kv_v;
    id<MTLBuffer> buf_scratch;
    id<MTLBuffer> buf_state;
    id<MTLBuffer> buf_out_toks;
    id<MTLBuffer> buf_w12;
    id<MTLBuffer> buf_w12_rp;
    id<MTLBuffer> buf_w12_patch;
    id<MTLBuffer> buf_head_q4;
    id<MTLBuffer> buf_head_scales;
    id<MTLBuffer> buf_head_err;
    id<MTLBuffer> buf_head_ub;

    uint32_t max_ctx;
    uint32_t certified_gmax;
    uint32_t default_grid;

    int has_metal4;
    id  q4;
    id  alloc4;
    id  cmd4;
    id  arg4;
    id  res4;
}
@end

@implementation Qwen3W12CtxObj
@end

static id<MTLComputePipelineState> w12_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "qwen3_w12_bridge: missing function %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "qwen3_w12_bridge: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static void w12_bind_all_m3(id<MTLComputeCommandEncoder> enc, Qwen3W12CtxObj* c) {
    [enc setBuffer:c->buf_W offset:0 atIndex:0];
    [enc setBuffer:c->buf_md offset:0 atIndex:1];
    [enc setBuffer:c->buf_cos offset:0 atIndex:3];
    [enc setBuffer:c->buf_sin offset:0 atIndex:4];
    [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
    [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
    [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
    [enc setBuffer:c->buf_state offset:0 atIndex:8];
    [enc setBuffer:c->buf_out_toks offset:0 atIndex:9];
    [enc setBuffer:c->buf_w12 offset:0 atIndex:10];
    [enc setBuffer:c->buf_w12_rp offset:0 atIndex:11];
    [enc setBuffer:c->buf_w12_patch offset:0 atIndex:12];
    [enc setBuffer:c->buf_head_q4 offset:0 atIndex:13];
    [enc setBuffer:c->buf_head_scales offset:0 atIndex:14];
    [enc setBuffer:c->buf_head_err offset:0 atIndex:15];
    [enc setBuffer:c->buf_head_ub offset:0 atIndex:16];
}

static uint32_t certify_w12_pso_gmax(Qwen3W12CtxObj* c, id<MTLComputePipelineState> pso, const char* label) {
    Qwen3W12ModelDesc* md = (Qwen3W12ModelDesc*)[c->buf_md contents];
    uint32_t saved_spin = md->max_spin;
    md->max_spin = 400000;
    uint32_t lo = 16, hi = 240, best = 16;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) / 2;
        memset([c->buf_state contents], 0, sizeof(W12BarrierStateC));
        W12StepArgsC* sa = (W12StepArgsC*)[c->buf_step_args contents];
        sa[0].tok_id = 1; sa[0].pos = 0; sa[0].layer_idx = 0; sa[0].grid_size = mid;
        sa[0].chain_idx = 0; sa[0].write_tok_idx = 0xFFFFFFFFu;

        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        w12_bind_all_m3(enc, c);
        [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        W12BarrierStateC* st = (W12BarrierStateC*)[c->buf_state contents];
        if ([cb status] == MTLCommandBufferStatusCompleted && st->timed_out == 0) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    md->max_spin = saved_spin;
    fprintf(stderr, "[cert-w12] %s: maxTG=%lu tgMem=%lu G_max=%u\n",
            label,
            (unsigned long)[pso maxTotalThreadsPerThreadgroup],
            (unsigned long)[pso staticThreadgroupMemoryLength], best);
    return best;
}

static uint32_t certify_w12_persistent_gmax(Qwen3W12CtxObj* c) {
    uint32_t g_body = certify_w12_pso_gmax(c, c->pso_body_pers, "k_qwen3_w12_body_persistent (T3-Hybrid)");
    uint32_t g1     = certify_w12_pso_gmax(c, c->pso_pers,      "k_qwen3_w12_persistent (monolithic 2-stage)");
    uint32_t g2     = certify_w12_pso_gmax(c, c->pso_pers_bf16h,"k_qwen3_w12_pers_bf16head");
    (void)g1; (void)g2;
    return g_body; // T3-Hybrid uses k_qwen3_w12_body_persistent + standalone 2-stage head at G=240!
}

Qwen3W12Ctx* qwen3_w12_init(
    const char* shader_src,
    void* mmap_ptr, size_t mmap_len,
    const Qwen3W12ModelDesc* desc,
    const uint32_t* w12_data, size_t w12_u32_len,
    const uint32_t* patch_rp, size_t rp_u32_len,
    const uint32_t* patch_entries, size_t patch_u32_len,
    const uint32_t* head_q4, size_t head_q4_u32_len,
    const uint16_t* head_scales, size_t head_scales_u16_len,
    const float* head_err, size_t head_err_f32_len,
    uint32_t max_ctx,
    Qwen3Info* out_info
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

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
            fprintf(stderr, "qwen3_w12_bridge: shader compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        Qwen3W12CtxObj* c = [Qwen3W12CtxObj new];
        c->dev = dev;
        c->q3  = [dev newCommandQueue];
        c->lib = lib;
        c->max_ctx = max_ctx;

        c->pso_body_pers  = w12_make_pso(dev, lib, @"k_qwen3_w12_body_persistent");
        c->pso_pers       = w12_make_pso(dev, lib, @"k_qwen3_w12_persistent");
        c->pso_pers_bf16h = w12_make_pso(dev, lib, @"k_qwen3_w12_pers_bf16head");
        c->pso_embed      = w12_make_pso(dev, lib, @"k_w12_embed");
        c->pso_qkv        = w12_make_pso(dev, lib, @"k_w12_qkv");
        c->pso_attn       = w12_make_pso(dev, lib, @"k_w12_attn");
        c->pso_oproj      = w12_make_pso(dev, lib, @"k_w12_oproj");
        c->pso_mlp_gu     = w12_make_pso(dev, lib, @"k_w12_mlp_gu");
        c->pso_mlp_down   = w12_make_pso(dev, lib, @"k_w12_mlp_down");
        c->pso_head_bf16  = w12_make_pso(dev, lib, @"k_w12_head_bf16");
        c->pso_head_s1    = w12_make_pso(dev, lib, @"k_w12_head_s1");
        c->pso_head_s2b   = w12_make_pso(dev, lib, @"k_w12_head_s2_bound");
        c->pso_head_s2v   = w12_make_pso(dev, lib, @"k_w12_head_s2_verify");
        c->pso_argmax     = w12_make_pso(dev, lib, @"k_w12_argmax");

        if (!c->pso_body_pers || !c->pso_pers || !c->pso_pers_bf16h || !c->pso_embed || !c->pso_qkv || !c->pso_attn ||
            !c->pso_oproj || !c->pso_mlp_gu || !c->pso_mlp_down ||
            !c->pso_head_bf16 || !c->pso_head_s1 || !c->pso_head_s2b || !c->pso_head_s2v || !c->pso_argmax) {
            return NULL;
        }

        c->buf_W = [dev newBufferWithBytesNoCopy:mmap_ptr length:mmap_len
                                         options:MTLResourceStorageModeShared deallocator:nil];
        c->buf_md = [dev newBufferWithBytes:desc length:sizeof(Qwen3W12ModelDesc)
                                    options:MTLResourceStorageModeShared];
        c->buf_step_args = [dev newBufferWithLength:8192 * sizeof(W12StepArgsC)
                                            options:MTLResourceStorageModeShared];

        size_t rope_bytes = (size_t)max_ctx * 64 * sizeof(float);
        c->buf_cos = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        c->buf_sin = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        float* cp = (float*)[c->buf_cos contents];
        float* sp = (float*)[c->buf_sin contents];
        double inv_freq[64];
        for (int i = 0; i < 64; i++) inv_freq[i] = 1.0 / pow(1000000.0, (double)(2 * i) / 128.0);
        for (uint32_t pos = 0; pos < max_ctx; pos++) {
            for (int i = 0; i < 64; i++) {
                double ang = (double)pos * inv_freq[i];
                cp[(size_t)pos * 64 + i] = (float)cos(ang);
                sp[(size_t)pos * 64 + i] = (float)sin(ang);
            }
        }

        size_t kv_bytes = (size_t)28 * 8 * max_ctx * 128 * sizeof(uint16_t);
        c->buf_kv_k    = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_kv_v    = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_scratch = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        c->buf_state   = [dev newBufferWithLength:sizeof(W12BarrierStateC) options:MTLResourceStorageModeShared];
        c->buf_out_toks = [dev newBufferWithLength:2048 * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        // Copy packed W12 + Certified Group-32 INT4 Head buffers into GPU shared memory!
        c->buf_w12         = [dev newBufferWithBytes:w12_data length:w12_u32_len * 4 options:MTLResourceStorageModeShared];
        c->buf_w12_rp      = [dev newBufferWithBytes:patch_rp length:rp_u32_len * 4 options:MTLResourceStorageModeShared];
        c->buf_w12_patch   = [dev newBufferWithBytes:patch_entries length:(patch_u32_len > 0 ? patch_u32_len * 4 : 16) options:MTLResourceStorageModeShared];
        c->buf_head_q4     = [dev newBufferWithBytes:head_q4 length:head_q4_u32_len * 4 options:MTLResourceStorageModeShared];
        c->buf_head_scales = [dev newBufferWithBytes:head_scales length:head_scales_u16_len * 2 options:MTLResourceStorageModeShared];
        c->buf_head_err    = [dev newBufferWithBytes:head_err length:head_err_f32_len * 4 options:MTLResourceStorageModeShared];
        c->buf_head_ub     = [dev newBufferWithLength:151936 * sizeof(float) options:MTLResourceStorageModePrivate];

        // Metal 4 setup
        c->has_metal4 = 0;
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
            id<MTL4CommandBuffer> cmd4 = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* ad = [MTL4ArgumentTableDescriptor new];
            ad.maxBufferBindCount = 18;
            ad.initializeBindings = YES;
            id<MTL4ArgumentTable> arg4 = [dev newArgumentTableWithDescriptor:ad error:&err];
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 32;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
            if (q4 && alloc4 && cmd4 && arg4 && rset) {
                id<MTLAllocation> allocs[17] = {
                    c->buf_W, c->buf_md, c->buf_step_args, c->buf_cos, c->buf_sin,
                    c->buf_kv_k, c->buf_kv_v, c->buf_scratch, c->buf_state, c->buf_out_toks,
                    c->buf_w12, c->buf_w12_rp, c->buf_w12_patch,
                    c->buf_head_q4, c->buf_head_scales, c->buf_head_err, c->buf_head_ub
                };
                [rset addAllocations:allocs count:17];
                [rset commit];
                [rset requestResidency];
                [q4 addResidencySet:rset];
                c->has_metal4 = 1;
                c->q4 = q4; c->alloc4 = alloc4; c->cmd4 = cmd4; c->arg4 = arg4; c->res4 = rset;
            }
        }

        c->certified_gmax = certify_w12_persistent_gmax(c);
        uint32_t safe_max = (c->certified_gmax * 85u) / 100u;
        c->default_grid = (safe_max >= 128u) ? 128u : safe_max;
        if (c->default_grid < 16) c->default_grid = c->certified_gmax;

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->device_name, [[dev name] UTF8String], sizeof(out_info->device_name) - 1);
            out_info->has_metal4         = (uint32_t)c->has_metal4;
            out_info->pers_max_tg        = (uint32_t)[c->pso_body_pers maxTotalThreadsPerThreadgroup];
            out_info->pers_static_tg_mem = (uint32_t)[c->pso_body_pers staticThreadgroupMemoryLength];
            out_info->certified_gmax     = c->certified_gmax;
            out_info->default_grid       = c->default_grid;
        }
        return (Qwen3W12Ctx*)CFBridgingRetain(c);
    }
}

void qwen3_w12_destroy(Qwen3W12Ctx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        Qwen3W12CtxObj* c = (__bridge_transfer Qwen3W12CtxObj*)ctx;
        (void)c;
    }
}

Qwen3W12StepOut qwen3_w12_step(
    Qwen3W12Ctx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t use_2stage_head
) {
    Qwen3W12StepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        Qwen3W12CtxObj* c = (__bridge Qwen3W12CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        Qwen3W12ModelDesc* md = (Qwen3W12ModelDesc*)[c->buf_md contents];
        md->grid_size = G;
        md->use_2stage_head = use_2stage_head;

        W12StepArgsC* sa = (W12StepArgsC*)[c->buf_step_args contents];
        for (uint32_t l = 0; l < 28; l++) {
            sa[l].tok_id = tok_id; sa[l].pos = pos; sa[l].layer_idx = l;
            sa[l].grid_size = G; sa[l].chain_idx = 0; sa[l].write_tok_idx = 0xFFFFFFFFu;
        }
        memset([c->buf_state contents], 0, sizeof(W12BarrierStateC));

        if (tier == 0) {
            double t0 = w12_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            w12_bind_all_m3(enc, c);
            [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
            [enc setComputePipelineState:c->pso_embed];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            for (uint32_t l = 0; l < 28; l++) {
                [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(W12StepArgsC) atIndex:2];
                [enc setComputePipelineState:c->pso_qkv];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_attn];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_oproj];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_mlp_gu];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_mlp_down];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
            [enc setComputePipelineState:c->pso_head_s1];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_head_s2b];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_head_s2v];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_argmax];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = w12_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 1) {
            if (!c->has_metal4) { out.cmd_status = -99; return out; }
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue>     q4     = c->q4;
                id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer>    cmd4   = c->cmd4;
                id<MTL4ArgumentTable>    arg4   = c->arg4;
                [alloc4 reset];
                double t0 = w12_now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];

                [arg4 setAddress:[c->buf_W gpuAddress] atIndex:0];
                [arg4 setAddress:[c->buf_md gpuAddress] atIndex:1];
                uint64_t sa_base = [c->buf_step_args gpuAddress];
                [arg4 setAddress:sa_base atIndex:2];
                [arg4 setAddress:[c->buf_cos gpuAddress] atIndex:3];
                [arg4 setAddress:[c->buf_sin gpuAddress] atIndex:4];
                [arg4 setAddress:[c->buf_kv_k gpuAddress] atIndex:5];
                [arg4 setAddress:[c->buf_kv_v gpuAddress] atIndex:6];
                [arg4 setAddress:[c->buf_scratch gpuAddress] atIndex:7];
                [arg4 setAddress:[c->buf_state gpuAddress] atIndex:8];
                [arg4 setAddress:[c->buf_out_toks gpuAddress] atIndex:9];
                [arg4 setAddress:[c->buf_w12 gpuAddress] atIndex:10];
                [arg4 setAddress:[c->buf_w12_rp gpuAddress] atIndex:11];
                [arg4 setAddress:[c->buf_w12_patch gpuAddress] atIndex:12];
                [arg4 setAddress:[c->buf_head_q4 gpuAddress] atIndex:13];
                [arg4 setAddress:[c->buf_head_scales gpuAddress] atIndex:14];
                [arg4 setAddress:[c->buf_head_err gpuAddress] atIndex:15];
                [arg4 setAddress:[c->buf_head_ub gpuAddress] atIndex:16];

                [enc setArgumentTable:arg4];
                [enc setComputePipelineState:c->pso_embed];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                for (uint32_t l = 0; l < 28; l++) {
                    [arg4 setAddress:(sa_base + (uint64_t)l * sizeof(W12StepArgsC)) atIndex:2];
                    [enc setArgumentTable:arg4];
                    [enc setComputePipelineState:c->pso_qkv];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    [enc setComputePipelineState:c->pso_attn];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    [enc setComputePipelineState:c->pso_oproj];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    [enc setComputePipelineState:c->pso_mlp_gu];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    [enc setComputePipelineState:c->pso_mlp_down];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [arg4 setAddress:sa_base atIndex:2];
                [enc setArgumentTable:arg4];
                [enc setComputePipelineState:c->pso_head_s1];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [enc setComputePipelineState:c->pso_head_s2b];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [enc setComputePipelineState:c->pso_head_s2v];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                [enc setComputePipelineState:c->pso_argmax];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cmd4 endCommandBuffer];

                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                __block double gpu_dur = 0.0;
                __block int32_t stc = 4;
                MTL4CommitOptions* copts = [MTL4CommitOptions new];
                [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    if ([fb error] != nil) stc = 5;
                    gpu_dur = ([fb GPUEndTime] - [fb GPUStartTime]) * 1000.0;
                    dispatch_semaphore_signal(sem);
                }];
                id<MTL4CommandBuffer> arr[1] = { cmd4 };
                [q4 commit:arr count:1 options:copts];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                double t1 = w12_now_ms();
                out.wall_ms = t1 - t0;
                out.gpu_ms = gpu_dur;
                out.cmd_status = stc;
            }
        } else {
            // T3-Hybrid: 1 persistent dispatch for ALL 28 layers + standalone head at G_head = 240!
            uint32_t G_head = 240u;
            sa[28].tok_id = tok_id; sa[28].pos = pos; sa[28].layer_idx = 0;
            sa[28].grid_size = G_head; sa[28].chain_idx = 0; sa[28].write_tok_idx = 0xFFFFFFFFu;

            double t0 = w12_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            w12_bind_all_m3(enc, c);
            [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
            [enc setComputePipelineState:c->pso_body_pers];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setBuffer:c->buf_step_args offset:28 * sizeof(W12StepArgsC) atIndex:2];
            if (use_2stage_head) {
                [enc setComputePipelineState:c->pso_head_s1];
                [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_head_s2b];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_head_s2v];
                [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                [enc setComputePipelineState:c->pso_head_bf16];
                [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc setComputePipelineState:c->pso_argmax];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = w12_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        }

        W12BarrierStateC* st = (W12BarrierStateC*)[c->buf_state contents];
        out.out_tok       = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out     = st->timed_out;
        out.surv_count    = st->surv_count;
    }
    return out;
}

Qwen3W12StepOut qwen3_w12_persistent_chain(
    Qwen3W12Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t use_2stage_head,
    uint32_t* out_toks
) {
    Qwen3W12StepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        Qwen3W12CtxObj* c = (__bridge Qwen3W12CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        uint32_t N = (n_steps > 512) ? 512 : n_steps;
        Qwen3W12ModelDesc* md = (Qwen3W12ModelDesc*)[c->buf_md contents];
        md->grid_size = G;
        md->use_2stage_head = use_2stage_head;

        W12StepArgsC* sa = (W12StepArgsC*)[c->buf_step_args contents];
        for (uint32_t s = 0; s < N; s++) {
            sa[s].tok_id = start_tok; sa[s].pos = start_pos + s; sa[s].layer_idx = 0;
            sa[s].grid_size = G; sa[s].chain_idx = s; sa[s].write_tok_idx = s;
        }
        memset([c->buf_state contents], 0, sizeof(W12BarrierStateC));

        // VSync-bounded double-buffered 2-token CBs (~6.5 ms/CB < 8.33 ms 120 Hz VSync!):
        // Zero GPU bubbles between CBs AND 0 IOGPU interactivity faults!
        uint32_t G_head = 240u;
        for (uint32_t s = 0; s < N; s++) {
            sa[N + s].tok_id = start_tok; sa[N + s].pos = start_pos + s; sa[N + s].layer_idx = 0;
            sa[N + s].grid_size = G_head; sa[N + s].chain_idx = s; sa[N + s].write_tok_idx = s;
        }
        double t0 = w12_now_ms();
        uint32_t done = 0;
        id<MTLCommandBuffer> prev_cb = nil;
        double gpu_sum = 0.0;
        int32_t status = 4;
        while (done < N) {
            uint32_t k = (N - done > 2u) ? 2u : (N - done);
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            w12_bind_all_m3(enc, c);
            for (uint32_t j = 0; j < k; j++) {
                uint32_t s = done + j;
                [enc setBuffer:c->buf_step_args offset:(size_t)s * sizeof(W12StepArgsC) atIndex:2];
                [enc setComputePipelineState:c->pso_body_pers];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setBuffer:c->buf_step_args offset:(size_t)(N + s) * sizeof(W12StepArgsC) atIndex:2];
                if (use_2stage_head) {
                    [enc setComputePipelineState:c->pso_head_s1];
                    [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:c->pso_head_s2b];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:c->pso_head_s2v];
                    [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    [enc setComputePipelineState:c->pso_head_bf16];
                    [enc dispatchThreadgroups:MTLSizeMake(G_head, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc setComputePipelineState:c->pso_argmax];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (j + 1 < k) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            if (prev_cb != nil) {
                [prev_cb waitUntilCompleted];
                int32_t stc = (int32_t)[prev_cb status];
                if (stc != 4) {
                    status = stc;
                    fprintf(stderr, "[qwen3_w12_chain] cmd_status=%d err=%s\n",
                            stc, [[[prev_cb error] localizedDescription] UTF8String]);
                }
                gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
            }
            prev_cb = cb;
            done += k;
        }
        if (prev_cb != nil) {
            [prev_cb waitUntilCompleted];
            int32_t stc = (int32_t)[prev_cb status];
            if (stc != 4) {
                status = stc;
                fprintf(stderr, "[qwen3_w12_chain] cmd_status=%d err=%s\n",
                        stc, [[[prev_cb error] localizedDescription] UTF8String]);
            }
            gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
        }
        double t1 = w12_now_ms();

        out.wall_ms = t1 - t0;
        out.gpu_ms = gpu_sum;
        out.cmd_status = status;
        W12BarrierStateC* st = (W12BarrierStateC*)[c->buf_state contents];
        out.out_tok = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out = st->timed_out;
        out.surv_count = st->surv_count;
        if (out_toks && N > 0) {
            memcpy(out_toks, [c->buf_out_toks contents], (size_t)N * sizeof(uint32_t));
        }
    }
    return out;
}

Qwen3W12StepOut qwen3_w12_m3_chain(
    Qwen3W12Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
) {
    Qwen3W12StepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        Qwen3W12CtxObj* c = (__bridge Qwen3W12CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? 240u : grid_size;
        uint32_t N = (n_steps > 256) ? 256 : n_steps;
        Qwen3W12ModelDesc* md = (Qwen3W12ModelDesc*)[c->buf_md contents];
        md->grid_size = G;
        md->use_2stage_head = 1;

        W12StepArgsC* sa = (W12StepArgsC*)[c->buf_step_args contents];
        for (uint32_t s = 0; s < N; s++) {
            for (uint32_t l = 0; l < 28; l++) {
                W12StepArgsC* a = &sa[s * 28 + l];
                a->tok_id = start_tok; a->pos = start_pos + s; a->layer_idx = l;
                a->grid_size = G; a->chain_idx = s; a->write_tok_idx = s;
            }
        }
        memset([c->buf_state contents], 0, sizeof(W12BarrierStateC));

        // Double-buffered 2-token CBs for Tier 1a M3 (G=240 unrestricted, zero host bubbles!)
        double t0 = w12_now_ms();
        uint32_t done = 0;
        id<MTLCommandBuffer> prev_cb = nil;
        double gpu_sum = 0.0;
        int32_t status = 4;
        while (done < N) {
            uint32_t k = (N - done > 2u) ? 2u : (N - done);
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            w12_bind_all_m3(enc, c);
            for (uint32_t j = 0; j < k; j++) {
                uint32_t s = done + j;
                size_t base_off = (size_t)(s * 28) * sizeof(W12StepArgsC);
                [enc setBuffer:c->buf_step_args offset:base_off atIndex:2];
                [enc setComputePipelineState:c->pso_embed];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (uint32_t l = 0; l < 28; l++) {
                    [enc setBuffer:c->buf_step_args offset:base_off + (size_t)l * sizeof(W12StepArgsC) atIndex:2];
                    [enc setComputePipelineState:c->pso_qkv];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->pso_attn];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->pso_oproj];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->pso_mlp_gu];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:c->pso_mlp_down];
                    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc setBuffer:c->buf_step_args offset:base_off atIndex:2];
                [enc setComputePipelineState:c->pso_head_s1];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:c->pso_head_s2b];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:c->pso_head_s2v];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:c->pso_argmax];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (j + 1 < k) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding];
            [cb commit];
            if (prev_cb != nil) {
                [prev_cb waitUntilCompleted];
                if ([prev_cb status] != MTLCommandBufferStatusCompleted) status = (int32_t)[prev_cb status];
                gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
            }
            prev_cb = cb;
            done += k;
        }
        if (prev_cb != nil) {
            [prev_cb waitUntilCompleted];
            if ([prev_cb status] != MTLCommandBufferStatusCompleted) status = (int32_t)[prev_cb status];
            gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
        }
        double t1 = w12_now_ms();
        out.wall_ms = t1 - t0;
        out.gpu_ms = gpu_sum;
        out.cmd_status = status;
        W12BarrierStateC* st = (W12BarrierStateC*)[c->buf_state contents];
        out.out_tok = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out = st->timed_out;
        out.surv_count = st->surv_count;
        if (out_toks && N > 0) {
            memcpy(out_toks, [c->buf_out_toks contents], (size_t)N * sizeof(uint32_t));
        }
    }
    return out;
}

static double w12_time_stage(
    Qwen3W12CtxObj* c, id<MTLComputePipelineState> pso, uint32_t gx, uint32_t reps, uint32_t iters
) {
    for (uint32_t w = 0; w < 2; w++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        w12_bind_all_m3(enc, c);
        for (uint32_t r = 0; r < reps; r++) {
            [enc setBuffer:c->buf_step_args offset:(size_t)(r % 28u) * sizeof(W12StepArgsC) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    double sum = 0.0;
    for (uint32_t it = 0; it < iters; it++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        w12_bind_all_m3(enc, c);
        for (uint32_t r = 0; r < reps; r++) {
            [enc setBuffer:c->buf_step_args offset:(size_t)(r % 28u) * sizeof(W12StepArgsC) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        sum += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }
    return sum / (double)iters;
}

void qwen3_w12_profile_phases(
    Qwen3W12Ctx* ctx, uint32_t pos, uint32_t grid_size, uint32_t iters, Qwen3W12PhaseProfile* out_prof
) {
    @autoreleasepool {
        Qwen3W12CtxObj* c = (__bridge Qwen3W12CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        Qwen3W12ModelDesc* md = (Qwen3W12ModelDesc*)[c->buf_md contents];
        md->grid_size = G;
        W12StepArgsC* sa = (W12StepArgsC*)[c->buf_step_args contents];
        for (uint32_t l = 0; l < 28; l++) {
            sa[l].tok_id = 4710; sa[l].pos = pos; sa[l].layer_idx = l; sa[l].grid_size = G;
            sa[l].chain_idx = 0; sa[l].write_tok_idx = 0xFFFFFFFFu;
        }
        out_prof->qkv_ms      = w12_time_stage(c, c->pso_qkv, G, 28, iters);
        out_prof->attn_ms     = w12_time_stage(c, c->pso_attn, 16, 28, iters);
        out_prof->oproj_ms    = w12_time_stage(c, c->pso_oproj, G, 28, iters);
        out_prof->mlp_gu_ms   = w12_time_stage(c, c->pso_mlp_gu, G, 28, iters);
        out_prof->mlp_down_ms = w12_time_stage(c, c->pso_mlp_down, G, 28, iters);
        out_prof->head_s1_ms  = w12_time_stage(c, c->pso_head_s1, G, 1, iters);
        // Run s2_bound once so exact_L is populated before timing s2_verify
        w12_time_stage(c, c->pso_head_s2b, 1, 1, 1);
        out_prof->head_s2_ms  = w12_time_stage(c, c->pso_head_s2v, G, 1, iters);
    }
}
