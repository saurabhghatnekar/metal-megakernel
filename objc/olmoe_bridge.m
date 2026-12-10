#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import "olmoe_bridge.h"

static double om_now_ms(void) {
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
    uint32_t epoch_base;
    uint32_t _pad;
} OlmoeStepArgsC;

typedef struct {
    uint32_t bar_count;
    uint32_t timed_out;
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t pad[4];
} OlmoeBarrierStateC;

typedef struct {
    uint64_t icb_id;
    uint64_t p_embed;
    uint64_t p_ln;
    uint64_t p_qkv;
    uint64_t p_qkr;
    uint64_t p_attn;
    uint64_t p_oproj;
    uint64_t p_router;
    uint64_t p_topk;
    uint64_t p_mgu;
    uint64_t p_mdown;
    uint64_t p_head;
    uint64_t p_argmax;
    uint64_t W0;
    uint64_t W1;
    uint64_t W2;
    uint64_t md;
    uint64_t args_arr;
    uint64_t sc;
    uint64_t k_cache;
    uint64_t v_cache;
    uint64_t st;
    uint64_t logits_out;
    uint64_t cos_tbl;
    uint64_t sin_tbl;
    uint32_t grid_size;
    uint32_t _pad;
} OlmoeIcbArgsC;

#define OM_ICB_CMD_COUNT 147u
#define OM_BARRIERS_PER_TOK 146u
#define OM_VOCAB 50304u

@interface OlmoeCtxObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> q3;
    id<MTLLibrary> lib;

    id<MTLComputePipelineState> pso_pers;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_ln;
    id<MTLComputePipelineState> pso_qkv;
    id<MTLComputePipelineState> pso_qkr;
    id<MTLComputePipelineState> pso_attn;
    id<MTLComputePipelineState> pso_oproj;
    id<MTLComputePipelineState> pso_router;
    id<MTLComputePipelineState> pso_topk;
    id<MTLComputePipelineState> pso_mgu;
    id<MTLComputePipelineState> pso_mdown;
    id<MTLComputePipelineState> pso_head;
    id<MTLComputePipelineState> pso_argmax;
    id<MTLComputePipelineState> pso_encode_icb;

    id<MTLBuffer> buf_W0;
    id<MTLBuffer> buf_W1;
    id<MTLBuffer> buf_W2;
    id<MTLBuffer> buf_md;
    id<MTLBuffer> buf_step_args; // 9216 * sizeof(OlmoeStepArgsC)
    id<MTLBuffer> buf_scratch;   // 131072 bytes
    id<MTLBuffer> buf_kv_k;
    id<MTLBuffer> buf_kv_v;
    id<MTLBuffer> buf_state;
    id<MTLBuffer> buf_logits;
    id<MTLBuffer> buf_out_toks;
    id<MTLBuffer> buf_icb_args;
    id<MTLBuffer> buf_cos;
    id<MTLBuffer> buf_sin;

    id<MTLIndirectCommandBuffer> icb_dynamic;

    uint32_t max_ctx;
    uint32_t certified_gmax;
    uint32_t default_grid;

    int has_metal4;
    id  q4;
    id  alloc4[2];
    id  cmd4[2];
    id  arg4[2];
    id  res4;
    id<MTLEvent> ev4;
    uint64_t ev4_val;
}
@end

@implementation OlmoeCtxObj
@end

static id<MTLComputePipelineState> om_make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, BOOL support_icb
) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "olmoe_bridge: missing function %s\n", [name UTF8String]);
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
        fprintf(stderr, "olmoe_bridge: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

// Fast startup co-residency certifier using probe mode pos == 0xFFFFFFFFu (4 barriers, <10 ms total!)
static uint32_t certify_olmoe_gmax(OlmoeCtxObj* c) {
    OlmoeModelDesc* md = (OlmoeModelDesc*)[c->buf_md contents];
    uint32_t saved_spin = md->max_spin;
    md->max_spin = 400000;

    uint32_t lo = 16, hi = 240, best = 16;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) / 2;
        memset([c->buf_state contents], 0, sizeof(OlmoeBarrierStateC));
        OlmoeStepArgsC* sa = (OlmoeStepArgsC*)[c->buf_step_args contents];
        memset(sa, 0, sizeof(OlmoeStepArgsC));
        sa[0].pos = 0xFFFFFFFFu;
        sa[0].grid_size = mid;
        sa[0].write_tok_idx = 0xFFFFFFFFu;
        sa[0].epoch_base = 0;

        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->pso_pers];
        [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
        [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
        [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
        [enc setBuffer:c->buf_md offset:0 atIndex:3];
        [enc setBuffer:c->buf_step_args offset:0 atIndex:4];
        [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
        [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
        [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:c->buf_logits offset:0 atIndex:9];
        [enc setBuffer:c->buf_cos offset:0 atIndex:10];
        [enc setBuffer:c->buf_sin offset:0 atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        OlmoeBarrierStateC* st = (OlmoeBarrierStateC*)[c->buf_state contents];
        if ([cb status] == MTLCommandBufferStatusCompleted && st->timed_out == 0) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    md->max_spin = saved_spin;
    fprintf(stderr, "[cert-olmoe] k_om_persistent: maxTG=%lu tgMem=%lu B G_max=%u\n",
            (unsigned long)[c->pso_pers maxTotalThreadsPerThreadgroup],
            (unsigned long)[c->pso_pers staticThreadgroupMemoryLength], best);
    return best;
}

OlmoeCtx* olmoe_init(
    const char* shader_src,
    void* shard0_ptr, size_t shard0_len,
    void* shard1_ptr, size_t shard1_len,
    void* shard2_ptr, size_t shard2_len,
    const OlmoeModelDesc* desc,
    uint32_t max_ctx,
    OlmoeInfo* out_info
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "olmoe_bridge: no Metal GPU device\n");
            return NULL;
        }

        double t_init0 = om_now_ms();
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
            fprintf(stderr, "olmoe_bridge: shader compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        OlmoeCtxObj* c = [OlmoeCtxObj new];
        c->dev = dev;
        c->q3  = [dev newCommandQueue];
        c->lib = lib;
        c->max_ctx = max_ctx;

        c->pso_pers       = om_make_pso(dev, lib, @"k_om_persistent", NO);
        c->pso_embed      = om_make_pso(dev, lib, @"k_om_embed_ln0", YES);
        c->pso_ln         = om_make_pso(dev, lib, @"k_om_input_ln", YES);
        c->pso_qkv        = om_make_pso(dev, lib, @"k_om_qkv", YES);
        c->pso_qkr        = om_make_pso(dev, lib, @"k_om_qknorm_rope", YES);
        c->pso_attn       = om_make_pso(dev, lib, @"k_om_attn", YES);
        c->pso_oproj      = om_make_pso(dev, lib, @"k_om_oproj_resid", YES);
        c->pso_router     = om_make_pso(dev, lib, @"k_om_postln_router", YES);
        c->pso_topk       = om_make_pso(dev, lib, @"k_om_router_topk", YES);
        c->pso_mgu        = om_make_pso(dev, lib, @"k_om_moe_gu", YES);
        c->pso_mdown      = om_make_pso(dev, lib, @"k_om_moe_down", YES);
        c->pso_head       = om_make_pso(dev, lib, @"k_om_lm_head", YES);
        c->pso_argmax     = om_make_pso(dev, lib, @"k_om_argmax", YES);
        c->pso_encode_icb = om_make_pso(dev, lib, @"k_om_encode_icb", NO);

        if (!c->pso_pers || !c->pso_embed || !c->pso_ln || !c->pso_qkv || !c->pso_qkr ||
            !c->pso_attn || !c->pso_oproj || !c->pso_router || !c->pso_topk ||
            !c->pso_mgu || !c->pso_mdown || !c->pso_head || !c->pso_argmax || !c->pso_encode_icb) {
            return NULL;
        }
        double t_comp = om_now_ms();

        c->buf_W0 = [dev newBufferWithBytesNoCopy:shard0_ptr length:shard0_len
                                          options:MTLResourceStorageModeShared deallocator:nil];
        c->buf_W1 = [dev newBufferWithBytesNoCopy:shard1_ptr length:shard1_len
                                          options:MTLResourceStorageModeShared deallocator:nil];
        c->buf_W2 = [dev newBufferWithBytesNoCopy:shard2_ptr length:shard2_len
                                          options:MTLResourceStorageModeShared deallocator:nil];
        if (!c->buf_W0 || !c->buf_W1 || !c->buf_W2) {
            fprintf(stderr, "olmoe_bridge: newBufferWithBytesNoCopy failed (%zu, %zu, %zu)\n",
                    shard0_len, shard1_len, shard2_len);
            return NULL;
        }

        c->buf_md        = [dev newBufferWithBytes:desc length:sizeof(OlmoeModelDesc) options:MTLResourceStorageModeShared];
        c->buf_step_args = [dev newBufferWithLength:9216 * sizeof(OlmoeStepArgsC) options:MTLResourceStorageModeShared];
        c->buf_scratch   = [dev newBufferWithLength:131072 options:MTLResourceStorageModeShared];

        size_t kv_bytes  = (size_t)OM_LAYERS * (size_t)max_ctx * 2048 * sizeof(uint16_t);
        c->buf_kv_k      = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_kv_v      = [dev newBufferWithLength:kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_state     = [dev newBufferWithLength:sizeof(OlmoeBarrierStateC) options:MTLResourceStorageModeShared];
        c->buf_logits    = [dev newBufferWithLength:OM_VOCAB * sizeof(float) options:MTLResourceStorageModeShared];
        c->buf_out_toks  = [dev newBufferWithLength:2048 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        c->buf_icb_args  = [dev newBufferWithLength:sizeof(OlmoeIcbArgsC) options:MTLResourceStorageModeShared];

        // Precompute exact FP32 NeoX RoPE table (theta = 10000.0, DH = 128 -> 64 freqs)
        size_t rope_bytes = (size_t)max_ctx * 64 * sizeof(float);
        c->buf_cos = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        c->buf_sin = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        float* cp = (float*)[c->buf_cos contents];
        float* sp = (float*)[c->buf_sin contents];
        double inv_freq[64];
        for (int i = 0; i < 64; i++) inv_freq[i] = 1.0 / pow(10000.0, (double)(2 * i) / 128.0);
        for (uint32_t p = 0; p < max_ctx; p++) {
            for (int i = 0; i < 64; i++) {
                double ang = (double)p * inv_freq[i];
                cp[(size_t)p * 64 + i] = (float)cos(ang);
                sp[(size_t)p * 64 + i] = (float)sin(ang);
            }
        }

        MTLIndirectCommandBufferDescriptor* idesc = [MTLIndirectCommandBufferDescriptor new];
        idesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        idesc.inheritPipelineState = NO;
        idesc.inheritBuffers = NO;
        idesc.maxKernelBufferBindCount = 12;
        c->icb_dynamic = [dev newIndirectCommandBufferWithDescriptor:idesc
                                                     maxCommandCount:152
                                                             options:MTLResourceStorageModeShared];

        // Metal 4 setup
        c->has_metal4 = 0;
        c->ev4 = [dev newEvent];
        c->ev4_val = 0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTL4CommandAllocator> a0 = [dev newCommandAllocator];
            id<MTL4CommandAllocator> a1 = [dev newCommandAllocator];
            id<MTL4CommandBuffer> cb0 = [dev newCommandBuffer];
            id<MTL4CommandBuffer> cb1 = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* ad = [MTL4ArgumentTableDescriptor new];
            ad.maxBufferBindCount = 14;
            ad.initializeBindings = YES;
            id<MTL4ArgumentTable> at0 = [dev newArgumentTableWithDescriptor:ad error:&err];
            id<MTL4ArgumentTable> at1 = [dev newArgumentTableWithDescriptor:ad error:&err];
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 32;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
            if (q4 && a0 && a1 && cb0 && cb1 && at0 && at1 && rset) {
                id<MTLAllocation> allocs[15] = {
                    c->buf_W0, c->buf_W1, c->buf_W2, c->buf_md, c->buf_step_args,
                    c->buf_scratch, c->buf_kv_k, c->buf_kv_v, c->buf_state,
                    c->buf_logits, c->buf_out_toks, c->buf_icb_args, c->icb_dynamic,
                    c->buf_cos, c->buf_sin
                };
                [rset addAllocations:allocs count:15];
                [rset commit];
                [rset requestResidency];
                [q4 addResidencySet:rset];
                c->has_metal4 = 1;
                c->q4 = q4;
                c->alloc4[0] = a0; c->alloc4[1] = a1;
                c->cmd4[0]   = cb0; c->cmd4[1]  = cb1;
                c->arg4[0]   = at0; c->arg4[1]  = at1;
                c->res4 = rset;
            }
        }
#endif
        double t_res = om_now_ms();
        c->certified_gmax = certify_olmoe_gmax(c);
        double t_cert = om_now_ms();
        fprintf(stderr, "[init-olmoe] compile=%.1fms | buf+residency=%.1fms | cert=%.1fms\n",
                t_comp - t_init0, t_res - t_comp, t_cert - t_res);

        // Apply 15% WindowServer headroom (capped cleanly at 128)
        uint32_t safe_max = (c->certified_gmax * 85u) / 100u;
        c->default_grid = (safe_max > 128u) ? 128u : safe_max;
        if (c->default_grid < 16u) c->default_grid = c->certified_gmax;

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->device_name, [[dev name] UTF8String], sizeof(out_info->device_name) - 1);
            out_info->has_metal4         = (uint32_t)c->has_metal4;
            out_info->pers_max_tg        = (uint32_t)[c->pso_pers maxTotalThreadsPerThreadgroup];
            out_info->pers_static_tg_mem = (uint32_t)[c->pso_pers staticThreadgroupMemoryLength];
            out_info->certified_gmax     = c->certified_gmax;
            out_info->default_grid       = c->default_grid;
        }
        return (OlmoeCtx*)CFBridgingRetain(c);
    }
}

void olmoe_destroy(OlmoeCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge_transfer OlmoeCtxObj*)ctx;
        (void)c;
    }
}

static void encode_m3_single_token(
    OlmoeCtxObj* c,
    id<MTLComputeCommandEncoder> enc,
    size_t sa_base_idx,
    uint32_t G,
    BOOL first_in_enc
) {
    if (!first_in_enc) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [enc setBuffer:c->buf_step_args offset:sa_base_idx * sizeof(OlmoeStepArgsC) atIndex:4];
    [enc setComputePipelineState:c->pso_embed];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (uint32_t l = 0; l < OM_LAYERS; l++) {
        size_t off = (sa_base_idx + l) * sizeof(OlmoeStepArgsC);
        [enc setBuffer:c->buf_step_args offset:off atIndex:4];
        if (l > 0) {
            [enc setComputePipelineState:c->pso_ln];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc setComputePipelineState:c->pso_qkv];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_qkr];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_attn];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_oproj];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_router];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_topk];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_mgu];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_mdown];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc setBuffer:c->buf_step_args offset:(sa_base_idx + 16) * sizeof(OlmoeStepArgsC) atIndex:4];
    [enc setComputePipelineState:c->pso_ln];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setBuffer:c->buf_step_args offset:(sa_base_idx + 17) * sizeof(OlmoeStepArgsC) atIndex:4];
    [enc setComputePipelineState:c->pso_head];
    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:c->pso_argmax];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
API_AVAILABLE(macos(26.0))
static void encode_m4_single_token(
    OlmoeCtxObj* c,
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg4,
    uint64_t sa_gpu_base,
    size_t sa_base_idx,
    uint32_t G,
    BOOL first_in_enc
) {
    if (!first_in_enc) {
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    }
    [arg4 setAddress:(sa_gpu_base + sa_base_idx * sizeof(OlmoeStepArgsC)) atIndex:4];
    [enc setArgumentTable:arg4];
    [enc setComputePipelineState:c->pso_embed];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

    for (uint32_t l = 0; l < OM_LAYERS; l++) {
        [arg4 setAddress:(sa_gpu_base + (sa_base_idx + l) * sizeof(OlmoeStepArgsC)) atIndex:4];
        [enc setArgumentTable:arg4];
        if (l > 0) {
            [enc setComputePipelineState:c->pso_ln];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [enc setComputePipelineState:c->pso_qkv];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_qkr];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_attn];
        [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_oproj];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_router];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_topk];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_mgu];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

        [enc setComputePipelineState:c->pso_mdown];
        [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [arg4 setAddress:(sa_gpu_base + (sa_base_idx + 16) * sizeof(OlmoeStepArgsC)) atIndex:4];
    [enc setArgumentTable:arg4];
    [enc setComputePipelineState:c->pso_ln];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

    [arg4 setAddress:(sa_gpu_base + (sa_base_idx + 17) * sizeof(OlmoeStepArgsC)) atIndex:4];
    [enc setArgumentTable:arg4];
    [enc setComputePipelineState:c->pso_head];
    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

    [enc setComputePipelineState:c->pso_argmax];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
#endif

static void fill_step_args_18(
    OlmoeStepArgsC* sa,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t G,
    uint32_t chain_idx,
    uint32_t write_tok_idx
) {
    for (uint32_t i = 0; i < 18; i++) {
        sa[i].tok_id        = tok_id;
        sa[i].pos           = pos;
        sa[i].layer_idx     = (i <= 16) ? i : 0;
        sa[i].grid_size     = G;
        sa[i].chain_idx     = (i == 0) ? chain_idx : 0;
        sa[i].write_tok_idx = (i == 17) ? write_tok_idx : 0xFFFFFFFFu;
        sa[i].epoch_base    = 0;
        sa[i]._pad          = 0;
    }
}

OlmoeStepOut olmoe_step(
    OlmoeCtx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t dump_logits
) {
    OlmoeStepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge OlmoeCtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        if (G > 512u) G = 512u;

        OlmoeModelDesc* md = (OlmoeModelDesc*)[c->buf_md contents];
        md->dump_logits = dump_logits;
        md->grid_size   = G;

        OlmoeStepArgsC* sa = (OlmoeStepArgsC*)[c->buf_step_args contents];
        fill_step_args_18(sa, tok_id, pos, G, 0, 0xFFFFFFFFu);
        memset([c->buf_state contents], 0, sizeof(OlmoeBarrierStateC));

        if (tier == 0) {
            double t0 = om_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
            [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
            [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
            [enc setBuffer:c->buf_md offset:0 atIndex:3];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_logits offset:0 atIndex:9];
            [enc setBuffer:c->buf_cos offset:0 atIndex:10];
            [enc setBuffer:c->buf_sin offset:0 atIndex:11];

            encode_m3_single_token(c, enc, 0, G, YES);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = om_now_ms();
            out.wall_ms    = t1 - t0;
            out.gpu_ms     = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 1) {
            if (!c->has_metal4) { out.cmd_status = -99; return out; }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue>     q4     = c->q4;
                id<MTL4CommandAllocator> alloc4 = c->alloc4[0];
                id<MTL4CommandBuffer>    cmd4   = c->cmd4[0];
                id<MTL4ArgumentTable>    arg4   = c->arg4[0];
                [alloc4 reset];
                double t0 = om_now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];

                [arg4 setAddress:[c->buf_W0 gpuAddress] atIndex:0];
                [arg4 setAddress:[c->buf_W1 gpuAddress] atIndex:1];
                [arg4 setAddress:[c->buf_W2 gpuAddress] atIndex:2];
                [arg4 setAddress:[c->buf_md gpuAddress] atIndex:3];
                [arg4 setAddress:[c->buf_scratch gpuAddress] atIndex:5];
                [arg4 setAddress:[c->buf_kv_k gpuAddress] atIndex:6];
                [arg4 setAddress:[c->buf_kv_v gpuAddress] atIndex:7];
                [arg4 setAddress:[c->buf_state gpuAddress] atIndex:8];
                [arg4 setAddress:[c->buf_logits gpuAddress] atIndex:9];
                [arg4 setAddress:[c->buf_cos gpuAddress] atIndex:10];
                [arg4 setAddress:[c->buf_sin gpuAddress] atIndex:11];

                encode_m4_single_token(c, enc, arg4, [c->buf_step_args gpuAddress], 0, G, YES);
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
                double t1 = om_now_ms();
                out.wall_ms    = t1 - t0;
                out.gpu_ms     = gpu_dur;
                out.cmd_status = stc;
            }
#endif
        } else if (tier == 2) {
            OlmoeIcbArgsC* ia = (OlmoeIcbArgsC*)[c->buf_icb_args contents];
            ia->icb_id     = [c->icb_dynamic gpuResourceID]._impl;
            ia->p_embed    = [c->pso_embed gpuResourceID]._impl;
            ia->p_ln       = [c->pso_ln gpuResourceID]._impl;
            ia->p_qkv      = [c->pso_qkv gpuResourceID]._impl;
            ia->p_qkr      = [c->pso_qkr gpuResourceID]._impl;
            ia->p_attn     = [c->pso_attn gpuResourceID]._impl;
            ia->p_oproj    = [c->pso_oproj gpuResourceID]._impl;
            ia->p_router   = [c->pso_router gpuResourceID]._impl;
            ia->p_topk     = [c->pso_topk gpuResourceID]._impl;
            ia->p_mgu      = [c->pso_mgu gpuResourceID]._impl;
            ia->p_mdown    = [c->pso_mdown gpuResourceID]._impl;
            ia->p_head     = [c->pso_head gpuResourceID]._impl;
            ia->p_argmax   = [c->pso_argmax gpuResourceID]._impl;
            ia->W0         = [c->buf_W0 gpuAddress];
            ia->W1         = [c->buf_W1 gpuAddress];
            ia->W2         = [c->buf_W2 gpuAddress];
            ia->md         = [c->buf_md gpuAddress];
            ia->args_arr   = [c->buf_step_args gpuAddress];
            ia->sc         = [c->buf_scratch gpuAddress];
            ia->k_cache    = [c->buf_kv_k gpuAddress];
            ia->v_cache    = [c->buf_kv_v gpuAddress];
            ia->st         = [c->buf_state gpuAddress];
            ia->logits_out = [c->buf_logits gpuAddress];
            ia->cos_tbl    = [c->buf_cos gpuAddress];
            ia->sin_tbl    = [c->buf_sin gpuAddress];
            ia->grid_size  = G;
            ia->_pad       = 0;

            double t0 = om_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:c->icb_dynamic usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_W0 usage:MTLResourceUsageRead];
            [enc useResource:c->buf_W1 usage:MTLResourceUsageRead];
            [enc useResource:c->buf_W2 usage:MTLResourceUsageRead];
            [enc useResource:c->buf_md usage:MTLResourceUsageRead];
            [enc useResource:c->buf_step_args usage:MTLResourceUsageRead];
            [enc useResource:c->buf_scratch usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_kv_k usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_kv_v usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_state usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_logits usage:MTLResourceUsageWrite];
            [enc useResource:c->buf_cos usage:MTLResourceUsageRead];
            [enc useResource:c->buf_sin usage:MTLResourceUsageRead];

            [enc setComputePipelineState:c->pso_encode_icb];
            [enc setBuffer:c->buf_icb_args offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc executeCommandsInBuffer:c->icb_dynamic withRange:NSMakeRange(0, OM_ICB_CMD_COUNT)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = om_now_ms();
            out.wall_ms    = t1 - t0;
            out.gpu_ms     = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 3) {
            double t0 = om_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:c->pso_pers];
            [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
            [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
            [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
            [enc setBuffer:c->buf_md offset:0 atIndex:3];
            [enc setBuffer:c->buf_step_args offset:0 atIndex:4];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_logits offset:0 atIndex:9];
            [enc setBuffer:c->buf_cos offset:0 atIndex:10];
            [enc setBuffer:c->buf_sin offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = om_now_ms();
            out.wall_ms    = t1 - t0;
            out.gpu_ms     = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        }

        OlmoeBarrierStateC* st = (OlmoeBarrierStateC*)[c->buf_state contents];
        out.out_tok       = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out     = st->timed_out;
    }
    return out;
}

OlmoeStepOut olmoe_persistent_chain(
    OlmoeCtx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
) {
    OlmoeStepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge OlmoeCtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        if (G > 512u) G = 512u;
        uint32_t N = (n_steps > 512u) ? 512u : n_steps;

        OlmoeModelDesc* md = (OlmoeModelDesc*)[c->buf_md contents];
        md->dump_logits = 0;
        md->grid_size   = G;

        OlmoeStepArgsC* sa = (OlmoeStepArgsC*)[c->buf_step_args contents];
        for (uint32_t s = 0; s < N; s++) {
            sa[s].tok_id        = start_tok;
            sa[s].pos           = start_pos + s;
            sa[s].layer_idx     = 0;
            sa[s].grid_size     = G;
            sa[s].chain_idx     = s;
            sa[s].write_tok_idx = s;
            sa[s].epoch_base    = s * OM_BARRIERS_PER_TOK;
            sa[s]._pad          = 0;
        }
        memset([c->buf_state contents], 0, sizeof(OlmoeBarrierStateC));

        double t0 = om_now_ms();
        id<MTLCommandBuffer> prev_cb = nil;
        double gpu_sum = 0.0;
        int32_t status = 4;
        for (uint32_t s = 0; s < N; s++) {
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            [enc setComputePipelineState:c->pso_pers];
            [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
            [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
            [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
            [enc setBuffer:c->buf_md offset:0 atIndex:3];
            [enc setBuffer:c->buf_step_args offset:(size_t)s * sizeof(OlmoeStepArgsC) atIndex:4];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_out_toks offset:0 atIndex:9];
            [enc setBuffer:c->buf_cos offset:0 atIndex:10];
            [enc setBuffer:c->buf_sin offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            if (prev_cb != nil) {
                [prev_cb waitUntilCompleted];
                int32_t stc = (int32_t)[prev_cb status];
                if (stc != 4) {
                    status = stc;
                    fprintf(stderr, "[olmoe_persistent_chain] cmd_status=%d err=%s\n",
                            stc, [[[prev_cb error] localizedDescription] UTF8String]);
                }
                gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
            }
            prev_cb = cb;
        }
        if (prev_cb != nil) {
            [prev_cb waitUntilCompleted];
            int32_t stc = (int32_t)[prev_cb status];
            if (stc != 4) status = stc;
            gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
        }
        double t1 = om_now_ms();

        out.wall_ms    = t1 - t0;
        out.gpu_ms     = gpu_sum;
        out.cmd_status = status;
        OlmoeBarrierStateC* st = (OlmoeBarrierStateC*)[c->buf_state contents];
        out.out_tok       = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out     = st->timed_out;
        if (out_toks && N > 0) {
            memcpy(out_toks, [c->buf_out_toks contents], (size_t)N * sizeof(uint32_t));
        }
    }
    return out;
}

OlmoeStepOut olmoe_m3_chain(
    OlmoeCtx* ctx,
    uint32_t tier,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
) {
    OlmoeStepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge OlmoeCtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        if (G > 512u) G = 512u;
        uint32_t N = (n_steps > 512u) ? 512u : n_steps;

        OlmoeModelDesc* md = (OlmoeModelDesc*)[c->buf_md contents];
        md->dump_logits = 0;
        md->grid_size   = G;

        OlmoeStepArgsC* sa = (OlmoeStepArgsC*)[c->buf_step_args contents];
        for (uint32_t s = 0; s < N; s++) {
            fill_step_args_18(sa + (size_t)s * 18, start_tok, start_pos + s, G, s, s);
        }
        memset([c->buf_state contents], 0, sizeof(OlmoeBarrierStateC));

        if (tier == 1 && c->has_metal4) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue> q4 = c->q4;
                uint64_t sa_gpu_base = [c->buf_step_args gpuAddress];
                dispatch_semaphore_t sems[2] = {
                    dispatch_semaphore_create(1),
                    dispatch_semaphore_create(1)
                };
                __block double gpu_sum = 0.0;
                __block int32_t status = 4;

                double t0 = om_now_ms();
                uint32_t done = 0;
                uint32_t cb_idx = 0;
                while (done < N) {
                    uint32_t k = (N - done > 2u) ? 2u : (N - done);
                    uint32_t slot = cb_idx & 1u;
                    dispatch_semaphore_wait(sems[slot], DISPATCH_TIME_FOREVER);

                    id<MTL4CommandAllocator> alloc4 = c->alloc4[slot];
                    id<MTL4CommandBuffer>    cmd4   = c->cmd4[slot];
                    id<MTL4ArgumentTable>    arg4   = c->arg4[slot];
                    [alloc4 reset];
                    [cmd4 beginCommandBufferWithAllocator:alloc4];
                    [cmd4 useResidencySet:c->res4];
                    id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];

                    [arg4 setAddress:[c->buf_W0 gpuAddress] atIndex:0];
                    [arg4 setAddress:[c->buf_W1 gpuAddress] atIndex:1];
                    [arg4 setAddress:[c->buf_W2 gpuAddress] atIndex:2];
                    [arg4 setAddress:[c->buf_md gpuAddress] atIndex:3];
                    [arg4 setAddress:[c->buf_scratch gpuAddress] atIndex:5];
                    [arg4 setAddress:[c->buf_kv_k gpuAddress] atIndex:6];
                    [arg4 setAddress:[c->buf_kv_v gpuAddress] atIndex:7];
                    [arg4 setAddress:[c->buf_state gpuAddress] atIndex:8];
                    [arg4 setAddress:[c->buf_out_toks gpuAddress] atIndex:9];
                    [arg4 setAddress:[c->buf_cos gpuAddress] atIndex:10];
                    [arg4 setAddress:[c->buf_sin gpuAddress] atIndex:11];

                    for (uint32_t j = 0; j < k; j++) {
                        encode_m4_single_token(c, enc, arg4, sa_gpu_base, (size_t)(done + j) * 18, G, (j == 0));
                    }
                    [enc endEncoding];
                    [cmd4 endCommandBuffer];

                    dispatch_semaphore_t sem_sig = sems[slot];
                    MTL4CommitOptions* copts = [MTL4CommitOptions new];
                    [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        if ([fb error] != nil) status = 5;
                        gpu_sum += ([fb GPUEndTime] - [fb GPUStartTime]) * 1000.0;
                        dispatch_semaphore_signal(sem_sig);
                    }];
                    id<MTL4CommandBuffer> arr[1] = { cmd4 };
                    if (cb_idx > 0 && c->ev4) {
                        [q4 waitForEvent:c->ev4 value:c->ev4_val];
                    }
                    [q4 commit:arr count:1 options:copts];
                    if (c->ev4) {
                        c->ev4_val += 1;
                        [q4 signalEvent:c->ev4 value:c->ev4_val];
                    }
                    done += k;
                    cb_idx += 1;
                }
                dispatch_semaphore_wait(sems[0], DISPATCH_TIME_FOREVER);
                dispatch_semaphore_wait(sems[1], DISPATCH_TIME_FOREVER);
                dispatch_semaphore_signal(sems[0]);
                dispatch_semaphore_signal(sems[1]);
                double t1 = om_now_ms();

                out.wall_ms    = t1 - t0;
                out.gpu_ms     = gpu_sum;
                out.cmd_status = status;
            }
#endif
        } else {
            double t0 = om_now_ms();
            id<MTLCommandBuffer> prev_cb = nil;
            double gpu_sum = 0.0;
            int32_t status = 4;
            for (uint32_t s = 0; s < N; s++) {
                id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
                [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
                [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
                [enc setBuffer:c->buf_md offset:0 atIndex:3];
                [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
                [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
                [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
                [enc setBuffer:c->buf_state offset:0 atIndex:8];
                [enc setBuffer:c->buf_out_toks offset:0 atIndex:9];
                [enc setBuffer:c->buf_cos offset:0 atIndex:10];
                [enc setBuffer:c->buf_sin offset:0 atIndex:11];

                encode_m3_single_token(c, enc, (size_t)s * 18, G, YES);
                [enc endEncoding];
                [cb commit];
                if (prev_cb != nil) {
                    [prev_cb waitUntilCompleted];
                    int32_t stc = (int32_t)[prev_cb status];
                    if (stc != 4) status = stc;
                    gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
                }
                prev_cb = cb;
            }
            if (prev_cb != nil) {
                [prev_cb waitUntilCompleted];
                int32_t stc = (int32_t)[prev_cb status];
                if (stc != 4) status = stc;
                gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
            }
            double t1 = om_now_ms();
            out.wall_ms    = t1 - t0;
            out.gpu_ms     = gpu_sum;
            out.cmd_status = status;
        }

        OlmoeBarrierStateC* st = (OlmoeBarrierStateC*)[c->buf_state contents];
        out.out_tok       = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out     = st->timed_out;
        if (out_toks && N > 0) {
            memcpy(out_toks, [c->buf_out_toks contents], (size_t)N * sizeof(uint32_t));
        }
    }
    return out;
}

static double om_time_stage(
    OlmoeCtxObj* c,
    id<MTLComputePipelineState> pso,
    uint32_t grid_x,
    uint32_t reps,
    uint32_t iters
) {
    for (uint32_t w = 0; w < 2; w++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
        [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
        [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
        [enc setBuffer:c->buf_md offset:0 atIndex:3];
        [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
        [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
        [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:c->buf_logits offset:0 atIndex:9];
        [enc setBuffer:c->buf_cos offset:0 atIndex:10];
        [enc setBuffer:c->buf_sin offset:0 atIndex:11];
        for (uint32_t r = 0; r < reps; r++) {
            uint32_t l = (reps == 1) ? 0 : (r % OM_LAYERS);
            [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(OlmoeStepArgsC) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    double sum = 0.0;
    for (uint32_t it = 0; it < iters; it++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
        [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
        [enc setBuffer:c->buf_W2 offset:0 atIndex:2];
        [enc setBuffer:c->buf_md offset:0 atIndex:3];
        [enc setBuffer:c->buf_scratch offset:0 atIndex:5];
        [enc setBuffer:c->buf_kv_k offset:0 atIndex:6];
        [enc setBuffer:c->buf_kv_v offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:c->buf_logits offset:0 atIndex:9];
        [enc setBuffer:c->buf_cos offset:0 atIndex:10];
        [enc setBuffer:c->buf_sin offset:0 atIndex:11];
        for (uint32_t r = 0; r < reps; r++) {
            uint32_t l = (reps == 1) ? 0 : (r % OM_LAYERS);
            [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(OlmoeStepArgsC) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        sum += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }
    return sum / (double)iters;
}

OlmoePhaseProfile olmoe_profile_step(
    OlmoeCtx* ctx,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size
) {
    OlmoePhaseProfile p;
    memset(&p, 0, sizeof(p));
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge OlmoeCtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        if (G > 512u) G = 512u;

        olmoe_step(ctx, 0, tok_id, pos, G, 0);

        const uint32_t iters = 5;
        p.embed_ms    = om_time_stage(c, c->pso_embed,  1,  1, iters);
        p.qkv_ms      = om_time_stage(c, c->pso_qkv,    G, 16, iters);
        p.qknorm_ms   = om_time_stage(c, c->pso_qkr,    2, 16, iters);
        p.attn_ms     = om_time_stage(c, c->pso_attn,  16, 16, iters);
        p.oproj_ms    = om_time_stage(c, c->pso_oproj,  G, 16, iters);
        p.router_ms   = om_time_stage(c, c->pso_router, 8, 16, iters) + om_time_stage(c, c->pso_topk, 1, 16, iters);
        p.moe_gu_ms   = om_time_stage(c, c->pso_mgu,    G, 16, iters);
        p.moe_down_ms = om_time_stage(c, c->pso_mdown,  G, 16, iters);
        p.lm_head_ms  = om_time_stage(c, c->pso_head,   G,  1, iters);
        p.total_ms    = p.embed_ms + p.qkv_ms + p.qknorm_ms + p.attn_ms +
                        p.oproj_ms + p.router_ms + p.moe_gu_ms + p.moe_down_ms + p.lm_head_ms;
    }
    return p;
}

void olmoe_copy_logits(OlmoeCtx* ctx, float* dst, uint32_t n) {
    @autoreleasepool {
        OlmoeCtxObj* c = (__bridge OlmoeCtxObj*)ctx;
        uint32_t count = (n > OM_VOCAB) ? OM_VOCAB : n;
        memcpy(dst, [c->buf_logits contents], (size_t)count * sizeof(float));
    }
}
