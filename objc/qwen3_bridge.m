#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import "qwen3_bridge.h"

static double qw_now_ms(void) {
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
} QwStepArgsC;

typedef struct {
    uint32_t bar_count;
    uint32_t timed_out;
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t pad[4];
} QwBarrierStateC;

typedef struct {
    uint64_t icb_id;
    uint64_t pso_embed_id;
    uint64_t pso_qkv_id;
    uint64_t pso_attn_id;
    uint64_t pso_oproj_id;
    uint64_t pso_mlp_gu_id;
    uint64_t pso_mlp_down_id;
    uint64_t pso_lm_head_id;
    uint64_t pso_argmax_id;
    uint64_t w_addr;
    uint64_t md_addr;
    uint64_t step_args_addr;
    uint64_t cos_addr;
    uint64_t sin_addr;
    uint64_t kv_k_addr;
    uint64_t kv_v_addr;
    uint64_t sc_addr;
    uint64_t st_addr;
    uint64_t logits_addr;
    uint32_t grid_size;
    uint32_t _pad;
} QwIcbArgsC;

@interface Qwen3CtxObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> q3;
    id<MTLLibrary> lib;

    id<MTLComputePipelineState> pso_pers;
    id<MTLComputePipelineState> pso_pers_multi;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_qkv;
    id<MTLComputePipelineState> pso_attn;
    id<MTLComputePipelineState> pso_oproj;
    id<MTLComputePipelineState> pso_mlp_gu;
    id<MTLComputePipelineState> pso_mlp_down;
    id<MTLComputePipelineState> pso_lm_head;
    id<MTLComputePipelineState> pso_argmax;
    id<MTLComputePipelineState> pso_encode_icb;

    // Buffers
    id<MTLBuffer> buf_W;          // Zero-copy mmap bytesNoCopy!
    id<MTLBuffer> buf_md;         // Qwen3ModelDesc
    id<MTLBuffer> buf_step_args;  // [28] QwStepArgsC
    id<MTLBuffer> buf_cos;        // [max_ctx * 64] float
    id<MTLBuffer> buf_sin;        // [max_ctx * 64] float
    id<MTLBuffer> buf_kv_k;       // [28 * 8 * max_ctx * 128] ushort
    id<MTLBuffer> buf_kv_v;       // [28 * 8 * max_ctx * 128] ushort
    id<MTLBuffer> buf_scratch;    // Scratch struct (~64 KB)
    id<MTLBuffer> buf_state;      // QwBarrierStateC
    id<MTLBuffer> buf_logits;     // [151936] float
    id<MTLBuffer> buf_out_toks;   // [2048] uint32_t
    id<MTLBuffer> buf_icb_args;   // QwIcbArgsC

    id<MTLIndirectCommandBuffer> icb_static;
    id<MTLIndirectCommandBuffer> icb_dynamic;
    uint32_t static_icb_grid;

    uint32_t max_ctx;
    uint32_t certified_gmax;
    uint32_t default_grid;

    // Metal 4 objects
    int has_metal4;
    id  q4;
    id  alloc4;
    id  cmd4;
    id  arg4;
    id  res4;
}
@end

@implementation Qwen3CtxObj
@end

static id<MTLComputePipelineState> qw_make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, BOOL support_icb
) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "qwen3_bridge: missing function %s\n", [name UTF8String]);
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
        fprintf(stderr, "qwen3_bridge: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static uint32_t certify_pso_gmax(Qwen3CtxObj* c, id<MTLComputePipelineState> pso, BOOL is_multi) {
    // Run 1 dummy token at pos=0 with bounded max_spin=400_000 in binary search [16..240]
    Qwen3ModelDesc* md = (Qwen3ModelDesc*)[c->buf_md contents];
    uint32_t saved_spin = md->max_spin;
    uint32_t saved_dump = md->dump_logits;
    md->max_spin = 400000;
    md->dump_logits = 0;

    uint32_t lo = 16, hi = 240, best = 16;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) / 2;
        memset([c->buf_state contents], 0, sizeof(QwBarrierStateC));
        QwStepArgsC* sa = (QwStepArgsC*)[c->buf_step_args contents];
        sa[0].tok_id = 1; sa[0].pos = 0; sa[0].layer_idx = 0; sa[0].grid_size = mid; sa[0].chain_idx = 0; sa[0].write_tok_idx = 0xFFFFFFFFu;

        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_W offset:0 atIndex:0];
        [enc setBuffer:c->buf_md offset:0 atIndex:1];
        [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
        [enc setBuffer:c->buf_cos offset:0 atIndex:3];
        [enc setBuffer:c->buf_sin offset:0 atIndex:4];
        [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
        [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
        [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:(is_multi ? c->buf_out_toks : c->buf_logits) offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        QwBarrierStateC* st = (QwBarrierStateC*)[c->buf_state contents];
        if ([cb status] == MTLCommandBufferStatusCompleted && st->timed_out == 0) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    md->max_spin = saved_spin;
    md->dump_logits = saved_dump;
    return best;
}

// Per-PSO startup co-residency certifier on k_qwen3_persistent (also logs k_qwen3_persistent_multi for paper!)
static uint32_t certify_qwen_persistent_gmax(Qwen3CtxObj* c) {
    uint32_t g1 = certify_pso_gmax(c, c->pso_pers, NO);
    uint32_t g2 = certify_pso_gmax(c, c->pso_pers_multi, YES);
    fprintf(stderr, "[cert] k_qwen3_persistent: maxTG=%lu tgMem=%lu G_max=%u | k_qwen3_persistent_multi: maxTG=%lu tgMem=%lu G_max=%u\n",
            (unsigned long)[c->pso_pers maxTotalThreadsPerThreadgroup],
            (unsigned long)[c->pso_pers staticThreadgroupMemoryLength], g1,
            (unsigned long)[c->pso_pers_multi maxTotalThreadsPerThreadgroup],
            (unsigned long)[c->pso_pers_multi staticThreadgroupMemoryLength], g2);
    return g1; // T3 and T3-Chain BOTH use k_qwen3_persistent (higher occupancy + preemption-safe!)
}

Qwen3Ctx* qwen3_init(
    const char* shader_src,
    void* mmap_ptr,
    size_t mmap_len,
    const Qwen3ModelDesc* desc,
    uint32_t max_ctx,
    Qwen3Info* out_info
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "qwen3_bridge: no Metal GPU device\n");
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
            fprintf(stderr, "qwen3_bridge: shader compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        Qwen3CtxObj* c = [Qwen3CtxObj new];
        c->dev = dev;
        c->q3  = [dev newCommandQueue];
        c->lib = lib;
        c->max_ctx = max_ctx;

        c->pso_pers       = qw_make_pso(dev, lib, @"k_qwen3_persistent", NO);
        c->pso_pers_multi = qw_make_pso(dev, lib, @"k_qwen3_persistent_multi", NO);
        c->pso_embed      = qw_make_pso(dev, lib, @"k_qwen3_embed", YES);
        c->pso_qkv        = qw_make_pso(dev, lib, @"k_qwen3_qkv", YES);
        c->pso_attn       = qw_make_pso(dev, lib, @"k_qwen3_attn", YES);
        c->pso_oproj      = qw_make_pso(dev, lib, @"k_qwen3_oproj", YES);
        c->pso_mlp_gu     = qw_make_pso(dev, lib, @"k_qwen3_mlp_gu", YES);
        c->pso_mlp_down   = qw_make_pso(dev, lib, @"k_qwen3_mlp_down", YES);
        c->pso_lm_head    = qw_make_pso(dev, lib, @"k_qwen3_lm_head", YES);
        c->pso_argmax     = qw_make_pso(dev, lib, @"k_qwen3_argmax", YES);
        c->pso_encode_icb = qw_make_pso(dev, lib, @"k_qwen3_encode_icb", NO);

        if (!c->pso_pers || !c->pso_pers_multi || !c->pso_embed || !c->pso_qkv || !c->pso_attn ||
            !c->pso_oproj || !c->pso_mlp_gu || !c->pso_mlp_down ||
            !c->pso_lm_head || !c->pso_argmax || !c->pso_encode_icb) {
            return NULL;
        }

        // TRUE ZERO-COPY unified memory buffer backed directly by POSIX mmap!
        c->buf_W = [dev newBufferWithBytesNoCopy:mmap_ptr
                                          length:mmap_len
                                         options:MTLResourceStorageModeShared
                                     deallocator:nil];
        if (!c->buf_W) {
            fprintf(stderr, "qwen3_bridge: newBufferWithBytesNoCopy failed (len=%zu)\n", mmap_len);
            return NULL;
        }

        c->buf_md = [dev newBufferWithBytes:desc length:sizeof(Qwen3ModelDesc) options:MTLResourceStorageModeShared];
        c->buf_step_args = [dev newBufferWithLength:512 * sizeof(QwStepArgsC) options:MTLResourceStorageModeShared];

        // Precompute exact FP32 RoPE cos/sin table (theta = 1,000,000.0, DH = 128 -> 64 freqs)
        size_t rope_bytes = (size_t)max_ctx * 64 * sizeof(float);
        c->buf_cos = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        c->buf_sin = [dev newBufferWithLength:rope_bytes options:MTLResourceStorageModeShared];
        float* cp = (float*)[c->buf_cos contents];
        float* sp = (float*)[c->buf_sin contents];
        double inv_freq[64];
        for (int i = 0; i < 64; i++) {
            inv_freq[i] = 1.0 / pow(1000000.0, (double)(2 * i) / 128.0);
        }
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
        c->buf_state   = [dev newBufferWithLength:sizeof(QwBarrierStateC) options:MTLResourceStorageModeShared];
        c->buf_logits  = [dev newBufferWithLength:151936 * sizeof(float) options:MTLResourceStorageModeShared];
        c->buf_out_toks = [dev newBufferWithLength:2048 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        c->buf_icb_args = [dev newBufferWithLength:sizeof(QwIcbArgsC) options:MTLResourceStorageModeShared];

        MTLIndirectCommandBufferDescriptor* idesc = [MTLIndirectCommandBufferDescriptor new];
        idesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        idesc.inheritPipelineState = NO;
        idesc.inheritBuffers = NO;
        idesc.maxKernelBufferBindCount = 10;
        c->icb_static  = [dev newIndirectCommandBufferWithDescriptor:idesc maxCommandCount:144 options:MTLResourceStorageModeShared];
        c->icb_dynamic = [dev newIndirectCommandBufferWithDescriptor:idesc maxCommandCount:144 options:MTLResourceStorageModeShared];
        c->static_icb_grid = 0;

        // Metal 4 setup
        c->has_metal4 = 0;
        if (@available(macOS 26.0, *)) {
            id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
            id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
            id<MTL4CommandBuffer> cmd4 = [dev newCommandBuffer];
            MTL4ArgumentTableDescriptor* ad = [MTL4ArgumentTableDescriptor new];
            ad.maxBufferBindCount = 12;
            ad.initializeBindings = YES;
            id<MTL4ArgumentTable> arg4 = [dev newArgumentTableWithDescriptor:ad error:&err];
            MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
            rdesc.initialCapacity = 32;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
            if (q4 && alloc4 && cmd4 && arg4 && rset) {
                id<MTLAllocation> allocs[13] = {
                    c->buf_W, c->buf_md, c->buf_step_args, c->buf_cos, c->buf_sin,
                    c->buf_kv_k, c->buf_kv_v, c->buf_scratch, c->buf_state, c->buf_logits,
                    c->buf_icb_args, c->icb_static, c->icb_dynamic
                };
                [rset addAllocations:allocs count:13];
                [rset commit];
                [rset requestResidency];
                [q4 addResidencySet:rset];
                c->has_metal4 = 1;
                c->q4 = q4;
                c->alloc4 = alloc4;
                c->cmd4 = cmd4;
                c->arg4 = arg4;
                c->res4 = rset;
            }
        }

        // Certify exact live G_max of k_qwen3_persistent; apply 15% WindowServer headroom (<= 85% of G_max)
        c->certified_gmax = certify_qwen_persistent_gmax(c);
        uint32_t safe_max = (c->certified_gmax * 85u) / 100u;
        if (safe_max >= 128u) {
            c->default_grid = 128u;
        } else {
            c->default_grid = safe_max;
        }
        if (c->default_grid < 16) c->default_grid = c->certified_gmax;

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            strncpy(out_info->device_name, [[dev name] UTF8String], sizeof(out_info->device_name) - 1);
            out_info->has_metal4         = (uint32_t)c->has_metal4;
            out_info->pers_max_tg        = (uint32_t)[c->pso_pers maxTotalThreadsPerThreadgroup];
            out_info->pers_static_tg_mem = (uint32_t)[c->pso_pers staticThreadgroupMemoryLength];
            out_info->certified_gmax     = c->certified_gmax;
            out_info->default_grid       = c->default_grid;
        }
        return (Qwen3Ctx*)CFBridgingRetain(c);
    }
}

void qwen3_destroy(Qwen3Ctx* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        Qwen3CtxObj* c = (__bridge_transfer Qwen3CtxObj*)ctx;
        (void)c;
    }
}

static void build_static_icb(Qwen3CtxObj* c, uint32_t G) {
    [c->icb_static resetWithRange:NSMakeRange(0, 144)];
    uint32_t idx = 0;
    // 0: embed
    {
        id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
        [cmd setComputePipelineState:c->pso_embed];
        [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
        [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
        [cmd setKernelBuffer:c->buf_step_args offset:0 atIndex:2];
        [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    for (uint32_t l = 0; l < 28; l++) {
        size_t sa_off = (size_t)l * sizeof(QwStepArgsC);
        // qkv
        {
            id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
            [cmd setBarrier];
            [cmd setComputePipelineState:c->pso_qkv];
            [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
            [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
            [cmd setKernelBuffer:c->buf_step_args offset:sa_off atIndex:2];
            [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // attn
        {
            id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
            [cmd setBarrier];
            [cmd setComputePipelineState:c->pso_attn];
            [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
            [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
            [cmd setKernelBuffer:c->buf_step_args offset:sa_off atIndex:2];
            [cmd setKernelBuffer:c->buf_cos offset:0 atIndex:3];
            [cmd setKernelBuffer:c->buf_sin offset:0 atIndex:4];
            [cmd setKernelBuffer:c->buf_kv_k offset:0 atIndex:5];
            [cmd setKernelBuffer:c->buf_kv_v offset:0 atIndex:6];
            [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // oproj
        {
            id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
            [cmd setBarrier];
            [cmd setComputePipelineState:c->pso_oproj];
            [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
            [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
            [cmd setKernelBuffer:c->buf_step_args offset:sa_off atIndex:2];
            [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // mlp_gu
        {
            id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
            [cmd setBarrier];
            [cmd setComputePipelineState:c->pso_mlp_gu];
            [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
            [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
            [cmd setKernelBuffer:c->buf_step_args offset:sa_off atIndex:2];
            [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // mlp_down
        {
            id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
            [cmd setBarrier];
            [cmd setComputePipelineState:c->pso_mlp_down];
            [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
            [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
            [cmd setKernelBuffer:c->buf_step_args offset:sa_off atIndex:2];
            [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    // 141: lm_head
    {
        id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
        [cmd setBarrier];
        [cmd setComputePipelineState:c->pso_lm_head];
        [cmd setKernelBuffer:c->buf_W offset:0 atIndex:0];
        [cmd setKernelBuffer:c->buf_md offset:0 atIndex:1];
        [cmd setKernelBuffer:c->buf_step_args offset:0 atIndex:2];
        [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
        [cmd setKernelBuffer:c->buf_logits offset:0 atIndex:9];
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 142: argmax
    {
        id<MTLIndirectComputeCommand> cmd = [c->icb_static indirectComputeCommandAtIndex:idx++];
        [cmd setBarrier];
        [cmd setComputePipelineState:c->pso_argmax];
        [cmd setKernelBuffer:c->buf_step_args offset:0 atIndex:2];
        [cmd setKernelBuffer:c->buf_scratch offset:0 atIndex:7];
        [cmd setKernelBuffer:c->buf_state offset:0 atIndex:8];
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    c->static_icb_grid = G;
}

Qwen3StepOut qwen3_step(
    Qwen3Ctx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t dump_logits
) {
    Qwen3StepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        Qwen3CtxObj* c = (__bridge Qwen3CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        Qwen3ModelDesc* md = (Qwen3ModelDesc*)[c->buf_md contents];
        md->dump_logits = dump_logits;
        md->grid_size = G;

        QwStepArgsC* sa = (QwStepArgsC*)[c->buf_step_args contents];
        for (uint32_t l = 0; l < 28; l++) {
            sa[l].tok_id = tok_id;
            sa[l].pos = pos;
            sa[l].layer_idx = l;
            sa[l].grid_size = G;
            sa[l].chain_idx = 0;
            sa[l].write_tok_idx = 0xFFFFFFFFu;
        }
        memset([c->buf_state contents], 0, sizeof(QwBarrierStateC));

        if (tier == 0) {
            // Tier 1a: Metal 3 Single-Encoder + memoryBarrier (143 dispatches)
            double t0 = qw_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_md offset:0 atIndex:1];
            [enc setBuffer:c->buf_cos offset:0 atIndex:3];
            [enc setBuffer:c->buf_sin offset:0 atIndex:4];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_logits offset:0 atIndex:9];

            [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
            [enc setComputePipelineState:c->pso_embed];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (uint32_t l = 0; l < 28; l++) {
                [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(QwStepArgsC) atIndex:2];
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
            [enc setComputePipelineState:c->pso_lm_head];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_argmax];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            double t1 = qw_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 1) {
            // Tier 1b: Metal 4 Unified MTL4ComputeCommandEncoder + barrierAfterEncoderStages!
            if (!c->has_metal4) { out.cmd_status = -99; return out; }
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue>     q4     = c->q4;
                id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer>    cmd4   = c->cmd4;
                id<MTL4ArgumentTable>    arg4   = c->arg4;
                [alloc4 reset];
                double t0 = qw_now_ms();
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
                [arg4 setAddress:[c->buf_logits gpuAddress] atIndex:9];

                [enc setArgumentTable:arg4];
                [enc setComputePipelineState:c->pso_embed];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                for (uint32_t l = 0; l < 28; l++) {
                    [arg4 setAddress:(sa_base + (uint64_t)l * sizeof(QwStepArgsC)) atIndex:2];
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
                [enc setComputePipelineState:c->pso_lm_head];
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
                double t1 = qw_now_ms();
                out.wall_ms = t1 - t0;
                out.gpu_ms = gpu_dur;
                out.cmd_status = stc;
            }
        } else if (tier == 2) {
            // Tier 2a: Pre-encoded Static ICB (1 single executeCommandsInBuffer!)
            if (c->static_icb_grid != G) build_static_icb(c, G);
            double t0 = qw_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:c->buf_W usage:MTLResourceUsageRead];
            [enc useResource:c->buf_md usage:MTLResourceUsageRead];
            [enc useResource:c->buf_step_args usage:MTLResourceUsageRead];
            [enc useResource:c->buf_cos usage:MTLResourceUsageRead];
            [enc useResource:c->buf_sin usage:MTLResourceUsageRead];
            [enc useResource:c->buf_kv_k usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_kv_v usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_scratch usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_state usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_logits usage:MTLResourceUsageWrite];
            [enc executeCommandsInBuffer:c->icb_static withRange:NSMakeRange(0, 143)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = qw_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 3) {
            // Tier 2b: Dynamic GPU-Driven ICB Work-Graph!
            QwIcbArgsC* ia = (QwIcbArgsC*)[c->buf_icb_args contents];
            ia->icb_id          = [c->icb_dynamic gpuResourceID]._impl;
            ia->pso_embed_id    = [c->pso_embed gpuResourceID]._impl;
            ia->pso_qkv_id      = [c->pso_qkv gpuResourceID]._impl;
            ia->pso_attn_id     = [c->pso_attn gpuResourceID]._impl;
            ia->pso_oproj_id    = [c->pso_oproj gpuResourceID]._impl;
            ia->pso_mlp_gu_id   = [c->pso_mlp_gu gpuResourceID]._impl;
            ia->pso_mlp_down_id = [c->pso_mlp_down gpuResourceID]._impl;
            ia->pso_lm_head_id  = [c->pso_lm_head gpuResourceID]._impl;
            ia->pso_argmax_id   = [c->pso_argmax gpuResourceID]._impl;
            ia->w_addr          = [c->buf_W gpuAddress];
            ia->md_addr         = [c->buf_md gpuAddress];
            ia->step_args_addr  = [c->buf_step_args gpuAddress];
            ia->cos_addr        = [c->buf_cos gpuAddress];
            ia->sin_addr        = [c->buf_sin gpuAddress];
            ia->kv_k_addr       = [c->buf_kv_k gpuAddress];
            ia->kv_v_addr       = [c->buf_kv_v gpuAddress];
            ia->sc_addr         = [c->buf_scratch gpuAddress];
            ia->st_addr         = [c->buf_state gpuAddress];
            ia->logits_addr     = [c->buf_logits gpuAddress];
            ia->grid_size       = G;
            ia->_pad            = 0;

            double t0 = qw_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc useResource:c->icb_dynamic usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_W usage:MTLResourceUsageRead];
            [enc useResource:c->buf_md usage:MTLResourceUsageRead];
            [enc useResource:c->buf_step_args usage:MTLResourceUsageRead];
            [enc useResource:c->buf_cos usage:MTLResourceUsageRead];
            [enc useResource:c->buf_sin usage:MTLResourceUsageRead];
            [enc useResource:c->buf_kv_k usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_kv_v usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_scratch usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_state usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:c->buf_logits usage:MTLResourceUsageWrite];

            [enc setComputePipelineState:c->pso_encode_icb];
            [enc setBuffer:c->buf_icb_args offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(143, 1, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc executeCommandsInBuffer:c->icb_dynamic withRange:NSMakeRange(0, 143)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = qw_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 4) {
            // Tier 3: Occupancy-Certified Single-Launch Persistent Megakernel!
            double t0 = qw_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:c->pso_pers];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_md offset:0 atIndex:1];
            [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
            [enc setBuffer:c->buf_cos offset:0 atIndex:3];
            [enc setBuffer:c->buf_sin offset:0 atIndex:4];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_logits offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = qw_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        }

        QwBarrierStateC* st = (QwBarrierStateC*)[c->buf_state contents];
        out.out_tok       = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out     = st->timed_out;
    }
    return out;
}

Qwen3StepOut qwen3_persistent_chain(
    Qwen3Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
) {
    Qwen3StepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        Qwen3CtxObj* c = (__bridge Qwen3CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        uint32_t N = (n_steps > 512) ? 512 : n_steps;
        Qwen3ModelDesc* md = (Qwen3ModelDesc*)[c->buf_md contents];
        md->dump_logits = 0;
        md->grid_size = G;

        QwStepArgsC* sa = (QwStepArgsC*)[c->buf_step_args contents];
        for (uint32_t s = 0; s < N; s++) {
            sa[s].tok_id = start_tok;
            sa[s].pos = start_pos + s;
            sa[s].layer_idx = 0;
            sa[s].grid_size = G;
            sa[s].chain_idx = s;
            sa[s].write_tok_idx = s;
        }
        memset([c->buf_state contents], 0, sizeof(QwBarrierStateC));

        // VSync-bounded double-buffered 2-token CBs (~7.5 ms/CB < 8.33 ms 120 Hz VSync!):
        // 0 GPU bubbles between CBs AND 0 IOGPU interactivity watchdog faults!
        double t0 = qw_now_ms();
        uint32_t done = 0;
        id<MTLCommandBuffer> prev_cb = nil;
        double gpu_sum = 0.0;
        int32_t status = 4;
        while (done < N) {
            uint32_t k = (N - done > 2u) ? 2u : (N - done);
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            [enc setComputePipelineState:c->pso_pers];
            [enc setBuffer:c->buf_W offset:0 atIndex:0];
            [enc setBuffer:c->buf_md offset:0 atIndex:1];
            [enc setBuffer:c->buf_cos offset:0 atIndex:3];
            [enc setBuffer:c->buf_sin offset:0 atIndex:4];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
            [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
            [enc setBuffer:c->buf_state offset:0 atIndex:8];
            [enc setBuffer:c->buf_out_toks offset:0 atIndex:9];
            for (uint32_t j = 0; j < k; j++) {
                uint32_t s = done + j;
                [enc setBuffer:c->buf_step_args offset:(size_t)s * sizeof(QwStepArgsC) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (j + 1 < k) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            [enc endEncoding];
            [cb commit];
            if (prev_cb != nil) {
                [prev_cb waitUntilCompleted];
                int32_t stc = (int32_t)[prev_cb status];
                if (stc != 4) {
                    status = stc;
                    fprintf(stderr, "[qwen3_persistent_chain] cmd_status=%d err=%s\n",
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
                fprintf(stderr, "[qwen3_persistent_chain] cmd_status=%d err=%s\n",
                        stc, [[[prev_cb error] localizedDescription] UTF8String]);
            }
            gpu_sum += ([prev_cb GPUEndTime] - [prev_cb GPUStartTime]) * 1000.0;
        }
        double t1 = qw_now_ms();

        out.wall_ms = t1 - t0;
        out.gpu_ms = gpu_sum;
        out.cmd_status = status;
        QwBarrierStateC* st = (QwBarrierStateC*)[c->buf_state contents];
        out.out_tok = st->out_tok;
        out.out_max_logit = st->out_max_logit;
        out.timed_out = st->timed_out;
        if (out_toks && N > 0) {
            memcpy(out_toks, [c->buf_out_toks contents], (size_t)N * sizeof(uint32_t));
        }
    }
    return out;
}

static double time_single_stage(
    Qwen3CtxObj* c,
    id<MTLComputePipelineState> pso,
    uint32_t grid_x,
    uint32_t reps_per_cb,
    uint32_t iters,
    BOOL bind_attn
) {
    // Warmup
    for (uint32_t w = 0; w < 2; w++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_W offset:0 atIndex:0];
        [enc setBuffer:c->buf_md offset:0 atIndex:1];
        [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
        if (bind_attn) {
            [enc setBuffer:c->buf_cos offset:0 atIndex:3];
            [enc setBuffer:c->buf_sin offset:0 atIndex:4];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
        }
        [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:c->buf_logits offset:0 atIndex:9];
        for (uint32_t r = 0; r < reps_per_cb; r++) {
            uint32_t l = r % 28u;
            [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(QwStepArgsC) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps_per_cb) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    double sum_ms = 0.0;
    for (uint32_t it = 0; it < iters; it++) {
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:c->buf_W offset:0 atIndex:0];
        [enc setBuffer:c->buf_md offset:0 atIndex:1];
        [enc setBuffer:c->buf_step_args offset:0 atIndex:2];
        if (bind_attn) {
            [enc setBuffer:c->buf_cos offset:0 atIndex:3];
            [enc setBuffer:c->buf_sin offset:0 atIndex:4];
            [enc setBuffer:c->buf_kv_k offset:0 atIndex:5];
            [enc setBuffer:c->buf_kv_v offset:0 atIndex:6];
        }
        [enc setBuffer:c->buf_scratch offset:0 atIndex:7];
        [enc setBuffer:c->buf_state offset:0 atIndex:8];
        [enc setBuffer:c->buf_logits offset:0 atIndex:9];
        for (uint32_t r = 0; r < reps_per_cb; r++) {
            uint32_t l = r % 28u;
            [enc setBuffer:c->buf_step_args offset:(size_t)l * sizeof(QwStepArgsC) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (r + 1 < reps_per_cb) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        sum_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }
    return sum_ms / (double)iters;
}

void qwen3_profile_phases(
    Qwen3Ctx* ctx,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t iters,
    Qwen3PhaseProfile* out_prof
) {
    @autoreleasepool {
        Qwen3CtxObj* c = (__bridge Qwen3CtxObj*)ctx;
        uint32_t G = (grid_size == 0) ? c->default_grid : grid_size;
        Qwen3ModelDesc* md = (Qwen3ModelDesc*)[c->buf_md contents];
        md->dump_logits = 0;
        md->grid_size = G;
        QwStepArgsC* sa = (QwStepArgsC*)[c->buf_step_args contents];
        for (uint32_t l = 0; l < 28; l++) {
            sa[l].tok_id = 4710;
            sa[l].pos = pos;
            sa[l].layer_idx = l;
            sa[l].grid_size = G;
        }
        // Time 28 layers for layer phases (so weights stream cold from DRAM!), 1 rep for head/embed/argmax
        out_prof->embed_ms    = time_single_stage(c, c->pso_embed, 1, 1, iters, NO);
        out_prof->qkv_ms      = time_single_stage(c, c->pso_qkv, G, 28, iters, NO);
        out_prof->attn_ms     = time_single_stage(c, c->pso_attn, 16, 28, iters, YES);
        out_prof->oproj_ms    = time_single_stage(c, c->pso_oproj, G, 28, iters, NO);
        out_prof->mlp_gu_ms   = time_single_stage(c, c->pso_mlp_gu, G, 28, iters, NO);
        out_prof->mlp_down_ms = time_single_stage(c, c->pso_mlp_down, G, 28, iters, NO);
        out_prof->lm_head_ms  = time_single_stage(c, c->pso_lm_head, G, 1, iters, NO);
        out_prof->argmax_ms   = time_single_stage(c, c->pso_argmax, 1, 1, iters, NO);
    }
}

void qwen3_copy_logits(Qwen3Ctx* ctx, float* dst, uint32_t n) {
    @autoreleasepool {
        Qwen3CtxObj* c = (__bridge Qwen3CtxObj*)ctx;
        uint32_t count = n > 151936 ? 151936 : n;
        memcpy(dst, [c->buf_logits contents], (size_t)count * sizeof(float));
    }
}
