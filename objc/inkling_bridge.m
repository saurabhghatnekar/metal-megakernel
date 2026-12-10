#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#import <math.h>
#import <stdio.h>
#import <string.h>
#import "inkling_bridge.h"

static double ink_now_ms(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer / (double)tb.denom) * 1e-6;
}

typedef struct {
    uint32_t bar_count;
    uint32_t timed_out;
    int32_t  out_greedy[8];
    int32_t  out_sample[8];
    uint32_t surv_count;
    uint32_t _pad[3];
} InkBarrierStateC;

typedef struct {
    uint64_t icb_id;
    uint64_t pso_w13_id;
    uint64_t pso_q4a_id;
    uint64_t pso_w2_id;
    uint64_t w0_addr;
    uint64_t w1_addr;
    uint64_t md_addr;
    uint64_t sa_addr;
    uint64_t f32_addr;
    uint64_t sc_addr;
    uint32_t max_grid;
    uint32_t cmd_base;
} InkMoeIcbArgsC;

typedef struct {
    int32_t exp;
    int32_t ncols;
    int32_t col_idx[8];
} InkExpertTaskC;

typedef struct {
    uint16_t ring_k[48 * 32 * 1024];
    uint16_t ring_v[48 * 32 * 1024];
    uint16_t ring_a[48 * 32 * 2304];
    uint16_t ring_m[48 * 32 * 2304];

    float    stack[6 * 8 * 2304];
    float    prelude_dest[8 * 2304];
    float    prelude_dest_u[8 * 2304];
    float    mix_fp32[3 * 8 * 2304];
    float    ctl_dest_u[3 * 8 * 2304];
    float    msg_fp32[12 * 4 * 8 * 2304];
    float    h_msg_fp32[12 * 4 * 8 * 64];
    float    ctl_h[3 * 8 * 64];
    float    ctl_x[3 * 8 * 2304];

    float    x_in[3 * 8 * 2304];
    float    proj[8 * 8672];
    float    q_clip[8 * 24 * 128];
    float    rel_bias[8 * 24 * 1024];
    float    att_y[8 * 3072];
    float    attn_out[8 * 2304];

    float    rlog[8 * 128];
    int32_t  route_ids[8 * 8];
    float    route_gamma[8 * 8];
    InkExpertTaskC tasks[64];
    int32_t  ntasks;
    int32_t  _pad_t[3];
    float    xq[8 * 2304];
    uint16_t xq_h[8 * 2304];
    float    gu_a[8 * 8 * 1152];
    float    aq[8 * 8 * 1152];
    uint16_t aq_h[8 * 8 * 1152];
    float    down[8 * 8 * 2304];
    float    moe_comb[8 * 2304];

    uint16_t aux_taps[4 * 8 * 2304];

    float    head_part_g[8 * 512];
    int32_t  head_part_gi[8 * 512];
    float    head_part_s[8 * 512];
    int32_t  head_part_si[8 * 512];
    float    head_x_norm[8];
    int32_t  head_c0_g[8];
    int32_t  head_c0_s[8];
    float    head_thr_g[8];
    float    head_thr_s[8];
    uint32_t head_ncand;
    uint32_t _pad_h[3];
    int32_t  head_cand[16384];
} InkScratchC;

_Static_assert((offsetof(InkScratchC, aux_taps) % 16) == 0, "aux_taps must be 16-byte aligned");

typedef struct {
    int32_t  n_a;
    int32_t  has_b;
    int32_t  n_b;
    int32_t  tok_a[7];
    float    prob_a[7];
    int32_t  tok_a_alt[7];
    float    prob_a_alt[7];
    int32_t  tok_b[5];
    float    prob_b[5];
} InkDraftOutDevC;

typedef struct {
    uint16_t dctx[INK_MAX_T * 4u * INK_D];
    uint16_t frnn[INK_D];
    uint16_t dkv[INK_MAX_T * 6144u];
    float    resid[INK_DS_DB * INK_D];
    uint16_t h[INK_DS_DB * INK_D];
    uint16_t qkvo[INK_DS_DB * (INK_DS_DQ + 2u * INK_DS_DKV)];
    uint16_t qd[INK_DS_DB * INK_H * INK_DH];
    uint16_t att[INK_DS_DB * INK_DS_DQ];
    uint16_t hp[INK_DS_DB * INK_D];
    uint16_t act[INK_DS_DB * INK_DS_DI];
    uint16_t cin[(INK_DS_DB - 1u) * 2u * INK_D];
    float    C[(INK_DS_DB - 1u) * 768u];
    uint16_t base[(INK_DS_DB - 1u) * INK_V0];

    float    mk_state[2u * INK_DS_MR];
    float    mk_sw[2u * 768u];
    uint16_t mk_lat[2u * INK_DS_MR];
    int32_t  mk_prev[2];
    int32_t  mk_stop;
    int32_t  _pad_mk;

    float    part_v1[2u * 512u];
    int32_t  part_i1[2u * 512u];
    float    part_v2[2u * 512u];
    int32_t  part_i2[2u * 512u];
    float    part_sum[2u * 512u];

    InkDraftOutDevC out;

    uint32_t bar_count;
    uint32_t timed_out;
    uint32_t _pad_bar[2];
} InkDraftScratchC;

@interface InkCtxObj : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLCommandQueue> q3;
    id<MTLLibrary> lib;

    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_msgz;
    id<MTLComputePipelineState> pso_tap;
    id<MTLComputePipelineState> pso_blend_s1_t1;
    id<MTLComputePipelineState> pso_blend_s1_tb8;
    id<MTLComputePipelineState> pso_blend_gemv_t1;
    id<MTLComputePipelineState> pso_blend_gemv_tb8;
    id<MTLComputePipelineState> pso_blend_norm;
    id<MTLComputePipelineState> pso_qkvr_t1;
    id<MTLComputePipelineState> pso_qkvr_tb8;
    id<MTLComputePipelineState> pso_attn_prep_t1;
    id<MTLComputePipelineState> pso_attn_prep_tb8;
    id<MTLComputePipelineState> pso_attn_core;
    id<MTLComputePipelineState> pso_oproj_t1;
    id<MTLComputePipelineState> pso_oproj_tb8;
    id<MTLComputePipelineState> pso_mlp_res;
    id<MTLComputePipelineState> pso_router;
    id<MTLComputePipelineState> pso_route_topk;
    id<MTLComputePipelineState> pso_moe_w13_t1;
    id<MTLComputePipelineState> pso_moe_w13_tb8;
    id<MTLComputePipelineState> pso_moe_q4a;
    id<MTLComputePipelineState> pso_moe_w2_t1;
    id<MTLComputePipelineState> pso_moe_w2_tb8;
    id<MTLComputePipelineState> pso_post_comb;
    id<MTLComputePipelineState> pso_post_stack_t1;
    id<MTLComputePipelineState> pso_post_stack_tb8;
    id<MTLComputePipelineState> pso_encode_icb;
    id<MTLComputePipelineState> pso_body_pers_t1;
    id<MTLComputePipelineState> pso_body_pers_tb8;
    id<MTLComputePipelineState> pso_head_bf16;
    id<MTLComputePipelineState> pso_head_s1_prep;
    id<MTLComputePipelineState> pso_head_s1_scan_t1;
    id<MTLComputePipelineState> pso_head_s1_scan_tb8;
    id<MTLComputePipelineState> pso_head_s2a;
    id<MTLComputePipelineState> pso_head_s2b;
    id<MTLComputePipelineState> pso_head_argmax;
    id<MTLComputePipelineState> pso_compact_tree;

    id<MTLBuffer> buf_W0;
    id<MTLBuffer> buf_W1;
    id<MTLBuffer> buf_md;
    id<MTLBuffer> buf_sa;
    id<MTLBuffer> buf_f32;
    id<MTLBuffer> buf_kv_loc_k;
    id<MTLBuffer> buf_kv_loc_v;
    id<MTLBuffer> buf_kv_glb_k;
    id<MTLBuffer> buf_kv_glb_v;
    id<MTLBuffer> buf_sc;
    id<MTLBuffer> buf_st;
    id<MTLBuffer> buf_w12;
    id<MTLBuffer> buf_w12_rp;
    id<MTLBuffer> buf_w12_patch;
    id<MTLBuffer> buf_head_q4;
    id<MTLBuffer> buf_head_scales;
    id<MTLBuffer> buf_head_err;
    id<MTLBuffer> buf_logits;
    id<MTLBuffer> buf_compact_args;

    // DSpark MTP Drafter state
    int has_dspark;
    id<MTLLibrary> lib_ds;
    id<MTLComputePipelineState> pso_ds_fold;
    id<MTLComputePipelineState> pso_ds_ctx_fuse;
    id<MTLComputePipelineState> pso_ds_kv_commit;
    id<MTLComputePipelineState> pso_ds_init_slots;
    id<MTLComputePipelineState> pso_ds_nvfp4_gemm;
    id<MTLComputePipelineState> pso_ds_qk_rope;
    id<MTLComputePipelineState> pso_ds_attn;
    id<MTLComputePipelineState> pso_ds_resid_norm;
    id<MTLComputePipelineState> pso_ds_stage3_prep;
    id<MTLComputePipelineState> pso_ds_reset_mk;
    id<MTLComputePipelineState> pso_ds_rnn_hf;
    id<MTLComputePipelineState> pso_ds_unembed_q4;
    id<MTLComputePipelineState> pso_ds_unembed_bf16;
    id<MTLComputePipelineState> pso_ds_mk_sw;
    id<MTLComputePipelineState> pso_ds_mk_gate;
    id<MTLComputePipelineState> pso_ds_mk_m_fp4;
    id<MTLComputePipelineState> pso_ds_mk_reduce;
    id<MTLComputePipelineState> pso_ds_mk_pers_lin;
    id<MTLComputePipelineState> pso_ds_mk_pers;

    id<MTLBuffer> buf_ds_dd;
    id<MTLBuffer> buf_ds_args; // [32] InkDraftArgs
    id<MTLBuffer> buf_ds_w;
    id<MTLBuffer> buf_ds_s;
    id<MTLBuffer> buf_ds_bf16;
    id<MTLBuffer> buf_ds_sc;
    id<MTLBuffer> buf_ds_m_w;
    id<MTLBuffer> buf_ds_m_s;
    id<MTLBuffer> buf_ds_m_outer;
    id<MTLBuffer> buf_ds_bvec;
    id<MTLBuffer> buf_ds_kv_k;
    id<MTLBuffer> buf_ds_kv_v;
    uint32_t ds_markov_gmax_lin;
    uint32_t ds_markov_default_lin;
    uint32_t ds_markov_gmax;
    uint32_t ds_markov_default_grid;

    id<MTLIndirectCommandBuffer> icb_moe;
    id<MTLBuffer> buf_icb_args;

    uint32_t max_ctx;
    uint32_t certified_gmax_t1;
    uint32_t certified_gmax_tb8;
    uint32_t default_grid_t1;
    int      has_w12;
    int      has_2stage;

    int has_metal4;
    id  q4;
    id  alloc4;
    id  cmd4;
    id  arg4;
    id  res4;
}
@end

@implementation InkCtxObj
@end

static id<MTLComputePipelineState> ink_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, BOOL icb) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "inkling_bridge: missing function %s\n", [name UTF8String]);
        return nil;
    }
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = icb;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!pso) {
        fprintf(stderr, "inkling_bridge: PSO error for %s: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static void ink_bind_m3(id<MTLComputeCommandEncoder> enc, InkCtxObj* c) {
    [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
    [enc setBuffer:c->buf_W1 offset:0 atIndex:1];
    [enc setBuffer:c->buf_md offset:0 atIndex:2];
    [enc setBuffer:c->buf_f32 offset:0 atIndex:4];
    [enc setBuffer:c->buf_kv_loc_k offset:0 atIndex:5];
    [enc setBuffer:c->buf_kv_loc_v offset:0 atIndex:6];
    [enc setBuffer:c->buf_kv_glb_k offset:0 atIndex:7];
    [enc setBuffer:c->buf_kv_glb_v offset:0 atIndex:8];
    [enc setBuffer:c->buf_sc offset:0 atIndex:9];
    [enc setBuffer:c->buf_st offset:0 atIndex:10];
    [enc setBuffer:c->buf_w12 offset:0 atIndex:11];
    [enc setBuffer:c->buf_w12_rp offset:0 atIndex:12];
    [enc setBuffer:c->buf_w12_patch offset:0 atIndex:13];
    [enc setBuffer:c->buf_head_q4 offset:0 atIndex:14];
    [enc setBuffer:c->buf_head_scales offset:0 atIndex:15];
    [enc setBuffer:c->buf_head_err offset:0 atIndex:16];
    [enc setBuffer:c->buf_logits offset:0 atIndex:17];
}

static void ink_encode_head_m3(id<MTLComputeCommandEncoder> enc, InkCtxObj* c, uint32_t T, uint32_t head_mode, uint32_t head_G) {
    if (head_mode == 0) return;
    [enc setBuffer:c->buf_sa offset:0 atIndex:3];
    if (head_mode == 2 && c->has_2stage) {
        [enc setComputePipelineState:c->pso_head_s1_prep];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:(T == 1 ? c->pso_head_s1_scan_t1 : c->pso_head_s1_scan_tb8)];
        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_head_s2a];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_head_s2b];
        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_head_argmax];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:c->pso_head_bf16];
        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_head_argmax];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// Fast live per-PSO co-residency certifier using 2 visits (= 23 real cooperative barriers!)
static uint32_t ink_certify_pso_gmax(InkCtxObj* c, id<MTLComputePipelineState> pso) {
    InkModelDesc* md = (InkModelDesc*)[c->buf_md contents];
    uint32_t saved_spin = md->max_spin;
    md->max_spin = 400000;
    md->act_quant = 0;

    InkStepArgs* sa = (InkStepArgs*)[c->buf_sa contents];
    memset(&sa[0], 0, sizeof(InkStepArgs));
    sa[0].T = 1;
    sa[0].rows[0].pos = 0;
    sa[0].rows[0].tok = 1;
    sa[0].rows[0].kv_slot = 0;
    sa[0].rows[0].lag1 = -999999;
    sa[0].rows[0].lag2 = -999999;
    sa[0].rows[0].lag3 = -999999;
    sa[0].rows[0].anc_mask = 1u;
    sa[0].rows[0].ctx_before = 0;
    sa[0].use_w12 = 0;
    sa[0].max_visits = 2; // 2 visits = 23 real grid barriers in ~1.5 ms!

    uint32_t lo = 16, hi = 180, best = 16;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) / 2;
        memset([c->buf_st contents], 0, sizeof(InkBarrierStateC));
        sa[0].grid_size = mid;

        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        ink_bind_m3(enc, c);
        [enc setBuffer:c->buf_sa offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        InkBarrierStateC* st = (InkBarrierStateC*)[c->buf_st contents];
        if ([cb status] == MTLCommandBufferStatusCompleted && st->timed_out == 0) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid <= 16) break;
            hi = mid - 1;
        }
    }
    md->max_spin = saved_spin;
    md->act_quant = 1;
    sa[0].max_visits = 0;
    memset([c->buf_sc contents], 0, sizeof(InkScratchC));
    return best;
}

InkCtx* ink_init(
    const char* shader_src,
    const void* w0_ptr, size_t w0_len,
    const void* w1_ptr, size_t w1_len,
    const InkModelDesc* md,
    const float* f32_consts, size_t f32_consts_len,
    const uint32_t* w12_data, size_t w12_u32_len,
    const uint32_t* w12_rp, size_t w12_rp_len,
    const uint32_t* w12_patch, size_t w12_patch_len,
    const uint32_t* head_q4, size_t head_q4_u32_len,
    const uint16_t* head_scales, size_t head_scales_u16_len,
    const float* head_err, size_t head_err_len,
    uint32_t max_ctx,
    InkInitInfo* info_out
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "inkling_bridge: no Metal device!\n");
            return NULL;
        }

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        NSString* src = [NSString stringWithUTF8String:shader_src];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "inkling_bridge: MSL compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        InkCtxObj* c = [InkCtxObj new];
        c->dev = dev;
        c->q3  = [dev newCommandQueue];
        c->lib = lib;
        c->max_ctx = max_ctx;
        c->has_w12 = (w12_u32_len > 16) ? 1 : 0;
        c->has_2stage = (head_q4_u32_len > 16) ? 1 : 0;

        c->pso_embed           = ink_make_pso(dev, lib, @"k_ink_embed", NO);
        c->pso_msgz            = ink_make_pso(dev, lib, @"k_ink_msgz_hoist", NO);
        c->pso_tap             = ink_make_pso(dev, lib, @"k_ink_capture_tap", NO);
        c->pso_blend_s1_t1     = ink_make_pso(dev, lib, @"k_ink_loop_blend_s1_t1", NO);
        c->pso_blend_s1_tb8    = ink_make_pso(dev, lib, @"k_ink_loop_blend_s1_tb8", NO);
        c->pso_blend_gemv_t1   = ink_make_pso(dev, lib, @"k_ink_loop_blend_gemv_t1", NO);
        c->pso_blend_gemv_tb8  = ink_make_pso(dev, lib, @"k_ink_loop_blend_gemv_tb8", NO);
        c->pso_blend_norm      = ink_make_pso(dev, lib, @"k_ink_loop_blend_norm", NO);
        c->pso_qkvr_t1         = ink_make_pso(dev, lib, @"k_ink_qkvr_t1", NO);
        c->pso_qkvr_tb8        = ink_make_pso(dev, lib, @"k_ink_qkvr_tb8", NO);
        c->pso_attn_prep_t1    = ink_make_pso(dev, lib, @"k_ink_attn_prep_t1", NO);
        c->pso_attn_prep_tb8   = ink_make_pso(dev, lib, @"k_ink_attn_prep_tb8", NO);
        c->pso_attn_core       = ink_make_pso(dev, lib, @"k_ink_attn_core", NO);
        c->pso_oproj_t1        = ink_make_pso(dev, lib, @"k_ink_oproj_sconv_t1", NO);
        c->pso_oproj_tb8       = ink_make_pso(dev, lib, @"k_ink_oproj_sconv_tb8", NO);
        c->pso_mlp_res         = ink_make_pso(dev, lib, @"k_ink_mlp_attnres", NO);
        c->pso_router          = ink_make_pso(dev, lib, @"k_ink_router_quant", NO);
        c->pso_route_topk      = ink_make_pso(dev, lib, @"k_ink_route_topk", NO);
        c->pso_moe_w13_t1      = ink_make_pso(dev, lib, @"k_ink_moe_w13_t1", YES);
        c->pso_moe_w13_tb8     = ink_make_pso(dev, lib, @"k_ink_moe_w13_tb8", YES);
        c->pso_moe_q4a         = ink_make_pso(dev, lib, @"k_ink_moe_q4a", YES);
        c->pso_moe_w2_t1       = ink_make_pso(dev, lib, @"k_ink_moe_w2_t1", YES);
        c->pso_moe_w2_tb8      = ink_make_pso(dev, lib, @"k_ink_moe_w2_tb8", YES);
        c->pso_post_comb       = ink_make_pso(dev, lib, @"k_ink_post_moe_comb", NO);
        c->pso_post_stack_t1   = ink_make_pso(dev, lib, @"k_ink_post_moe_stack_t1", NO);
        c->pso_post_stack_tb8  = ink_make_pso(dev, lib, @"k_ink_post_moe_stack_tb8", NO);
        c->pso_encode_icb      = ink_make_pso(dev, lib, @"k_ink_encode_moe_icb", NO);
        c->pso_body_pers_t1    = ink_make_pso(dev, lib, @"k_ink_body_persistent_t1", NO);
        c->pso_body_pers_tb8   = ink_make_pso(dev, lib, @"k_ink_body_persistent_tb8", NO);
        c->pso_head_bf16       = ink_make_pso(dev, lib, @"k_ink_head_bf16", NO);
        c->pso_head_s1_prep    = ink_make_pso(dev, lib, @"k_ink_head_s1_prep", NO);
        c->pso_head_s1_scan_t1 = ink_make_pso(dev, lib, @"k_ink_head_s1_scan_t1", NO);
        c->pso_head_s1_scan_tb8 = ink_make_pso(dev, lib, @"k_ink_head_s1_scan_tb8", NO);
        c->pso_head_s2a        = ink_make_pso(dev, lib, @"k_ink_head_s2a_bound", NO);
        c->pso_head_s2b        = ink_make_pso(dev, lib, @"k_ink_head_s2b_verify", NO);
        c->pso_head_argmax     = ink_make_pso(dev, lib, @"k_ink_head_argmax", NO);
        c->pso_compact_tree    = ink_make_pso(dev, lib, @"k_ink_compact_tree_state", NO);

        if (!c->pso_body_pers_t1 || !c->pso_moe_w13_t1 || !c->pso_head_s1_scan_t1 || !c->pso_encode_icb || !c->pso_post_stack_t1) {
            return NULL;
        }

        fprintf(stderr, "inkling_bridge: PSO maxTG | t1: qkvr=%lu oproj=%lu w13=%lu w2=%lu h_s1=%lu pers=%lu | tb8: qkvr=%lu oproj=%lu w13=%lu w2=%lu h_s1=%lu pers=%lu\n",
                (unsigned long)[c->pso_qkvr_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_oproj_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_moe_w13_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_moe_w2_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_head_s1_scan_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_body_pers_t1 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_qkvr_tb8 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_oproj_tb8 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_moe_w13_tb8 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_moe_w2_tb8 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_head_s1_scan_tb8 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_body_pers_tb8 maxTotalThreadsPerThreadgroup]);

        c->buf_W0 = [dev newBufferWithBytesNoCopy:(void*)w0_ptr length:w0_len options:MTLResourceStorageModeShared deallocator:nil];
        if (!c->buf_W0) { fprintf(stderr, "inkling_bridge: bytesNoCopy W0 failed\n"); return NULL; }
        if (w1_len > 0 && w1_ptr != NULL) {
            c->buf_W1 = [dev newBufferWithBytesNoCopy:(void*)w1_ptr length:w1_len options:MTLResourceStorageModeShared deallocator:nil];
            if (!c->buf_W1) { fprintf(stderr, "inkling_bridge: bytesNoCopy W1 failed\n"); return NULL; }
        } else {
            c->buf_W1 = c->buf_W0;
        }

        c->buf_md  = [dev newBufferWithBytes:md length:sizeof(InkModelDesc) options:MTLResourceStorageModeShared];
        c->buf_sa  = [dev newBufferWithLength:(96 * sizeof(InkStepArgs)) options:MTLResourceStorageModeShared];
        c->buf_f32 = [dev newBufferWithBytes:f32_consts length:(f32_consts_len * sizeof(float)) options:MTLResourceStorageModeShared];

        size_t loc_kv_bytes = (size_t)40 * 1024 * 1024 * sizeof(uint16_t);
        size_t glb_kv_bytes = (size_t)8 * (size_t)max_ctx * 1024 * sizeof(uint16_t);
        c->buf_kv_loc_k = [dev newBufferWithLength:loc_kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_kv_loc_v = [dev newBufferWithLength:loc_kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_kv_glb_k = [dev newBufferWithLength:glb_kv_bytes options:MTLResourceStorageModePrivate];
        c->buf_kv_glb_v = [dev newBufferWithLength:glb_kv_bytes options:MTLResourceStorageModePrivate];

        c->buf_sc = [dev newBufferWithLength:sizeof(InkScratchC) options:MTLResourceStorageModeShared];
        memset([c->buf_sc contents], 0, sizeof(InkScratchC));
        c->buf_st = [dev newBufferWithLength:sizeof(InkBarrierStateC) options:MTLResourceStorageModeShared];
        memset([c->buf_st contents], 0, sizeof(InkBarrierStateC));

        c->buf_w12       = [dev newBufferWithBytes:w12_data length:(w12_u32_len * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        c->buf_w12_rp    = [dev newBufferWithBytes:w12_rp length:(w12_rp_len * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        c->buf_w12_patch = [dev newBufferWithBytes:w12_patch length:(w12_patch_len * sizeof(uint32_t)) options:MTLResourceStorageModeShared];

        c->buf_head_q4     = [dev newBufferWithBytes:head_q4 length:(head_q4_u32_len * sizeof(uint32_t)) options:MTLResourceStorageModeShared];
        c->buf_head_scales = [dev newBufferWithBytes:head_scales length:(head_scales_u16_len * sizeof(uint16_t)) options:MTLResourceStorageModeShared];
        c->buf_head_err    = [dev newBufferWithBytes:head_err length:(head_err_len * sizeof(float)) options:MTLResourceStorageModeShared];
        c->buf_logits      = [dev newBufferWithLength:((size_t)INK_MAX_T * INK_V0 * sizeof(float)) options:MTLResourceStorageModeShared];
        c->buf_compact_args = [dev newBufferWithLength:sizeof(InkCompactArgs) options:MTLResourceStorageModeShared];

        MTLIndirectCommandBufferDescriptor* icb_desc = [MTLIndirectCommandBufferDescriptor new];
        icb_desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        icb_desc.inheritBuffers = NO;
        icb_desc.inheritPipelineState = NO;
        icb_desc.maxKernelBufferBindCount = 18;
        c->icb_moe = [dev newIndirectCommandBufferWithDescriptor:icb_desc maxCommandCount:(INK_NVIS * 3) options:MTLResourceStorageModePrivate];
        c->buf_icb_args = [dev newBufferWithLength:(INK_NVIS * sizeof(InkMoeIcbArgsC)) options:MTLResourceStorageModeShared];

        c->has_metal4 = 0;
        if (@available(macOS 26.0, *)) {
            if ([dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
                id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
                id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
                id<MTL4CommandBuffer> cmd4 = [dev newCommandBuffer];
                MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = 18;
                NSError* aerr = nil;
                id<MTL4ArgumentTable> arg4 = [dev newArgumentTableWithDescriptor:atd error:&aerr];
                MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
                rsd.initialCapacity = 48;
                NSError* rerr = nil;
                id<MTLResidencySet> res4 = [dev newResidencySetWithDescriptor:rsd error:&rerr];
                if (q4 && alloc4 && cmd4 && arg4 && res4) {
                    NSArray<id<MTLAllocation>>* bufs = @[
                        c->buf_W0, c->buf_W1, c->buf_md, c->buf_sa, c->buf_f32,
                        c->buf_kv_loc_k, c->buf_kv_loc_v, c->buf_kv_glb_k, c->buf_kv_glb_v,
                        c->buf_sc, c->buf_st, c->buf_w12, c->buf_w12_rp, c->buf_w12_patch,
                        c->buf_head_q4, c->buf_head_scales, c->buf_head_err, c->buf_logits,
                        c->buf_compact_args
                    ];
                    for (id<MTLAllocation> b in bufs) [res4 addAllocation:b];
                    [res4 commit];
                    [q4 addResidencySet:res4];
                    c->q4 = q4; c->alloc4 = alloc4; c->cmd4 = cmd4; c->arg4 = arg4; c->res4 = res4;
                    c->has_metal4 = 1;
                }
            }
        }

        c->certified_gmax_t1  = ink_certify_pso_gmax(c, c->pso_body_pers_t1);
        c->certified_gmax_tb8 = ink_certify_pso_gmax(c, c->pso_body_pers_tb8);
        c->default_grid_t1 = (c->certified_gmax_t1 > 24) ? ((c->certified_gmax_t1 * 88) / 100) : c->certified_gmax_t1;
        if (c->default_grid_t1 < 16) c->default_grid_t1 = c->certified_gmax_t1;

        if (info_out) {
            info_out->certified_gmax = c->certified_gmax_t1;
            info_out->default_grid   = c->default_grid_t1;
            info_out->body_max_tg    = (uint32_t)[c->pso_body_pers_t1 maxTotalThreadsPerThreadgroup];
            info_out->has_metal4     = (uint32_t)c->has_metal4;
            info_out->max_buf_gib    = (double)[dev maxBufferLength] / (1024.0 * 1024.0 * 1024.0);
            info_out->rec_ws_gib     = (double)[dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0);
        }
        return (__bridge_retained InkCtx*)c;
    }
}

void ink_destroy(InkCtx* ctx) {
    if (!ctx) return;
    @autoreleasepool { InkCtxObj* c = (__bridge_transfer InkCtxObj*)ctx; (void)c; }
}

void ink_reset_state(InkCtx* ctx) {
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        memset([c->buf_sc contents], 0, sizeof(InkScratchC));
        memset([c->buf_st contents], 0, sizeof(InkBarrierStateC));
        if (c->has_dspark && c->buf_ds_sc) {
            memset([c->buf_ds_sc contents], 0, sizeof(InkDraftScratchC));
        }
    }
}

static void populate_step_args(
    InkCtxObj* c, const InkStepRow* rows, uint32_t T,
    uint32_t head_G, uint32_t use_w12, uint32_t head_mode, uint32_t write_logits
) {
    InkStepArgs* sa = (InkStepArgs*)[c->buf_sa contents];
    for (uint32_t v = 0; v < INK_NVIS; v++) {
        memcpy(sa[v].rows, rows, T * sizeof(InkStepRow));
        sa[v].T = T;
        sa[v].visit_idx = v;
        sa[v].grid_size = head_G;
        sa[v].use_w12 = (use_w12 && c->has_w12) ? 1u : 0u;
        sa[v].head_mode = head_mode;
        sa[v].write_logits = write_logits;
        sa[v].stage_sub = 0;
        sa[v].max_visits = 0;
        sa[48 + v] = sa[v];
        sa[48 + v].stage_sub = 1;
    }
}

InkStepOut ink_step(
    InkCtx* ctx, uint32_t tier, const InkStepRow* rows, uint32_t T,
    uint32_t grid_size, uint32_t use_w12, uint32_t head_mode,
    uint32_t act_quant, uint32_t stack_bf16, float* out_logits_opt
) {
    InkStepOut out;
    memset(&out, 0, sizeof(out));
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        int is_t1 = (T == 1);
        int auto_grid = (grid_size == 0);
        uint32_t gmax_cur = is_t1 ? c->certified_gmax_t1 : c->certified_gmax_tb8;
        uint32_t def_pers = is_t1 ? c->default_grid_t1 : gmax_cur;
        uint32_t G_body = auto_grid ? ((tier == 3) ? def_pers : 240u) : grid_size;
        if (tier == 3 && G_body > gmax_cur) G_body = gmax_cur;
        uint32_t head_G = 360u;
        uint32_t write_logits = (out_logits_opt != NULL) ? 1u : 0u;
        if (write_logits) head_mode = 1u;

        InkModelDesc* md = (InkModelDesc*)[c->buf_md contents];
        md->use_w12 = (use_w12 && c->has_w12) ? 1u : 0u;
        md->head_mode = head_mode;
        md->act_quant = act_quant;
        md->stack_bf16 = stack_bf16;
        md->write_logits = write_logits;
        md->grid_size = G_body;

        populate_step_args(c, rows, T, head_G, use_w12, head_mode, write_logits);
        memset([c->buf_st contents], 0, sizeof(InkBarrierStateC));

        id<MTLComputePipelineState> p_bs1   = is_t1 ? c->pso_blend_s1_t1   : c->pso_blend_s1_tb8;
        id<MTLComputePipelineState> p_bgemv = is_t1 ? c->pso_blend_gemv_t1 : c->pso_blend_gemv_tb8;
        id<MTLComputePipelineState> p_qkvr  = is_t1 ? c->pso_qkvr_t1       : c->pso_qkvr_tb8;
        id<MTLComputePipelineState> p_aprep = is_t1 ? c->pso_attn_prep_t1  : c->pso_attn_prep_tb8;
        id<MTLComputePipelineState> p_oproj = is_t1 ? c->pso_oproj_t1      : c->pso_oproj_tb8;
        id<MTLComputePipelineState> p_w13   = is_t1 ? c->pso_moe_w13_t1    : c->pso_moe_w13_tb8;
        id<MTLComputePipelineState> p_w2    = is_t1 ? c->pso_moe_w2_t1     : c->pso_moe_w2_tb8;
        id<MTLComputePipelineState> p_pstack = is_t1 ? c->pso_post_stack_t1 : c->pso_post_stack_tb8;

        if (tier == 0 || tier == 2) {
            int use_icb = (tier == 2);
            if (use_icb) {
                InkMoeIcbArgsC* ia = (InkMoeIcbArgsC*)[c->buf_icb_args contents];
                uint64_t icb_id = [c->icb_moe gpuResourceID]._impl;
                uint64_t pw13   = [p_w13 gpuResourceID]._impl;
                uint64_t pq4a   = [c->pso_moe_q4a gpuResourceID]._impl;
                uint64_t pw2    = [p_w2 gpuResourceID]._impl;
                uint64_t w0_a   = [c->buf_W0 gpuAddress], w1_a = [c->buf_W1 gpuAddress];
                uint64_t md_a   = [c->buf_md gpuAddress], sa_b = [c->buf_sa gpuAddress];
                uint64_t f32_a  = [c->buf_f32 gpuAddress], sc_a = [c->buf_sc gpuAddress];
                for (uint32_t v = 0; v < INK_NVIS; v++) {
                    ia[v].icb_id = icb_id; ia[v].pso_w13_id = pw13; ia[v].pso_q4a_id = pq4a; ia[v].pso_w2_id = pw2;
                    ia[v].w0_addr = w0_a; ia[v].w1_addr = w1_a; ia[v].md_addr = md_a;
                    ia[v].sa_addr = sa_b + (uint64_t)v * sizeof(InkStepArgs);
                    ia[v].f32_addr = f32_a; ia[v].sc_addr = sc_a;
                    ia[v].max_grid = G_body; ia[v].cmd_base = v * 3u;
                }
            }

            double t0 = ink_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            ink_bind_m3(enc, c);
            if (use_icb) {
                [enc useResource:c->icb_moe usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [enc useResource:c->buf_W0 usage:MTLResourceUsageRead];
                [enc useResource:c->buf_W1 usage:MTLResourceUsageRead];
                [enc useResource:c->buf_md usage:MTLResourceUsageRead];
                [enc useResource:c->buf_sa usage:MTLResourceUsageRead];
                [enc useResource:c->buf_f32 usage:MTLResourceUsageRead];
                [enc useResource:c->buf_sc usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }

            [enc setBuffer:c->buf_sa offset:0 atIndex:3];
            [enc setComputePipelineState:c->pso_embed];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (uint32_t v = 0; v < INK_NVIS; v++) {
                InkVisitMeta vm = md->visits[v];
                size_t sa0 = (size_t)v * sizeof(InkStepArgs);
                size_t sa1 = (size_t)(48 + v) * sizeof(InkStepArgs);
                [enc setBuffer:c->buf_sa offset:sa0 atIndex:3];

                if (vm.layer == 6u && vm.pass > 0u) {
                    [enc setComputePipelineState:c->pso_msgz];
                    [enc dispatchThreadgroups:MTLSizeMake(48 + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                if (vm.tap_idx >= 0) {
                    [enc setComputePipelineState:c->pso_tap];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                if (vm.pass > 0u) {
                    [enc setComputePipelineState:p_bs1];
                    [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_bgemv];
                    [enc dispatchThreadgroups:MTLSizeMake(216, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:c->pso_blend_norm];
                    [enc dispatchThreadgroups:MTLSizeMake(3 * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                uint32_t g_qkvr  = auto_grid ? (vm.is_global ? 542u : 538u) : G_body;
                uint32_t g_oproj = auto_grid ? (is_t1 ? 144u : 288u) : G_body;
                uint32_t g_moe   = auto_grid ? (is_t1 ? 576u : 300u) : G_body;

                [enc setComputePipelineState:p_qkvr];
                [enc dispatchThreadgroups:MTLSizeMake(g_qkvr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_aprep];
                [enc dispatchThreadgroups:MTLSizeMake(T * INK_H + INK_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_attn_core];
                [enc dispatchThreadgroups:MTLSizeMake(T * INK_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_oproj];
                [enc dispatchThreadgroups:MTLSizeMake(g_oproj, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_mlp_res];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (vm.pass > 0u) {
                    [enc setBuffer:c->buf_sa offset:sa1 atIndex:3];
                    [enc setComputePipelineState:p_bs1];
                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_bgemv];
                    [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:c->pso_blend_norm];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setBuffer:c->buf_sa offset:sa0 atIndex:3];
                }

                [enc setComputePipelineState:c->pso_router];
                [enc dispatchThreadgroups:MTLSizeMake(32 + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:c->pso_route_topk];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (use_icb) {
                    [enc setComputePipelineState:c->pso_encode_icb];
                    [enc setBuffer:c->buf_icb_args offset:(size_t)v * sizeof(InkMoeIcbArgsC) atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc executeCommandsInBuffer:c->icb_moe withRange:NSMakeRange(v * 3u, 3u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setBuffer:c->buf_W0 offset:0 atIndex:0];
                } else {
                    [enc setComputePipelineState:p_w13];
                    [enc dispatchThreadgroups:MTLSizeMake(g_moe, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:c->pso_moe_q4a];
                    [enc dispatchThreadgroups:MTLSizeMake(T * INK_TOPK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_w2];
                    [enc dispatchThreadgroups:MTLSizeMake(g_moe, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                if (!is_t1) {
                    [enc setComputePipelineState:c->pso_post_comb];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                [enc setComputePipelineState:p_pstack];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            ink_encode_head_m3(enc, c, T, head_mode, head_G);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = ink_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        } else if (tier == 1) {
            if (!c->has_metal4) { out.cmd_status = -99; return out; }
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue> q4 = c->q4; id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer> cmd4 = c->cmd4; id<MTL4ArgumentTable> arg4 = c->arg4;
                [alloc4 reset];
                double t0 = ink_now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];

                [arg4 setAddress:[c->buf_W0 gpuAddress] atIndex:0];
                [arg4 setAddress:[c->buf_W1 gpuAddress] atIndex:1];
                [arg4 setAddress:[c->buf_md gpuAddress] atIndex:2];
                uint64_t sa_base = [c->buf_sa gpuAddress];
                [arg4 setAddress:sa_base atIndex:3];
                [arg4 setAddress:[c->buf_f32 gpuAddress] atIndex:4];
                [arg4 setAddress:[c->buf_kv_loc_k gpuAddress] atIndex:5];
                [arg4 setAddress:[c->buf_kv_loc_v gpuAddress] atIndex:6];
                [arg4 setAddress:[c->buf_kv_glb_k gpuAddress] atIndex:7];
                [arg4 setAddress:[c->buf_kv_glb_v gpuAddress] atIndex:8];
                [arg4 setAddress:[c->buf_sc gpuAddress] atIndex:9];
                [arg4 setAddress:[c->buf_st gpuAddress] atIndex:10];
                [arg4 setAddress:[c->buf_w12 gpuAddress] atIndex:11];
                [arg4 setAddress:[c->buf_w12_rp gpuAddress] atIndex:12];
                [arg4 setAddress:[c->buf_w12_patch gpuAddress] atIndex:13];
                [arg4 setAddress:[c->buf_head_q4 gpuAddress] atIndex:14];
                [arg4 setAddress:[c->buf_head_scales gpuAddress] atIndex:15];
                [arg4 setAddress:[c->buf_head_err gpuAddress] atIndex:16];
                [arg4 setAddress:[c->buf_logits gpuAddress] atIndex:17];

                [enc setArgumentTable:arg4];
                [enc setComputePipelineState:c->pso_embed];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                for (uint32_t v = 0; v < INK_NVIS; v++) {
                    InkVisitMeta vm = md->visits[v];
                    uint64_t sa0 = sa_base + (uint64_t)v * sizeof(InkStepArgs);
                    uint64_t sa1 = sa_base + (uint64_t)(48 + v) * sizeof(InkStepArgs);
                    [arg4 setAddress:sa0 atIndex:3];
                    [enc setArgumentTable:arg4];

                    if (vm.layer == 6u && vm.pass > 0u) {
                        [enc setComputePipelineState:c->pso_msgz];
                        [enc dispatchThreadgroups:MTLSizeMake(48 + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                    if (vm.tap_idx >= 0) {
                        [enc setComputePipelineState:c->pso_tap];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    }
                    if (vm.pass > 0u) {
                        [enc setComputePipelineState:p_bs1];
                        [enc dispatchThreadgroups:MTLSizeMake(24, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:p_bgemv];
                        [enc dispatchThreadgroups:MTLSizeMake(216, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_blend_norm];
                        [enc dispatchThreadgroups:MTLSizeMake(3 * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    }

                    uint32_t g_qkvr  = auto_grid ? (vm.is_global ? 542u : 538u) : G_body;
                    uint32_t g_oproj = auto_grid ? (is_t1 ? 144u : 288u) : G_body;
                    uint32_t g_moe   = auto_grid ? (is_t1 ? 576u : 300u) : G_body;

                    [enc setComputePipelineState:p_qkvr];
                    [enc dispatchThreadgroups:MTLSizeMake(g_qkvr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:p_aprep];
                    [enc dispatchThreadgroups:MTLSizeMake(T * INK_H + INK_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_attn_core];
                    [enc dispatchThreadgroups:MTLSizeMake(T * INK_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:p_oproj];
                    [enc dispatchThreadgroups:MTLSizeMake(g_oproj, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_mlp_res];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    if (vm.pass > 0u) {
                        [arg4 setAddress:sa1 atIndex:3];
                        [enc setArgumentTable:arg4];
                        [enc setComputePipelineState:p_bs1];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:p_bgemv];
                        [enc dispatchThreadgroups:MTLSizeMake(72, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_blend_norm];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [arg4 setAddress:sa0 atIndex:3];
                        [enc setArgumentTable:arg4];
                    }

                    [enc setComputePipelineState:c->pso_router];
                    [enc dispatchThreadgroups:MTLSizeMake(32 + T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_route_topk];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:p_w13];
                    [enc dispatchThreadgroups:MTLSizeMake(g_moe, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_moe_q4a];
                    [enc dispatchThreadgroups:MTLSizeMake(T * INK_TOPK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:p_w2];
                    [enc dispatchThreadgroups:MTLSizeMake(g_moe, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    if (!is_t1) {
                        [enc setComputePipelineState:c->pso_post_comb];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    }

                    [enc setComputePipelineState:p_pstack];
                    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }

                if (head_mode > 0) {
                    [arg4 setAddress:sa_base atIndex:3];
                    [enc setArgumentTable:arg4];
                    if (head_mode == 2 && c->has_2stage) {
                        [enc setComputePipelineState:c->pso_head_s1_prep];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:(is_t1 ? c->pso_head_s1_scan_t1 : c->pso_head_s1_scan_tb8)];
                        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_head_s2a];
                        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_head_s2b];
                        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_head_argmax];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:c->pso_head_bf16];
                        [enc dispatchThreadgroups:MTLSizeMake(head_G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_head_argmax];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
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
                double t1 = ink_now_ms();
                out.wall_ms = t1 - t0;
                out.gpu_ms = gpu_dur;
                out.cmd_status = stc;
            }
        } else if (tier == 3) {
            double t0 = ink_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            ink_bind_m3(enc, c);
            [enc setBuffer:c->buf_sa offset:0 atIndex:3];
            [enc setComputePipelineState:(is_t1 ? c->pso_body_pers_t1 : c->pso_body_pers_tb8)];
            [enc dispatchThreadgroups:MTLSizeMake(G_body, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (head_mode > 0) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                ink_encode_head_m3(enc, c, T, head_mode, head_G);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double t1 = ink_now_ms();
            out.wall_ms = t1 - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            out.cmd_status = (int32_t)[cb status];
        }

        InkBarrierStateC* st = (InkBarrierStateC*)[c->buf_st contents];
        out.timed_out = st->timed_out;
        out.surv_count = st->surv_count;
        for (uint32_t t = 0; t < T; t++) {
            out.out_greedy[t] = st->out_greedy[t];
            out.out_sample[t] = st->out_sample[t];
        }
        if (out_logits_opt != NULL && head_mode == 1u) {
            memcpy(out_logits_opt, [c->buf_logits contents], (size_t)T * INK_V0 * sizeof(float));
        }
    }
    return out;
}

static double run_one_cb_tg(InkCtxObj* c, id<MTLComputePipelineState> pso, size_t sa_off, uint32_t G, uint32_t tg) {
    id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    ink_bind_m3(enc, c);
    [enc setBuffer:c->buf_sa offset:sa_off atIndex:3];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
}

static double run_one_cb(InkCtxObj* c, id<MTLComputePipelineState> pso, size_t sa_off, uint32_t G) {
    return run_one_cb_tg(c, pso, sa_off, G, 256u);
}

InkPhaseProfile ink_profile_step(
    InkCtx* ctx, const InkStepRow* rows, uint32_t T,
    uint32_t grid_size, uint32_t use_w12, uint32_t head_mode,
    uint32_t act_quant, uint32_t stack_bf16
) {
    InkPhaseProfile p;
    memset(&p, 0, sizeof(p));
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        int is_t1 = (T == 1);
        int auto_grid = (grid_size == 0);
        uint32_t G = auto_grid ? 240u : grid_size;
        uint32_t head_G = 360u;
        InkModelDesc* md = (InkModelDesc*)[c->buf_md contents];
        md->use_w12 = (use_w12 && c->has_w12) ? 1u : 0u;
        md->head_mode = head_mode; md->act_quant = act_quant;
        md->stack_bf16 = stack_bf16; md->write_logits = 0;
        populate_step_args(c, rows, T, head_G, use_w12, head_mode, 0);
        memset([c->buf_st contents], 0, sizeof(InkBarrierStateC));

        id<MTLComputePipelineState> p_bs1   = is_t1 ? c->pso_blend_s1_t1   : c->pso_blend_s1_tb8;
        id<MTLComputePipelineState> p_bgemv = is_t1 ? c->pso_blend_gemv_t1 : c->pso_blend_gemv_tb8;
        id<MTLComputePipelineState> p_qkvr  = is_t1 ? c->pso_qkvr_t1       : c->pso_qkvr_tb8;
        id<MTLComputePipelineState> p_aprep = is_t1 ? c->pso_attn_prep_t1  : c->pso_attn_prep_tb8;
        id<MTLComputePipelineState> p_oproj = is_t1 ? c->pso_oproj_t1      : c->pso_oproj_tb8;
        id<MTLComputePipelineState> p_w13   = is_t1 ? c->pso_moe_w13_t1    : c->pso_moe_w13_tb8;
        id<MTLComputePipelineState> p_w2    = is_t1 ? c->pso_moe_w2_t1     : c->pso_moe_w2_tb8;
        id<MTLComputePipelineState> p_pstack = is_t1 ? c->pso_post_stack_t1 : c->pso_post_stack_tb8;

        p.embed_ms += run_one_cb(c, c->pso_embed, 0, T);
        for (uint32_t v = 0; v < INK_NVIS; v++) {
            InkVisitMeta vm = md->visits[v];
            size_t sa0 = (size_t)v * sizeof(InkStepArgs);
            size_t sa1 = (size_t)(48 + v) * sizeof(InkStepArgs);
            uint32_t g_qkvr  = auto_grid ? (vm.is_global ? 542u : 538u) : G;
            uint32_t g_oproj = auto_grid ? (is_t1 ? 144u : 288u) : G;
            uint32_t g_moe   = auto_grid ? (is_t1 ? 576u : 300u) : G;

            if (vm.layer == 6u && vm.pass > 0u) p.msgz_ms += run_one_cb(c, c->pso_msgz, sa0, 48 + T);
            if (vm.tap_idx >= 0) p.post_moe_ms += run_one_cb(c, c->pso_tap, sa0, T);
            if (vm.pass > 0u) {
                p.blend_ms += run_one_cb(c, p_bs1, sa0, 24);
                p.blend_ms += run_one_cb(c, p_bgemv, sa0, 216);
                p.blend_ms += run_one_cb(c, c->pso_blend_norm, sa0, 3 * T);
            }
            p.qkvr_ms      += run_one_cb(c, p_qkvr, sa0, g_qkvr);
            p.attn_prep_ms += run_one_cb(c, p_aprep, sa0, T * INK_H + INK_HKV);
            p.attn_core_ms += run_one_cb(c, c->pso_attn_core, sa0, T * INK_H);
            p.oproj_ms     += run_one_cb(c, p_oproj, sa0, g_oproj);
            p.mlp_res_ms   += run_one_cb(c, c->pso_mlp_res, sa0, T);
            if (vm.pass > 0u) {
                p.blend_ms += run_one_cb(c, p_bs1, sa1, 8);
                p.blend_ms += run_one_cb(c, p_bgemv, sa1, 72);
                p.blend_ms += run_one_cb(c, c->pso_blend_norm, sa1, T);
            }
            p.router_ms    += run_one_cb(c, c->pso_router, sa0, 32 + T);
            p.router_ms    += run_one_cb(c, c->pso_route_topk, sa0, 1);
            p.moe_w13_ms   += run_one_cb(c, p_w13, sa0, g_moe);
            p.moe_q4a_ms   += run_one_cb(c, c->pso_moe_q4a, sa0, T * INK_TOPK);
            p.moe_w2_ms    += run_one_cb(c, p_w2, sa0, g_moe);
            if (!is_t1) p.post_moe_ms += run_one_cb(c, c->pso_post_comb, sa0, T);
            p.post_moe_ms  += run_one_cb(c, p_pstack, sa0, T);
        }
        if (head_mode == 2 && c->has_2stage) {
            p.head_ms += run_one_cb(c, c->pso_head_s1_prep, 0, T);
            p.head_ms += run_one_cb(c, (is_t1 ? c->pso_head_s1_scan_t1 : c->pso_head_s1_scan_tb8), 0, head_G);
            p.head_ms += run_one_cb(c, c->pso_head_s2a, 0, T);
            p.head_ms += run_one_cb(c, c->pso_head_s2b, 0, head_G);
            p.head_ms += run_one_cb(c, c->pso_head_argmax, 0, 1);
        } else if (head_mode == 1) {
            p.head_ms += run_one_cb(c, c->pso_head_bf16, 0, head_G);
            p.head_ms += run_one_cb(c, c->pso_head_argmax, 0, 1);
        }
        p.total_ms = p.embed_ms + p.msgz_ms + p.blend_ms + p.qkvr_ms + p.attn_prep_ms
                   + p.attn_core_ms + p.oproj_ms + p.mlp_res_ms + p.router_ms
                   + p.moe_w13_ms + p.moe_q4a_ms + p.moe_w2_ms + p.post_moe_ms + p.head_ms;
    }
    return p;
}

// =================================================================================================
// TREE COMPACTOR + SLC-RESIDENT NVFP4 DSPARK MTP DRAFTER BRIDGE
// =================================================================================================

void ink_compact_tree(
    InkCtx* ctx, int32_t pos0, const int32_t* srcs, const int32_t* dsts, int32_t n_moves
) {
    if (!ctx || n_moves <= 0) return;
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        InkCompactArgs* ca = (InkCompactArgs*)[c->buf_compact_args contents];
        ca->pos0 = pos0;
        ca->n_moves = (n_moves > 7) ? 7 : n_moves;
        for (int32_t i = 0; i < ca->n_moves; i++) {
            ca->srcs[i] = srcs[i];
            ca->dsts[i] = dsts[i];
        }
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->pso_compact_tree];
        [enc setBuffer:c->buf_md offset:0 atIndex:2];
        [enc setBuffer:c->buf_compact_args offset:0 atIndex:3];
        [enc setBuffer:c->buf_kv_loc_k offset:0 atIndex:5];
        [enc setBuffer:c->buf_kv_loc_v offset:0 atIndex:6];
        [enc setBuffer:c->buf_kv_glb_k offset:0 atIndex:7];
        [enc setBuffer:c->buf_kv_glb_v offset:0 atIndex:8];
        [enc setBuffer:c->buf_sc offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(INK_NVIS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

static void ds_bind_m3(id<MTLComputeCommandEncoder> enc, InkCtxObj* c) {
    [enc setBuffer:c->buf_W0          offset:0 atIndex:0];
    [enc setBuffer:c->buf_W1          offset:0 atIndex:1];
    [enc setBuffer:c->buf_md          offset:0 atIndex:2];
    [enc setBuffer:c->buf_ds_dd       offset:0 atIndex:3];
    [enc setBuffer:c->buf_ds_args     offset:0 atIndex:4];
    [enc setBuffer:c->buf_ds_w        offset:0 atIndex:5];
    [enc setBuffer:c->buf_ds_s        offset:0 atIndex:6];
    [enc setBuffer:c->buf_ds_bf16     offset:0 atIndex:7];
    [enc setBuffer:c->buf_ds_sc       offset:0 atIndex:8];
    [enc setBuffer:c->buf_sc          offset:offsetof(InkScratchC, aux_taps) atIndex:9];
    [enc setBuffer:c->buf_ds_m_w      offset:0 atIndex:10];
    [enc setBuffer:c->buf_ds_m_s      offset:0 atIndex:11];
    [enc setBuffer:c->buf_ds_m_outer  offset:0 atIndex:12];
    [enc setBuffer:c->buf_ds_bvec     offset:0 atIndex:13];
    [enc setBuffer:c->buf_head_q4     offset:0 atIndex:14];
    [enc setBuffer:c->buf_head_scales offset:0 atIndex:15];
    [enc setBuffer:c->buf_ds_kv_k     offset:0 atIndex:16];
    [enc setBuffer:c->buf_ds_kv_v     offset:0 atIndex:17];
}

static void ds_populate_args(InkCtxObj* c, const InkDraftArgs* args, uint32_t mk_grid) {
    InkDraftArgs* da = (InkDraftArgs*)[c->buf_ds_args contents];
    InkDraftArgs base = *args;
    base.step_idx = 0;
    base.grid_size = mk_grid;
    base.max_steps = 0;
    base.op_kind = 0;
    da[0] = base;

    for (uint32_t ly = 0; ly < 3; ly++) {
        da[1 + ly] = base;
        da[1 + ly].op_kind = 0;
        da[1 + ly].step_idx = ly;

        uint32_t b = 4 + ly * 4;
        for (uint32_t k = 0; k < 4; k++) {
            da[b + k] = base;
            da[b + k].op_kind = k + 1u;
            da[b + k].step_idx = ly;
        }
    }
    for (uint32_t s = 0; s < 7; s++) {
        da[16 + s] = base;
        da[16 + s].step_idx = s;
        da[16 + s].grid_size = mk_grid;
    }
}

// Live co-residency certifier for a DSpark persistent Markov PSO (2 Markov steps = 8 real grid barriers!)
static uint32_t ds_certify_markov_pso(InkCtxObj* c, id<MTLComputePipelineState> pso) {
    InkDraftDesc* dd = (InkDraftDesc*)[c->buf_ds_dd contents];
    uint32_t saved_spin = dd->max_spin;
    dd->max_spin = 400000;

    InkDraftArgs* da = (InkDraftArgs*)[c->buf_ds_args contents];
    memset(&da[0], 0, sizeof(InkDraftArgs));
    da[0].anchor = 1;
    da[0].l_pos = 1;
    da[0].ndraft = 2;
    da[0].max_steps = 2;

    uint32_t lo = 16, hi = 240, best = 16;
    while (lo <= hi) {
        uint32_t mid = (lo + hi) / 2;
        InkDraftScratchC* sc = (InkDraftScratchC*)[c->buf_ds_sc contents];
        sc->bar_count = 0;
        sc->timed_out = 0;
        sc->mk_prev[0] = 1;
        sc->mk_prev[1] = 1;
        sc->mk_stop = 0;
        sc->out.has_b = 0;
        da[0].grid_size = mid;

        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        ds_bind_m3(enc, c);
        [enc dispatchThreadgroups:MTLSizeMake(mid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        if ([cb status] == MTLCommandBufferStatusCompleted && sc->timed_out == 0) {
            best = mid;
            lo = mid + 1;
        } else {
            if (mid <= 16) break;
            hi = mid - 1;
        }
    }
    dd->max_spin = saved_spin;
    da[0].max_steps = 0;
    memset([c->buf_ds_sc contents], 0, sizeof(InkDraftScratchC));
    return best;
}

int ink_init_dspark(
    InkCtx* ctx,
    const char* dspark_shader_src,
    const InkDraftDesc* dd_in,
    const uint8_t* nvfp4_w, size_t nvfp4_w_len,
    const uint8_t* nvfp4_s, size_t nvfp4_s_len,
    const uint16_t* bf16_blob, size_t bf16_u16_len,
    const uint16_t* how_t_bf16,
    const uint16_t* hob_bf16,
    InkDraftInitInfo* info_out
) {
    if (!ctx || !dspark_shader_src || !dd_in) return -1;
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        id<MTLDevice> dev = c->dev;
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        NSString* src = [NSString stringWithUTF8String:dspark_shader_src];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "inkling_bridge: dspark.metal compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return -2;
        }
        c->lib_ds = lib;

        c->pso_ds_fold         = ink_make_pso(dev, lib, @"k_dspark_fold_m_bvec", NO);
        c->pso_ds_ctx_fuse     = ink_make_pso(dev, lib, @"k_dspark_ctx_fuse", NO);
        c->pso_ds_kv_commit    = ink_make_pso(dev, lib, @"k_dspark_kv_commit", NO);
        c->pso_ds_init_slots   = ink_make_pso(dev, lib, @"k_dspark_init_slots", NO);
        c->pso_ds_nvfp4_gemm   = ink_make_pso(dev, lib, @"k_dspark_nvfp4_gemm", NO);
        c->pso_ds_qk_rope      = ink_make_pso(dev, lib, @"k_dspark_qk_rope", NO);
        c->pso_ds_attn         = ink_make_pso(dev, lib, @"k_dspark_attn", NO);
        c->pso_ds_resid_norm   = ink_make_pso(dev, lib, @"k_dspark_resid_norm", NO);
        c->pso_ds_stage3_prep  = ink_make_pso(dev, lib, @"k_dspark_stage3_prep", NO);
        c->pso_ds_reset_mk     = ink_make_pso(dev, lib, @"k_dspark_reset_markov", NO);
        c->pso_ds_rnn_hf       = ink_make_pso(dev, lib, @"k_dspark_rnn_hf", NO);
        c->pso_ds_unembed_q4   = ink_make_pso(dev, lib, @"k_dspark_unembed_q4", NO);
        c->pso_ds_unembed_bf16 = ink_make_pso(dev, lib, @"k_dspark_unembed_bf16", NO);
        c->pso_ds_mk_sw        = ink_make_pso(dev, lib, @"k_dspark_mk_sw", NO);
        c->pso_ds_mk_gate      = ink_make_pso(dev, lib, @"k_dspark_mk_gate", NO);
        c->pso_ds_mk_m_fp4     = ink_make_pso(dev, lib, @"k_dspark_mk_m_fp4", NO);
        c->pso_ds_mk_reduce    = ink_make_pso(dev, lib, @"k_dspark_mk_reduce", NO);
        c->pso_ds_mk_pers_lin  = ink_make_pso(dev, lib, @"k_dspark_markov_persistent_lin", NO);
        c->pso_ds_mk_pers      = ink_make_pso(dev, lib, @"k_dspark_markov_persistent", NO);

        if (!c->pso_ds_fold || !c->pso_ds_nvfp4_gemm || !c->pso_ds_mk_pers_lin || !c->pso_ds_mk_pers || !c->pso_ds_unembed_q4) {
            return -3;
        }

        InkDraftDesc dd = *dd_in;
        dd.max_ctx = c->max_ctx;
        dd.max_spin = 4000000;
        dd.use_q4_unembed = (uint32_t)c->has_2stage;

        c->buf_ds_dd   = [dev newBufferWithBytes:&dd length:sizeof(InkDraftDesc) options:MTLResourceStorageModeShared];
        c->buf_ds_args = [dev newBufferWithLength:(32 * sizeof(InkDraftArgs)) options:MTLResourceStorageModeShared];
        c->buf_ds_w    = [dev newBufferWithBytes:nvfp4_w length:nvfp4_w_len options:MTLResourceStorageModeShared];
        c->buf_ds_s    = [dev newBufferWithBytes:nvfp4_s length:nvfp4_s_len options:MTLResourceStorageModeShared];
        c->buf_ds_bf16 = [dev newBufferWithBytes:bf16_blob length:(bf16_u16_len * sizeof(uint16_t)) options:MTLResourceStorageModeShared];
        c->buf_ds_sc   = [dev newBufferWithLength:sizeof(InkDraftScratchC) options:MTLResourceStorageModeShared];
        memset([c->buf_ds_sc contents], 0, sizeof(InkDraftScratchC));

        size_t m_w_bytes = (size_t)INK_V0 * (INK_DS_MR / 2u);
        size_t m_s_bytes = (size_t)INK_V0 * (INK_DS_MR / 16u);
        size_t m_o_bytes = (size_t)INK_V0 * sizeof(float);
        size_t kv_bytes  = (size_t)(2u * INK_DS_RING + c->max_ctx) * INK_DS_DKV * sizeof(uint16_t);

        c->buf_ds_m_w     = [dev newBufferWithLength:m_w_bytes options:MTLResourceStorageModePrivate];
        c->buf_ds_m_s     = [dev newBufferWithLength:m_s_bytes options:MTLResourceStorageModePrivate];
        c->buf_ds_m_outer = [dev newBufferWithLength:m_o_bytes options:MTLResourceStorageModePrivate];
        c->buf_ds_bvec    = [dev newBufferWithLength:m_o_bytes options:MTLResourceStorageModePrivate];
        c->buf_ds_kv_k    = [dev newBufferWithLength:kv_bytes  options:MTLResourceStorageModePrivate];
        c->buf_ds_kv_v    = [dev newBufferWithLength:kv_bytes  options:MTLResourceStorageModePrivate];

        // One-time GPU fold: M = unembed @ how_t^T -> per-row NVFP4 (29.6 MB SLC-resident!) + bvec
        id<MTLBuffer> tmp_how = [dev newBufferWithBytes:how_t_bf16 length:((size_t)INK_DS_MR * INK_D * sizeof(uint16_t)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> tmp_hob = [dev newBufferWithBytes:hob_bf16   length:((size_t)INK_D * sizeof(uint16_t)) options:MTLResourceStorageModeShared];

        double tf0 = ink_now_ms();
        id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->pso_ds_fold];
        [enc setBuffer:c->buf_W0         offset:0 atIndex:0];
        [enc setBuffer:c->buf_W1         offset:0 atIndex:1];
        [enc setBuffer:c->buf_md         offset:0 atIndex:2];
        [enc setBuffer:tmp_how           offset:0 atIndex:5];
        [enc setBuffer:tmp_hob           offset:0 atIndex:6];
        [enc setBuffer:c->buf_ds_m_w     offset:0 atIndex:10];
        [enc setBuffer:c->buf_ds_m_s     offset:0 atIndex:11];
        [enc setBuffer:c->buf_ds_m_outer offset:0 atIndex:12];
        [enc setBuffer:c->buf_ds_bvec    offset:0 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(300, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double fold_ms = ink_now_ms() - tf0;
        tmp_how = nil;
        tmp_hob = nil;

        // Register all DSpark buffers in Metal 4 residency set!
        if (c->has_metal4) {
            if (@available(macOS 26.0, *)) {
                id<MTLResidencySet> res4 = c->res4;
                NSArray<id<MTLAllocation>>* ds_bufs = @[
                    c->buf_ds_dd, c->buf_ds_args, c->buf_ds_w, c->buf_ds_s, c->buf_ds_bf16,
                    c->buf_ds_sc, c->buf_ds_m_w, c->buf_ds_m_s, c->buf_ds_m_outer, c->buf_ds_bvec,
                    c->buf_ds_kv_k, c->buf_ds_kv_v
                ];
                for (id<MTLAllocation> b in ds_bufs) [res4 addAllocation:b];
                [res4 commit];
            }
        }

        // Live certify BOTH linear & tree persistent Markov PSOs!
        c->ds_markov_gmax_lin = ds_certify_markov_pso(c, c->pso_ds_mk_pers_lin);
        c->ds_markov_default_lin = (c->ds_markov_gmax_lin > 24) ? ((c->ds_markov_gmax_lin * 92) / 100) : c->ds_markov_gmax_lin;
        if (c->ds_markov_default_lin < 16) c->ds_markov_default_lin = c->ds_markov_gmax_lin;

        c->ds_markov_gmax = ds_certify_markov_pso(c, c->pso_ds_mk_pers);
        c->ds_markov_default_grid = (c->ds_markov_gmax > 24) ? ((c->ds_markov_gmax * 92) / 100) : c->ds_markov_gmax;
        if (c->ds_markov_default_grid < 16) c->ds_markov_default_grid = c->ds_markov_gmax;
        ((InkDraftDesc*)[c->buf_ds_dd contents])->markov_grid = c->ds_markov_default_lin;
        c->has_dspark = 1;

        size_t tot_bytes = nvfp4_w_len + nvfp4_s_len + bf16_u16_len * 2u + sizeof(InkDraftScratchC)
                         + m_w_bytes + m_s_bytes + m_o_bytes * 2u + kv_bytes * 2u;
        fprintf(stderr, "inkling_bridge: DSpark PSO maxTG | nvfp4_gemm=%lu unembed_q4=%lu mk_m_fp4=%lu mk_pers_lin=%lu(G_max=%u def=%u) mk_pers_tree=%lu(G_max=%u def=%u) | fold=%.1f ms | mem=%.1f MB\n",
                (unsigned long)[c->pso_ds_nvfp4_gemm maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_ds_unembed_q4 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_ds_mk_m_fp4 maxTotalThreadsPerThreadgroup],
                (unsigned long)[c->pso_ds_mk_pers_lin maxTotalThreadsPerThreadgroup],
                c->ds_markov_gmax_lin, c->ds_markov_default_lin,
                (unsigned long)[c->pso_ds_mk_pers maxTotalThreadsPerThreadgroup],
                c->ds_markov_gmax, c->ds_markov_default_grid, fold_ms,
                (double)tot_bytes / (1024.0 * 1024.0));

        if (info_out) {
            info_out->markov_max_tg         = (uint32_t)[c->pso_ds_mk_pers_lin maxTotalThreadsPerThreadgroup];
            info_out->markov_certified_gmax = c->ds_markov_gmax_lin;
            info_out->markov_default_grid   = c->ds_markov_default_lin;
            info_out->fold_ms               = fold_ms;
            info_out->total_mb              = (double)tot_bytes / (1024.0 * 1024.0);
        }
        return 0;
    }
}

static void ds_encode_stages03_m3(id<MTLComputeCommandEncoder> enc, InkCtxObj* c, const InkDraftArgs* args) {
    ds_bind_m3(enc, c);
    if (args->n_valid > 0) {
        uint32_t nv = (uint32_t)args->n_valid;
        [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
        [enc setComputePipelineState:c->pso_ds_ctx_fuse];
        [enc dispatchThreadgroups:MTLSizeMake(nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
        for (uint32_t ly = 0; ly < 3; ly++) {
            [enc setBuffer:c->buf_ds_args offset:(size_t)(1u + ly) * sizeof(InkDraftArgs) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
        [enc setComputePipelineState:c->pso_ds_kv_commit];
        [enc dispatchThreadgroups:MTLSizeMake(nv * 3u * INK_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (!args->do_draft) return;

    [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
    [enc setComputePipelineState:c->pso_ds_init_slots];
    [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for (uint32_t ly = 0; ly < 3; ly++) {
        size_t o_qkv  = (size_t)(4u + ly * 4u + 0u) * sizeof(InkDraftArgs);
        size_t o_o    = (size_t)(4u + ly * 4u + 1u) * sizeof(InkDraftArgs);
        size_t o_gu   = (size_t)(4u + ly * 4u + 2u) * sizeof(InkDraftArgs);
        size_t o_down = (size_t)(4u + ly * 4u + 3u) * sizeof(InkDraftArgs);

        [enc setBuffer:c->buf_ds_args offset:o_qkv atIndex:4];
        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
        [enc dispatchThreadgroups:MTLSizeMake(80u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_ds_qk_rope];
        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB * (INK_H + INK_HKV), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_ds_attn];
        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB * INK_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setBuffer:c->buf_ds_args offset:o_o atIndex:4];
        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
        [enc dispatchThreadgroups:MTLSizeMake(36u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_ds_resid_norm];
        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setBuffer:c->buf_ds_args offset:o_gu atIndex:4];
        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
        [enc dispatchThreadgroups:MTLSizeMake(288u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setBuffer:c->buf_ds_args offset:o_down atIndex:4];
        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
        [enc dispatchThreadgroups:MTLSizeMake(36u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:c->pso_ds_resid_norm];
        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    uint32_t nd = (args->ndraft < 1) ? 1u : ((args->ndraft > 7) ? 7u : (uint32_t)args->ndraft);
    [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
    [enc setComputePipelineState:c->pso_ds_stage3_prep];
    [enc dispatchThreadgroups:MTLSizeMake(nd + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:c->pso_ds_rnn_hf];
    [enc dispatchThreadgroups:MTLSizeMake(12u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:(c->has_2stage ? c->pso_ds_unembed_q4 : c->pso_ds_unembed_bf16)];
    [enc dispatchThreadgroups:MTLSizeMake(360u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void ds_encode_markov_m3(id<MTLComputeCommandEncoder> enc, InkCtxObj* c, uint32_t nd, uint32_t mk_grid, uint32_t markov_tier, int tree_mode) {
    if (markov_tier == 3u) {
        [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
        [enc setComputePipelineState:(tree_mode ? c->pso_ds_mk_pers : c->pso_ds_mk_pers_lin)];
        [enc dispatchThreadgroups:MTLSizeMake(mk_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        for (uint32_t s = 0; s < nd; s++) {
            size_t off = (size_t)(16u + s) * sizeof(InkDraftArgs);
            [enc setBuffer:c->buf_ds_args offset:off atIndex:4];
            [enc setComputePipelineState:c->pso_ds_mk_sw];
            [enc dispatchThreadgroups:MTLSizeMake(96u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_ds_mk_gate];
            [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_ds_mk_m_fp4];
            [enc dispatchThreadgroups:MTLSizeMake(mk_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:c->pso_ds_mk_reduce];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
}

static void ds_copy_out(InkCtxObj* c, InkDraftOut* out) {
    InkDraftScratchC* sc = (InkDraftScratchC*)[c->buf_ds_sc contents];
    out->n_a = sc->out.n_a;
    out->has_b = sc->out.has_b;
    out->n_b = sc->out.n_b;
    memcpy(out->tok_a, sc->out.tok_a, sizeof(out->tok_a));
    memcpy(out->prob_a, sc->out.prob_a, sizeof(out->prob_a));
    memcpy(out->tok_a_alt, sc->out.tok_a_alt, sizeof(out->tok_a_alt));
    memcpy(out->prob_a_alt, sc->out.prob_a_alt, sizeof(out->prob_a_alt));
    memcpy(out->tok_b, sc->out.tok_b, sizeof(out->tok_b));
    memcpy(out->prob_b, sc->out.prob_b, sizeof(out->prob_b));
    out->timed_out = sc->timed_out;
}

InkDraftOut ink_dspark_run(
    InkCtx* ctx, const InkDraftArgs* args, uint32_t markov_tier, uint32_t markov_grid_override
) {
    InkDraftOut out;
    memset(&out, 0, sizeof(out));
    if (!ctx || !args) return out;
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        if (!c->has_dspark) return out;

        uint32_t nd = (args->ndraft < 1) ? 1u : ((args->ndraft > 7) ? 7u : (uint32_t)args->ndraft);
        int is_tree = (args->tree_mode != 0);
        uint32_t def_t3 = is_tree ? c->ds_markov_default_grid : c->ds_markov_default_lin;
        uint32_t max_t3 = is_tree ? c->ds_markov_gmax : c->ds_markov_gmax_lin;
        uint32_t mk_grid = (markov_grid_override > 0)
            ? markov_grid_override
            : ((markov_tier == 3u) ? def_t3 : 240u);
        if (markov_tier == 3u && mk_grid > max_t3) mk_grid = max_t3;
        if (mk_grid > 512u) mk_grid = 512u;

        ds_populate_args(c, args, mk_grid);
        InkDraftScratchC* sc = (InkDraftScratchC*)[c->buf_ds_sc contents];
        sc->bar_count = 0;
        sc->timed_out = 0;

        if (c->has_metal4 && (markov_tier == 1u || markov_tier == 3u)) {
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue> q4 = c->q4; id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer> cmd4 = c->cmd4; id<MTL4ArgumentTable> arg4 = c->arg4;
                [alloc4 reset];
                double t0 = ink_now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];

                uint64_t da_base = [c->buf_ds_args gpuAddress];
                [arg4 setAddress:[c->buf_W0 gpuAddress] atIndex:0];
                [arg4 setAddress:[c->buf_W1 gpuAddress] atIndex:1];
                [arg4 setAddress:[c->buf_md gpuAddress] atIndex:2];
                [arg4 setAddress:[c->buf_ds_dd gpuAddress] atIndex:3];
                [arg4 setAddress:da_base atIndex:4];
                [arg4 setAddress:[c->buf_ds_w gpuAddress] atIndex:5];
                [arg4 setAddress:[c->buf_ds_s gpuAddress] atIndex:6];
                [arg4 setAddress:[c->buf_ds_bf16 gpuAddress] atIndex:7];
                [arg4 setAddress:[c->buf_ds_sc gpuAddress] atIndex:8];
                [arg4 setAddress:([c->buf_sc gpuAddress] + offsetof(InkScratchC, aux_taps)) atIndex:9];
                [arg4 setAddress:[c->buf_ds_m_w gpuAddress] atIndex:10];
                [arg4 setAddress:[c->buf_ds_m_s gpuAddress] atIndex:11];
                [arg4 setAddress:[c->buf_ds_m_outer gpuAddress] atIndex:12];
                [arg4 setAddress:[c->buf_ds_bvec gpuAddress] atIndex:13];
                [arg4 setAddress:[c->buf_head_q4 gpuAddress] atIndex:14];
                [arg4 setAddress:[c->buf_head_scales gpuAddress] atIndex:15];
                [arg4 setAddress:[c->buf_ds_kv_k gpuAddress] atIndex:16];
                [arg4 setAddress:[c->buf_ds_kv_v gpuAddress] atIndex:17];
                [enc setArgumentTable:arg4];

                if (args->n_valid > 0) {
                    uint32_t nv = (uint32_t)args->n_valid;
                    [enc setComputePipelineState:c->pso_ds_ctx_fuse];
                    [enc dispatchThreadgroups:MTLSizeMake(nv * 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
                    for (uint32_t ly = 0; ly < 3; ly++) {
                        [arg4 setAddress:(da_base + (uint64_t)(1u + ly) * sizeof(InkDraftArgs)) atIndex:4];
                        [enc setArgumentTable:arg4];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [arg4 setAddress:da_base atIndex:4];
                    [enc setArgumentTable:arg4];
                    [enc setComputePipelineState:c->pso_ds_kv_commit];
                    [enc dispatchThreadgroups:MTLSizeMake(nv * 3u * INK_HKV, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }

                if (args->do_draft) {
                    [enc setComputePipelineState:c->pso_ds_init_slots];
                    [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    for (uint32_t ly = 0; ly < 3; ly++) {
                        uint64_t o_qkv  = da_base + (uint64_t)(4u + ly * 4u + 0u) * sizeof(InkDraftArgs);
                        uint64_t o_o    = da_base + (uint64_t)(4u + ly * 4u + 1u) * sizeof(InkDraftArgs);
                        uint64_t o_gu   = da_base + (uint64_t)(4u + ly * 4u + 2u) * sizeof(InkDraftArgs);
                        uint64_t o_down = da_base + (uint64_t)(4u + ly * 4u + 3u) * sizeof(InkDraftArgs);

                        [arg4 setAddress:o_qkv atIndex:4]; [enc setArgumentTable:arg4];
                        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
                        [enc dispatchThreadgroups:MTLSizeMake(80u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_ds_qk_rope];
                        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB * (INK_H + INK_HKV), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_ds_attn];
                        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB * INK_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [arg4 setAddress:o_o atIndex:4]; [enc setArgumentTable:arg4];
                        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
                        [enc dispatchThreadgroups:MTLSizeMake(36u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_ds_resid_norm];
                        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [arg4 setAddress:o_gu atIndex:4]; [enc setArgumentTable:arg4];
                        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
                        [enc dispatchThreadgroups:MTLSizeMake(288u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [arg4 setAddress:o_down atIndex:4]; [enc setArgumentTable:arg4];
                        [enc setComputePipelineState:c->pso_ds_nvfp4_gemm];
                        [enc dispatchThreadgroups:MTLSizeMake(36u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                        [enc setComputePipelineState:c->pso_ds_resid_norm];
                        [enc dispatchThreadgroups:MTLSizeMake(INK_DS_DB, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    }

                    [arg4 setAddress:da_base atIndex:4]; [enc setArgumentTable:arg4];
                    [enc setComputePipelineState:c->pso_ds_stage3_prep];
                    [enc dispatchThreadgroups:MTLSizeMake(nd + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_ds_rnn_hf];
                    [enc dispatchThreadgroups:MTLSizeMake(12u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:(c->has_2stage ? c->pso_ds_unembed_q4 : c->pso_ds_unembed_bf16)];
                    [enc dispatchThreadgroups:MTLSizeMake(360u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    if (markov_tier == 3u) {
                        [enc setComputePipelineState:(is_tree ? c->pso_ds_mk_pers : c->pso_ds_mk_pers_lin)];
                        [enc dispatchThreadgroups:MTLSizeMake(mk_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        for (uint32_t s = 0; s < nd; s++) {
                            [arg4 setAddress:(da_base + (uint64_t)(16u + s) * sizeof(InkDraftArgs)) atIndex:4];
                            [enc setArgumentTable:arg4];
                            [enc setComputePipelineState:c->pso_ds_mk_sw];
                            [enc dispatchThreadgroups:MTLSizeMake(96u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                            [enc setComputePipelineState:c->pso_ds_mk_gate];
                            [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                            [enc setComputePipelineState:c->pso_ds_mk_m_fp4];
                            [enc dispatchThreadgroups:MTLSizeMake(mk_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                            [enc setComputePipelineState:c->pso_ds_mk_reduce];
                            [enc dispatchThreadgroups:MTLSizeMake(1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                        }
                    }
                }
                [enc endEncoding];
                [cmd4 endCommandBuffer];

                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                __block double gpu_dur = 0.0;
                MTL4CommitOptions* copts = [MTL4CommitOptions new];
                [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    gpu_dur = ([fb GPUEndTime] - [fb GPUStartTime]) * 1000.0;
                    dispatch_semaphore_signal(sem);
                }];
                id<MTL4CommandBuffer> arr[1] = { cmd4 };
                [q4 commit:arr count:1 options:copts];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                out.wall_ms = ink_now_ms() - t0;
                out.gpu_ms = gpu_dur;
            }
        } else {
            double t0 = ink_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            ds_encode_stages03_m3(enc, c, args);
            if (args->do_draft) {
                ds_encode_markov_m3(enc, c, nd, mk_grid, markov_tier, is_tree);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            out.wall_ms = ink_now_ms() - t0;
            out.gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }

        if (args->do_draft) ds_copy_out(c, &out);
    }
    return out;
}

static int cmp_double_asc(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void ds_reset_markov_sync(InkCtxObj* c) {
    id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:c->pso_ds_reset_mk];
    [enc setBuffer:c->buf_ds_args offset:0 atIndex:4];
    [enc setBuffer:c->buf_ds_sc   offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void ds_bench_stage4_tier(
    InkCtxObj* c, const InkDraftArgs* args, uint32_t tier, uint32_t mk_grid, uint32_t iters,
    double* wall_med_out, double* gpu_med_out, InkDraftOut* last_out
) {
    uint32_t nd = (args->ndraft < 1) ? 1u : ((args->ndraft > 7) ? 7u : (uint32_t)args->ndraft);
    ds_populate_args(c, args, mk_grid);
    if (iters > 64) iters = 64;
    double walls[64], gpus[64];

    for (uint32_t it = 0; it < iters + 2u; it++) {
        ds_reset_markov_sync(c);
        double wms = 0.0, gms = 0.0;
        if (tier == 1u && c->has_metal4) {
            if (@available(macOS 26.0, *)) {
                id<MTL4CommandQueue> q4 = c->q4; id<MTL4CommandAllocator> alloc4 = c->alloc4;
                id<MTL4CommandBuffer> cmd4 = c->cmd4; id<MTL4ArgumentTable> arg4 = c->arg4;
                [alloc4 reset];
                double t0 = ink_now_ms();
                [cmd4 beginCommandBufferWithAllocator:alloc4];
                [cmd4 useResidencySet:c->res4];
                id<MTL4ComputeCommandEncoder> enc = [cmd4 computeCommandEncoder];
                uint64_t da_base = [c->buf_ds_args gpuAddress];
                [arg4 setAddress:[c->buf_ds_dd gpuAddress] atIndex:3];
                [arg4 setAddress:[c->buf_ds_bf16 gpuAddress] atIndex:7];
                [arg4 setAddress:[c->buf_ds_sc gpuAddress] atIndex:8];
                [arg4 setAddress:[c->buf_ds_m_w gpuAddress] atIndex:10];
                [arg4 setAddress:[c->buf_ds_m_s gpuAddress] atIndex:11];
                [arg4 setAddress:[c->buf_ds_m_outer gpuAddress] atIndex:12];
                [arg4 setAddress:[c->buf_ds_bvec gpuAddress] atIndex:13];
                for (uint32_t s = 0; s < nd; s++) {
                    [arg4 setAddress:(da_base + (uint64_t)(16u + s) * sizeof(InkDraftArgs)) atIndex:4];
                    [enc setArgumentTable:arg4];
                    [enc setComputePipelineState:c->pso_ds_mk_sw];
                    [enc dispatchThreadgroups:MTLSizeMake(96u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_ds_mk_gate];
                    [enc dispatchThreadgroups:MTLSizeMake(2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_ds_mk_m_fp4];
                    [enc dispatchThreadgroups:MTLSizeMake(mk_grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];

                    [enc setComputePipelineState:c->pso_ds_mk_reduce];
                    [enc dispatchThreadgroups:MTLSizeMake(1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [enc endEncoding];
                [cmd4 endCommandBuffer];
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                __block double gd = 0.0;
                MTL4CommitOptions* copts = [MTL4CommitOptions new];
                [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    gd = ([fb GPUEndTime] - [fb GPUStartTime]) * 1000.0;
                    dispatch_semaphore_signal(sem);
                }];
                id<MTL4CommandBuffer> arr[1] = { cmd4 };
                [q4 commit:arr count:1 options:copts];
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                wms = ink_now_ms() - t0;
                gms = gd;
            }
        } else {
            double t0 = ink_now_ms();
            id<MTLCommandBuffer> cb = [c->q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
            ds_bind_m3(enc, c);
            ds_encode_markov_m3(enc, c, nd, mk_grid, tier, args->tree_mode != 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            wms = ink_now_ms() - t0;
            gms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        if (it >= 2u) {
            walls[it - 2u] = wms;
            gpus[it - 2u] = gms;
        }
    }
    qsort(walls, iters, sizeof(double), cmp_double_asc);
    qsort(gpus, iters, sizeof(double), cmp_double_asc);
    *wall_med_out = walls[iters / 2u];
    *gpu_med_out = gpus[iters / 2u];
    ds_copy_out(c, last_out);
}

InkDraftBenchOut ink_dspark_bench_markov(
    InkCtx* ctx, const InkDraftArgs* args, uint32_t iters, uint32_t t3_grid_override
) {
    InkDraftBenchOut res;
    memset(&res, 0, sizeof(res));
    if (!ctx || !args) return res;
    @autoreleasepool {
        InkCtxObj* c = (__bridge InkCtxObj*)ctx;
        if (!c->has_dspark) return res;
        if (iters < 3) iters = 3;
        if (iters > 31) iters = 31;

        int is_tree = (args->tree_mode != 0);
        uint32_t def_t3 = is_tree ? c->ds_markov_default_grid : c->ds_markov_default_lin;
        uint32_t max_t3 = is_tree ? c->ds_markov_gmax : c->ds_markov_gmax_lin;
        uint32_t t3_g = (t3_grid_override > 0) ? t3_grid_override : def_t3;
        if (t3_g > max_t3) t3_g = max_t3;
        res.t3_grid = t3_g;

        // First run Stages 0..4 once to populate C, base, frnn & measure full draft latency!
        InkDraftArgs full_a = *args;
        full_a.do_draft = 1;
        InkDraftOut full_out = ink_dspark_run(ctx, &full_a, 3u, t3_g);
        // Re-time full draft cleanly (warm SLC, n_valid=0)
        InkDraftArgs warm_a = full_a;
        warm_a.n_valid = 0;
        InkDraftOut warm_out = ink_dspark_run(ctx, &warm_a, 3u, t3_g);
        res.full_draft_wall_ms = warm_out.wall_ms;
        res.full_draft_gpu_ms  = warm_out.gpu_ms;
        (void)full_out;

        // Now isolate Stage 4 (29.6 MB SLC-resident 7-step M_fp4 Markov rollout) across ALL 3 tiers!
        InkDraftOut o_t1a, o_t1a_m, o_t1b, o_t3;
        memset(&o_t1a, 0, sizeof(o_t1a));
        memset(&o_t1a_m, 0, sizeof(o_t1a_m));
        memset(&o_t1b, 0, sizeof(o_t1b));
        memset(&o_t3, 0, sizeof(o_t3));

        double dummy_w = 0.0;
        ds_bench_stage4_tier(c, &warm_a, 0u, 240u, iters, &res.t1a_wall_ms, &res.t1a_gpu_ms, &o_t1a);
        ds_bench_stage4_tier(c, &warm_a, 0u, t3_g, iters, &dummy_w, &res.t1a_matched_gpu_ms, &o_t1a_m);
        ds_bench_stage4_tier(c, &warm_a, 1u, 240u, iters, &res.t1b_wall_ms, &res.t1b_gpu_ms, &o_t1b);
        ds_bench_stage4_tier(c, &warm_a, 3u, t3_g, iters, &res.t3_wall_ms, &res.t3_gpu_ms, &o_t3);

        uint32_t d1b = 0, d3 = 0;
        if (o_t1b.n_a != o_t1a.n_a || o_t1b.has_b != o_t1a.has_b) d1b++;
        if (o_t3.n_a  != o_t1a.n_a || o_t3.has_b  != o_t1a.has_b) d3++;
        for (int i = 0; i < o_t1a.n_a && i < 7; i++) {
            if (o_t1b.tok_a[i] != o_t1a.tok_a[i]) d1b++;
            if (o_t3.tok_a[i]  != o_t1a.tok_a[i]) d3++;
        }
        res.diffs_t1b = d1b;
        res.diffs_t3 = d3;
        res.t3_timed_out = o_t3.timed_out;
        res.n_a = o_t1a.n_a;
        memcpy(res.tok_a, o_t1a.tok_a, sizeof(res.tok_a));
        memcpy(res.prob_a, o_t1a.prob_a, sizeof(res.prob_a));
    }
    return res;
}
