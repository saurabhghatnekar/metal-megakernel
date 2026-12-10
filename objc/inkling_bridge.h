#ifndef INKLING_BRIDGE_H
#define INKLING_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INK_NL    24
#define INK_NVIS  48
#define INK_D     2304
#define INK_H     24
#define INK_HKV   8
#define INK_DH    128
#define INK_DR    16
#define INK_EXT   1024
#define INK_NE    128
#define INK_TOPK  8
#define INK_I2    1152
#define INK_V0    200058
#define INK_MAX_T 8
#define INK_CR    32

// DSpark MTP Drafter constants
#define INK_DS_DB    8
#define INK_DS_DQ    3072
#define INK_DS_DKV   1024
#define INK_DS_DI    9216
#define INK_DS_MR    256
#define INK_DS_RING  2048

// Bit 63 of any weight offset selects buf_W1 vs buf_W0 (working around M2 Max's 18.72 GiB maxBufferLength!).
#define INK_W1_TAG (1ULL << 63)

typedef struct {
    // Raw BF16 attention projections (tagged byte offsets into W0/W1)
    uint64_t wq;
    uint64_t wr;
    uint64_t gate;
    uint64_t sink;
    uint64_t wk;
    uint64_t wv;
    uint64_t k_sconv_proj; // global only (else 0)
    uint64_t v_sconv_proj; // global only (else 0)
    uint64_t wo;

    // Optional packed FP16-SWAR Lossless W12 offsets (in u32 elements into buf_w12 / buf_w12_rp)
    uint64_t wq_w12_u32;
    uint64_t wr_w12_u32;
    uint64_t gate_w12_u32;
    uint64_t wk_w12_u32;
    uint64_t wv_w12_u32;
    uint64_t wo_w12_u32;
    uint64_t wq_rp_u32;
    uint64_t wr_rp_u32;
    uint64_t gate_rp_u32;
    uint64_t wk_rp_u32;
    uint64_t wv_rp_u32;
    uint64_t wo_rp_u32;

    // Small attention tensors & norms (BF16 tagged byte offsets)
    uint64_t q_scale;
    uint64_t r_scale;
    uint64_t rel_proj;
    uint64_t k_sconv_w;
    uint64_t v_sconv_w;
    uint64_t attn_sconv_w;
    uint64_t mlp_sconv_w;
    uint64_t attn_norm[3]; // local: all 3 identical; global: q, k, v
    uint64_t mlp_norm;

    // Pre-scaled (1/48) FP32 AttnRes & MSGZ queries (element offsets into buf_f32_consts)
    uint64_t attn_q_f32;   // [1 or 3, D], 0 for layer 0
    uint64_t mlp_q_f32;    // [D]
    uint64_t msg_q_f32[4]; // [D] for layers 6..17 (0..3 = attn, k, v, mlp)

    // Loop controllers (layers 6..17 only, BF16 tagged byte offsets)
    uint64_t ctl_down[4];   // [64, 4608] row-major BF16 (cols 0..2303 = down_lo, 2304..4607 = down_hi)
    uint64_t ctl_gain[4];   // [2304, 64] row-major BF16
    uint64_t ctl_forget[4]; // [2304, 64] row-major BF16

    // MoE router & native zero-copy experts (tagged byte offsets into W0/W1)
    uint64_t router_w;     // [128, 2304] BF16
    uint64_t router_b;     // [128] FP32
    uint64_t w13_w;        // [128, 2304, 1152] U8 (NVFP4) or [128, 2304, 2304] U8 (MXFP8)
    uint64_t w13_s;        // [128, 2304, 144]  U8 (NVFP4) or [128, 2304, 72]   U8 (MXFP8)
    uint64_t w2_w;         // [128, 2304, 576]  U8 (NVFP4) or [128, 2304, 1152] U8 (MXFP8)
    uint64_t w2_s;         // [128, 2304, 72]   U8 (NVFP4) or [128, 2304, 36]   U8 (MXFP8)

    // Precomputed NVFP4 per-expert outer scales amax[e] / den (element offset into buf_f32_consts)
    uint64_t w13_outer_f32; // [128]
    uint64_t w2_outer_f32;  // [128]

    uint32_t is_global;
    uint32_t is_fp8;
    uint32_t _pad[2];
} InkLayerDesc;

typedef struct {
    uint32_t layer;
    uint32_t pass;
    uint32_t is_global;
    uint32_t is_first;
    uint32_t kv_idx;       // 0..39 for local, 0..7 for global
    uint32_t bank_base;    // 2 for pass 1, 4 for pass 2
    int32_t  tap_idx;      // 0, 1, 2 at visits 5, 23, 41; else -1
    uint32_t next_layer;
    uint32_t next_looped;
    uint32_t next_global;
    uint32_t next_restart; // 1 at visits 17 and 29
    uint32_t _pad;
} InkVisitMeta;

typedef struct {
    uint64_t embed;
    uint64_t embed_norm;
    uint64_t final_norm;
    uint64_t unembed;
    uint64_t output_q_f32;

    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t use_w12;
    uint32_t head_mode;   // 0 = skip, 1 = full BF16, 2 = certified 2-stage INT4+BF16
    uint32_t act_quant;   // 1 = exact Blackwell fouroversix_mae/mxfp8 act quant; 0 = raw bf16 act
    uint32_t stack_bf16;  // 1 = round stack[nb] to bf16 (matches inkling_ref.py); 0 = keep fp32
    uint32_t write_logits;

    InkLayerDesc layers[INK_NL];
    InkVisitMeta visits[INK_NVIS];
} InkModelDesc;

typedef struct {
    int32_t  pos;
    int32_t  tok;
    int32_t  kv_slot;
    int32_t  lag1;
    int32_t  lag2;
    int32_t  lag3;
    uint32_t anc_mask;
    int32_t  ctx_before;
    float    temp;
    uint32_t seed;
    uint32_t _pad[2];
} InkStepRow;

typedef struct {
    InkStepRow rows[INK_MAX_T];
    uint32_t T;
    uint32_t visit_idx;    // used by standalone per-visit kernels
    uint32_t grid_size;
    uint32_t use_w12;
    uint32_t head_mode;
    uint32_t write_logits;
    uint32_t stage_sub;    // helper sub-index (e.g., 0=attn blend, 1=mlp blend)
    uint32_t max_visits;   // 0 = all 48 visits, >0 = fast live G_max certification limit
} InkStepArgs;

typedef struct {
    int32_t  out_greedy[INK_MAX_T];
    int32_t  out_sample[INK_MAX_T];
    double   wall_ms;
    double   gpu_ms;
    uint32_t timed_out;
    uint32_t surv_count;
    int32_t  cmd_status;
    uint32_t _pad;
} InkStepOut;

typedef struct {
    uint32_t certified_gmax;
    uint32_t default_grid;
    uint32_t body_max_tg;
    uint32_t has_metal4;
    double   max_buf_gib;
    double   rec_ws_gib;
} InkInitInfo;

typedef struct {
    double embed_ms;
    double msgz_ms;
    double blend_ms;
    double qkvr_ms;
    double attn_prep_ms;
    double attn_core_ms;
    double oproj_ms;
    double mlp_res_ms;
    double router_ms;
    double moe_w13_ms;
    double moe_q4a_ms;
    double moe_w2_ms;
    double post_moe_ms;
    double head_ms;
    double total_ms;
} InkPhaseProfile;

typedef struct InkCtxOpaque InkCtx;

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
);

void ink_destroy(InkCtx* ctx);
void ink_reset_state(InkCtx* ctx);

// tier: 0 = T1a (Metal 3 Single-Enc), 1 = T1b (Metal 4 Unified Enc),
//       2 = T2b (GPU-Driven Dynamic ICB MoE), 3 = T3-Hybrid (Persistent 48-Visit Body + Head)
InkStepOut ink_step(
    InkCtx* ctx,
    uint32_t tier,
    const InkStepRow* rows,
    uint32_t T,
    uint32_t grid_size,
    uint32_t use_w12,
    uint32_t head_mode,
    uint32_t act_quant,
    uint32_t stack_bf16,
    float* out_logits_opt // if non-null, writes [T * INK_V0] softcapped logits
);

// Detailed per-phase GPU timing breakdown (runs 1 step under Metal 3 multi-encoder timestamps)
InkPhaseProfile ink_profile_step(
    InkCtx* ctx,
    const InkStepRow* rows,
    uint32_t T,
    uint32_t grid_size,
    uint32_t use_w12,
    uint32_t head_mode,
    uint32_t act_quant,
    uint32_t stack_bf16
);

// =================================================================================================
// SLC-RESIDENT NVFP4 DSPARK MTP DRAFTER + TREE COMPACTOR API
// =================================================================================================

typedef struct {
    uint64_t w_off;   // byte offset into buf_ds_w
    uint64_t s_off;   // byte offset into buf_ds_s
    float    outer;   // amax / 2688.0f
    uint32_t rows;
    uint32_t cols;
    uint32_t _pad;
} InkDraftMatDesc;

typedef struct {
    float    alpha[16];     // bf16-rounded softmax(fuse_weight) [4 x 4]
    uint64_t ctx_norm_off;  // byte offsets into buf_ds_bf16 (all u16 BF16!)
    uint64_t kcn_off;
    uint64_t in_norm_off[3];
    uint64_t post_norm_off[3];
    uint64_t qn_off[3];
    uint64_t kn_off[3];
    uint64_t mask_embed_off;
    uint64_t norm_off;
    uint64_t rnn_b_off;
    uint64_t rnn_sw_off;    // [768, 512] row-major BF16
    uint64_t rnn_hf_off;    // [768, 4608] row-major BF16
    uint64_t w1_off;        // [INK_V0, 256] row-major BF16

    InkDraftMatDesc kvctx;  // [6144, 2304]
    InkDraftMatDesc qkv[3]; // [5120, 2304]
    InkDraftMatDesc o[3];   // [2304, 3072]
    InkDraftMatDesc gu[3];  // [18432, 2304] interleaved (gate[j], up[j])
    InkDraftMatDesc down[3];// [2304, 9216]

    uint32_t max_ctx;
    uint32_t markov_grid;
    uint32_t max_spin;
    uint32_t use_q4_unembed;
} InkDraftDesc;

typedef struct {
    int32_t  n_valid;
    int32_t  valid_rows[INK_MAX_T];
    int32_t  commit_pos0;
    int32_t  do_draft;
    int32_t  anchor;
    int32_t  l_pos;
    int32_t  ndraft;
    int32_t  tree_mode;
    float    tau_branch;
    float    tau_early;
    float    temp;
    uint32_t seed;
    uint32_t step_idx;     // used by standalone Markov kernels (or op_layer)
    uint32_t grid_size;    // active grid for Markov scan/persistent
    uint32_t max_steps;    // >0 overrides ndraft during live G_max certification
    uint32_t op_kind;      // 0=kvctx, 1=qkv, 2=o/post_attn_norm, 3=gu_silu, 4=down/post_mlp_norm
} InkDraftArgs;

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
    double   wall_ms;
    double   gpu_ms;
    uint32_t timed_out;
    uint32_t _pad;
} InkDraftOut;

typedef struct {
    uint32_t markov_max_tg;
    uint32_t markov_certified_gmax;
    uint32_t markov_default_grid;
    double   fold_ms;
    double   total_mb;
} InkDraftInitInfo;

typedef struct {
    double   t1a_wall_ms;
    double   t1a_gpu_ms;
    double   t1b_wall_ms;
    double   t1b_gpu_ms;
    double   t3_wall_ms;
    double   t3_gpu_ms;
    double   t1a_matched_gpu_ms;
    double   full_draft_wall_ms;
    double   full_draft_gpu_ms;
    uint32_t diffs_t1b;
    uint32_t diffs_t3;
    uint32_t t3_timed_out;
    uint32_t t3_grid;
    int32_t  n_a;
    int32_t  tok_a[7];
    float    prob_a[7];
} InkDraftBenchOut;

typedef struct {
    int32_t pos0;
    int32_t n_moves;
    int32_t srcs[7];
    int32_t dsts[7];
} InkCompactArgs;

int ink_init_dspark(
    InkCtx* ctx,
    const char* dspark_shader_src,
    const InkDraftDesc* dd,
    const uint8_t* nvfp4_w, size_t nvfp4_w_len,
    const uint8_t* nvfp4_s, size_t nvfp4_s_len,
    const uint16_t* bf16_blob, size_t bf16_u16_len,
    const uint16_t* how_t_bf16, // [256 * 2304]
    const uint16_t* hob_bf16,   // [2304]
    InkDraftInitInfo* info_out
);

// markov_tier: 0 = T1a (M3), 1 = T1b (M4), 3 = T3 (Persistent SLC Cooperative!)
InkDraftOut ink_dspark_run(
    InkCtx* ctx,
    const InkDraftArgs* args,
    uint32_t markov_tier,
    uint32_t markov_grid_override
);

// Benchmarks Stage 4 (29.6 MB SLC-resident 7-step M_fp4 Markov rollout) across T1a / T1b / T3!
// Assumes Stages 0..3 are run first with `args` (do_draft=1).
InkDraftBenchOut ink_dspark_bench_markov(
    InkCtx* ctx,
    const InkDraftArgs* args,
    uint32_t iters,
    uint32_t t3_grid_override
);

void ink_compact_tree(
    InkCtx* ctx,
    int32_t pos0,
    const int32_t* srcs,
    const int32_t* dsts,
    int32_t n_moves
);

#ifdef __cplusplus
}
#endif

#endif // INKLING_BRIDGE_H
