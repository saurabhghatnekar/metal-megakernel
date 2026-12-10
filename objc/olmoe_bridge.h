#ifndef OLMOE_BRIDGE_H
#define OLMOE_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OlmoeCtx OlmoeCtx;

#define OM_LAYERS  16
#define OM_EXPERTS 64

typedef struct {
    uint64_t input_ln;
    uint64_t q_proj;
    uint64_t k_proj;
    uint64_t v_proj;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t o_proj;
    uint64_t post_ln;
    uint64_t router_w;
    uint64_t _pad;
    uint64_t exp_gate[OM_EXPERTS];
    uint64_t exp_up[OM_EXPERTS];
    uint64_t exp_down[OM_EXPERTS];
} OlmoeLayerDesc;

typedef struct {
    uint64_t embed_tokens;
    uint64_t final_norm;
    uint64_t lm_head;
    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t dump_logits;
    uint32_t bf16_round;
    uint32_t _pad0;
    OlmoeLayerDesc layers[OM_LAYERS];
} OlmoeModelDesc;

typedef struct {
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t timed_out;
    int32_t  cmd_status;
    double   wall_ms;
    double   gpu_ms;
} OlmoeStepOut;

typedef struct {
    char     device_name[128];
    uint32_t has_metal4;
    uint32_t pers_max_tg;
    uint32_t pers_static_tg_mem;
    uint32_t certified_gmax;
    uint32_t default_grid;
} OlmoeInfo;

typedef struct {
    double embed_ms;
    double qkv_ms;
    double qknorm_ms;
    double attn_ms;
    double oproj_ms;
    double router_ms;
    double moe_gu_ms;
    double moe_down_ms;
    double lm_head_ms;
    double total_ms;
} OlmoePhaseProfile;

OlmoeCtx* olmoe_init(
    const char* shader_src,
    void* shard0_ptr, size_t shard0_len,
    void* shard1_ptr, size_t shard1_len,
    void* shard2_ptr, size_t shard2_len,
    const OlmoeModelDesc* desc,
    uint32_t max_ctx,
    OlmoeInfo* out_info
);

void olmoe_destroy(OlmoeCtx* ctx);

// tier:
//   0 = Tier 1a: Metal 3 Single-Encoder + memoryBarrier
//   1 = Tier 1b: Metal 4 MTL4ComputeCommandEncoder + barrierAfterEncoderStages
//   2 = Tier 2b: Dynamic GPU-Driven ICB (100% GPU-encoded 16-layer sparse MoE!)
//   3 = Tier 3 : Occupancy-Certified Single-Launch Persistent Megakernel
OlmoeStepOut olmoe_step(
    OlmoeCtx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t dump_logits
);

// VSync-bounded double-buffered chained persistent execution (2 toks/CB, 0 host sync!)
OlmoeStepOut olmoe_persistent_chain(
    OlmoeCtx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
);

// VSync-bounded double-buffered chained Metal 3/4 execution (unconstrained grid!)
OlmoeStepOut olmoe_m3_chain(
    OlmoeCtx* ctx,
    uint32_t tier,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
);

OlmoePhaseProfile olmoe_profile_step(
    OlmoeCtx* ctx,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size
);

void olmoe_copy_logits(OlmoeCtx* ctx, float* dst, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif // OLMOE_BRIDGE_H
