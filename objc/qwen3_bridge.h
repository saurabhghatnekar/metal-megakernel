#ifndef QWEN3_BRIDGE_H
#define QWEN3_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen3Ctx Qwen3Ctx;

typedef struct {
    uint64_t input_ln;
    uint64_t q_proj;
    uint64_t k_proj;
    uint64_t v_proj;
    uint64_t q_norm;
    uint64_t k_norm;
    uint64_t o_proj;
    uint64_t post_ln;
    uint64_t gate_proj;
    uint64_t up_proj;
    uint64_t down_proj;
    uint64_t _pad;
} Qwen3LayerOffsets;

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
    Qwen3LayerOffsets layers[28];
} Qwen3ModelDesc;

typedef struct {
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t timed_out;
    int32_t  cmd_status;
    double   wall_ms;
    double   gpu_ms;
} Qwen3StepOut;

typedef struct {
    char     device_name[128];
    uint32_t has_metal4;
    uint32_t pers_max_tg;
    uint32_t pers_static_tg_mem;
    uint32_t certified_gmax;
    uint32_t default_grid;
} Qwen3Info;

Qwen3Ctx* qwen3_init(
    const char* shader_src,
    void* mmap_ptr,
    size_t mmap_len,
    const Qwen3ModelDesc* desc,
    uint32_t max_ctx,
    Qwen3Info* out_info
);

void qwen3_destroy(Qwen3Ctx* ctx);

// tier:
//   0 = Tier 1a: Metal 3 Single-Encoder + memoryBarrier
//   1 = Tier 1b: Metal 4 MTL4ComputeCommandEncoder + barrierAfterEncoderStages
//   2 = Tier 2a: Static Pre-Encoded ICB (1 command)
//   3 = Tier 2b: Dynamic GPU-Driven ICB (k_qwen3_encode_icb + executeCommandsInBuffer)
//   4 = Tier 3 : Occupancy-Certified Single-Launch Persistent Megakernel
Qwen3StepOut qwen3_step(
    Qwen3Ctx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t dump_logits
);

// Chained token-granular persistent dispatches in 1 command buffer (0 CPU sync, preemption-safe!)
Qwen3StepOut qwen3_persistent_chain(
    Qwen3Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
);

typedef struct {
    double embed_ms;
    double qkv_ms;
    double attn_ms;
    double oproj_ms;
    double mlp_gu_ms;
    double mlp_down_ms;
    double lm_head_ms;
    double argmax_ms;
} Qwen3PhaseProfile;

void qwen3_profile_phases(
    Qwen3Ctx* ctx,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t iters,
    Qwen3PhaseProfile* out_prof
);

void qwen3_copy_logits(Qwen3Ctx* ctx, float* dst, uint32_t n);

#ifdef __cplusplus
}
#endif

#endif
