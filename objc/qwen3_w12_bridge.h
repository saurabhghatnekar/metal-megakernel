#ifndef QWEN3_W12_BRIDGE_H
#define QWEN3_W12_BRIDGE_H

#include <stdint.h>
#include <stddef.h>
#include "qwen3_bridge.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen3W12Ctx Qwen3W12Ctx;

typedef struct {
    uint64_t q_w12_u32;
    uint64_t k_w12_u32;
    uint64_t v_w12_u32;
    uint64_t o_w12_u32;
    uint64_t gate_w12_u32;
    uint64_t up_w12_u32;
    uint64_t down_w12_u32;
    uint64_t q_rp_u32;
    uint64_t k_rp_u32;
    uint64_t v_rp_u32;
    uint64_t o_rp_u32;
    uint64_t gate_rp_u32;
    uint64_t up_rp_u32;
    uint64_t down_rp_u32;
} Qwen3W12LayerOffsets;

typedef struct {
    uint64_t embed_tokens;
    uint64_t final_norm;
    uint64_t lm_head;
    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t bf16_round;
    uint32_t use_2stage_head;
    uint32_t _pad0;
    Qwen3LayerOffsets    bf16_layers[28];
    Qwen3W12LayerOffsets w12_layers[28];
} Qwen3W12ModelDesc;

typedef struct {
    uint32_t out_tok;
    float    out_max_logit;
    uint32_t timed_out;
    uint32_t surv_count;
    int32_t  cmd_status;
    double   wall_ms;
    double   gpu_ms;
} Qwen3W12StepOut;

typedef struct {
    double qkv_ms;
    double attn_ms;
    double oproj_ms;
    double mlp_gu_ms;
    double mlp_down_ms;
    double head_s1_ms;
    double head_s2_ms;
} Qwen3W12PhaseProfile;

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
);

void qwen3_w12_destroy(Qwen3W12Ctx* ctx);

// tier: 0 = T1a M3 Single-Enc, 1 = T1b M4 Single-Enc, 4 = T3 Persistent 1-tok
Qwen3W12StepOut qwen3_w12_step(
    Qwen3W12Ctx* ctx,
    uint32_t tier,
    uint32_t tok_id,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t use_2stage_head
);

Qwen3W12StepOut qwen3_w12_persistent_chain(
    Qwen3W12Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t use_2stage_head,
    uint32_t* out_toks
);

// Pipelined double-buffered Tier 1a M3 (G=240 unrestricted!) for apples-to-apples async Wall tok/s!
Qwen3W12StepOut qwen3_w12_m3_chain(
    Qwen3W12Ctx* ctx,
    uint32_t start_tok,
    uint32_t start_pos,
    uint32_t n_steps,
    uint32_t grid_size,
    uint32_t* out_toks
);

void qwen3_w12_profile_phases(
    Qwen3W12Ctx* ctx,
    uint32_t pos,
    uint32_t grid_size,
    uint32_t iters,
    Qwen3W12PhaseProfile* out_prof
);

#ifdef __cplusplus
}
#endif

#endif
