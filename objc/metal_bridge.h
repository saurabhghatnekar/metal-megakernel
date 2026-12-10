#ifndef METAL_BRIDGE_H
#define METAL_BRIDGE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalCtx MetalCtx;

typedef struct {
    char     device_name[128];
    uint64_t recommended_max_working_set;
    uint64_t max_threadgroup_mem;
    uint32_t max_threads_per_tg_low;
    uint32_t max_threads_per_tg_high;
    uint32_t simd_width;
    uint32_t has_metal4;
    uint32_t has_unified_memory;
    uint32_t static_tg_mem_low;
    uint32_t static_tg_mem_high;
} DeviceInfo;

typedef struct {
    uint32_t arrived_init;
    uint32_t max_concurrent;
    uint32_t timed_out;
    uint32_t completed_tgs;
    uint32_t coherence_errs;
    uint32_t total_spins;
    double   wall_ms;
    double   gpu_ms;
    int32_t  cmd_status; // 4 = MTLCommandBufferStatusCompleted, 5 = Error
} ProgressResult;

typedef struct {
    double   wall_ms;
    double   gpu_ms;
    float    checksum;
    float    first_val;
    uint32_t timed_out;
    int32_t  cmd_status;
} BenchResult;

MetalCtx* metal_init(const char* shader_src, DeviceInfo* out_info);
void      metal_destroy(MetalCtx* ctx);

// Probe A: Forward-progress, co-residency cliff, and coherence tests
// kernel_kind: 0=lowreg, 1=highreg, 2=coherence_plain_nofence, 3=coherence_plain_fence,
//              4=coherence_coherent_nofence, 5=coherence_coherent_fence
ProgressResult metal_run_progress_probe(
    MetalCtx* ctx,
    uint32_t kernel_kind,
    uint32_t grid_size,
    uint32_t tg_size,
    uint32_t tg_mem_bytes,
    uint32_t num_barriers,
    uint32_t max_spin,
    uint32_t work_iters
);

// Probe B: 5-Tier Dispatch & Sync Spectrum (identical synthetic GEMV stages)
// tier: 0 = Metal 3 Multi-Encoder
//       1 = Metal 3 Single-Encoder + memoryBarrier
//       2 = Metal 4 MTL4ComputeCommandEncoder + barrierAfterEncoderStages
//       3 = Static CPU-encoded ICB (executeCommandsInBuffer)
//       4 = Dynamic GPU-encoded ICB (k_encode_icb + executeCommandsInBuffer, zero CPU loop)
//       5 = Tier 3a Persistent Megakernel (global sense-reversing barrier)
//       6 = Tier 3b Persistent Megakernel (Event-Tensor monotonic counters)
int metal_prepare_stage_buffers(
    MetalCtx* ctx,
    uint32_t max_stages,
    uint32_t rows,
    uint32_t cols,
    uint32_t weight_stages
);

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
    float*   out_act_sample, // optional: copies first 64 floats of final activation for exactness check
    uint32_t sample_len
);

// Probe C: SLC loop residency bandwidth (multi-dispatch vs persistent)
BenchResult metal_run_slc_probe(
    MetalCtx* ctx,
    uint32_t persistent,
    uint64_t bytes,
    uint32_t num_loops,
    uint32_t grid_size,
    uint32_t tg_size,
    uint32_t max_spin
);

// Probe D: Background 120 Hz compositor load simulator on a separate MTLCommandQueue
void metal_compositor_start(MetalCtx* ctx, uint32_t frame_mb, uint32_t target_hz);
uint64_t metal_compositor_stop(MetalCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif
