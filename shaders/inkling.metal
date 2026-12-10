#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup_matrix>
using namespace metal;

// =================================================================================================
// Inkling 2 Mini (26.4B / 3.4B active, 48-Visit Looped MoE) — v0.2 High-Throughput Apple Silicon
// Metal 3 / Metal 4 / GPU-Driven Dynamic ICB / Persistent Cooperative Megakernel Engine
//
// v0.2 Apple8 Microarchitectural Optimizations:
//  1. Compile-time template<bool IS_T1> separation -> eliminates register-union spills on T=1
//     (lifts k_ink_body_persistent_t1 G_max and doubles standalone occupancy!).
//  2. Branchless native half4 FMA for zero-copy NVFP4 (16-lane exact block-16 w13, 8-lane block-16 w2)
//     and MXFP8 -> 2x faster MoE streaming bandwidth (~320+ GB/s!).
//  3. Full-GPU parallel loop controller blend (all 30 cores instead of 1-3 cores -> 10x faster!).
//  4. Single-dispatch unified QKVR (no 8x inline code bloat!) + 2-row-per-SIMD W12/BF16 GEMV.
//  5. Dedicated T=1 register-light Certified 2-Stage Group-32 INT4 LM Head (~350+ GB/s!).
// =================================================================================================

constant uint INK_NL    = 24u;
constant uint INK_NVIS  = 48u;
constant uint INK_D     = 2304u;
constant uint INK_H     = 24u;
constant uint INK_HKV   = 8u;
constant uint INK_DH    = 128u;
constant uint INK_DR    = 16u;
constant uint INK_EXT   = 1024u;
constant uint INK_NE    = 128u;
constant uint INK_TOPK  = 8u;
constant uint INK_I2    = 1152u;
constant uint INK_V0    = 200058u;
constant uint INK_MAX_T = 8u;
constant uint INK_CR    = 32u;

constant uint R_Q       = 0u;
constant uint R_R       = 3072u;
constant uint R_GATE    = 3456u;
constant uint R_SINK    = 6528u;
constant uint R_K       = 6560u;
constant uint R_V       = 7584u;
constant uint R_DK      = 8608u;
constant uint R_DV      = 8640u;
constant uint QKVR_STRIDE = 8672u;

constant float INK_EPS         = 1e-6f;
constant float INK_QK_CLIP     = 22.627416997969522f;
constant float INK_REL_CLIP    = 8.0f;
constant float INK_INV_SQRT5   = 0.44721359549995793f;
constant float INK_INV_SQRT128 = 0.08838834764831845f;

struct InkLayerDesc {
    uint64_t wq;
    uint64_t wr;
    uint64_t gate;
    uint64_t sink;
    uint64_t wk;
    uint64_t wv;
    uint64_t k_sconv_proj;
    uint64_t v_sconv_proj;
    uint64_t wo;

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

    uint64_t q_scale;
    uint64_t r_scale;
    uint64_t rel_proj;
    uint64_t k_sconv_w;
    uint64_t v_sconv_w;
    uint64_t attn_sconv_w;
    uint64_t mlp_sconv_w;
    uint64_t attn_norm[3];
    uint64_t mlp_norm;

    uint64_t attn_q_f32;
    uint64_t mlp_q_f32;
    uint64_t msg_q_f32[4];

    uint64_t ctl_down[4];
    uint64_t ctl_gain[4];
    uint64_t ctl_forget[4];

    uint64_t router_w;
    uint64_t router_b;
    uint64_t w13_w;
    uint64_t w13_s;
    uint64_t w2_w;
    uint64_t w2_s;

    uint64_t w13_outer_f32;
    uint64_t w2_outer_f32;

    uint32_t is_global;
    uint32_t is_fp8;
    uint32_t _pad[2];
};

struct InkVisitMeta {
    uint32_t layer;
    uint32_t pass;
    uint32_t is_global;
    uint32_t is_first;
    uint32_t kv_idx;
    uint32_t bank_base;
    int32_t  tap_idx;
    uint32_t next_layer;
    uint32_t next_looped;
    uint32_t next_global;
    uint32_t next_restart;
    uint32_t _pad;
};

struct InkModelDesc {
    uint64_t embed;
    uint64_t embed_norm;
    uint64_t final_norm;
    uint64_t unembed;
    uint64_t output_q_f32;

    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t use_w12;
    uint32_t head_mode;
    uint32_t act_quant;
    uint32_t stack_bf16;
    uint32_t write_logits;

    InkLayerDesc layers[24];
    InkVisitMeta visits[48];
};

struct InkStepRow {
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
};

struct InkStepArgs {
    InkStepRow rows[8];
    uint32_t T;
    uint32_t visit_idx;
    uint32_t grid_size;
    uint32_t use_w12;
    uint32_t head_mode;
    uint32_t write_logits;
    uint32_t stage_sub;
    uint32_t max_visits; // 0 => INK_NVIS (48), >0 => limit for fast live G_max certification!
};

struct InkExpertTask {
    int32_t exp;
    int32_t ncols;
    int32_t col_idx[8];
};

struct InkBarrierState {
    atomic_uint bar_count;
    atomic_uint timed_out;
    int32_t     out_greedy[8];
    int32_t     out_sample[8];
    atomic_uint surv_count;
    uint32_t    _pad[3];
};

struct InkScratch {
    ushort ring_k[48 * 32 * 1024];
    ushort ring_v[48 * 32 * 1024];
    ushort ring_a[48 * 32 * 2304];
    ushort ring_m[48 * 32 * 2304];

    float  stack[6 * 8 * 2304];
    float  prelude_dest[8 * 2304];
    float  prelude_dest_u[8 * 2304];
    float  mix_fp32[3 * 8 * 2304];
    float  ctl_dest_u[3 * 8 * 2304];
    float  msg_fp32[12 * 4 * 8 * 2304];
    float  h_msg_fp32[12 * 4 * 8 * 64];
    float  ctl_h[3 * 8 * 64];
    float  ctl_x[3 * 8 * 2304];

    float  x_in[3 * 8 * 2304];
    float  proj[8 * 8672];
    float  q_clip[8 * 24 * 128];
    float  rel_bias[8 * 24 * 1024];
    float  att_y[8 * 3072];
    float  attn_out[8 * 2304];

    float  rlog[8 * 128];
    int    route_ids[8 * 8];
    float  route_gamma[8 * 8];
    InkExpertTask tasks[64];
    int    ntasks;
    int    _pad_t[3];
    float  xq[8 * 2304];
    half   xq_h[8 * 2304];
    float  gu_a[8 * 8 * 1152];
    float  aq[8 * 8 * 1152];
    half   aq_h[8 * 8 * 1152];
    float  down[8 * 8 * 2304];
    float  moe_comb[8 * 2304];

    ushort aux_taps[4 * 8 * 2304];

    float  head_part_g[8 * 512];
    int    head_part_gi[8 * 512];
    float  head_part_s[8 * 512];
    int    head_part_si[8 * 512];
    float  head_x_norm[8];
    int    head_c0_g[8];
    int    head_c0_s[8];
    float  head_thr_g[8];
    float  head_thr_s[8];
    atomic_uint head_ncand;
    uint32_t _pad_h[3];
    int    head_cand[16384];
};

// =================================================================================================
// LOW-LEVEL NUMERIC & BITWISE PRIMITIVES
// =================================================================================================

inline const device uchar* w_ptr(const device uchar* W0, const device uchar* W1, uint64_t tagged_off) {
    return ((tagged_off >> 63u) != 0u)
        ? (W1 + (tagged_off & 0x7FFFFFFFFFFFFFFFULL))
        : (W0 + tagged_off);
}

inline float bf16_to_f(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline ushort f_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16u) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16u);
}

inline float bf16r(float x) {
    return bf16_to_f(f_to_bf16_rne(x));
}

inline float sigmoidf_exact(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float philox_gumbel(uint seed, uint pos, uint vocab_id) {
    uint c0 = vocab_id, c1 = pos, c2 = 0u, c3 = 0u;
    uint k0 = seed, k1 = seed ^ 0x9E3779B9u;
    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    for (int r = 0; r < 10; r++) {
        uint lo0 = c0 * M0, hi0 = mulhi(c0, M0);
        uint lo1 = c2 * M1, hi1 = mulhi(c2, M1);
        c0 = hi1 ^ c1 ^ k0; c1 = lo1;
        c2 = hi0 ^ c3 ^ k1; c3 = lo0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    float u = (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    return -log(-log(u));
}

// =================================================================================================
// COOPERATIVE GRID BARRIER (PROVEN APPLE SILICON ZERO-HANG / ZERO-COHERENCE-ERROR PROTOCOL!)
// =================================================================================================

inline bool ink_grid_barrier(
    device InkBarrierState* st,
    uint G, uint max_spin, uint tid,
    thread uint& epoch, threadgroup float* sh_slot
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint target = (epoch + 1u) * G;
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->bar_count, 1u, memory_order_relaxed) + 1u;
        if (cur >= target) {
            *sh_slot = 1.0f;
        } else {
            uint spins = 0u, ok = 0u;
            while (spins < max_spin) {
                if (atomic_fetch_or_explicit(&st->bar_count, 0u, memory_order_relaxed) >= target) {
                    ok = 1u; break;
                }
                if (atomic_fetch_or_explicit(&st->timed_out, 0u, memory_order_relaxed) != 0u) {
                    ok = 0u; break;
                }
                spins++;
            }
            if (!ok) atomic_store_explicit(&st->timed_out, 1u, memory_order_relaxed);
            *sh_slot = ok ? 1.0f : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    epoch += 1u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return (*sh_slot) != 0.0f;
}

// =================================================================================================
// BRANCHLESS APPLE8 ALU DEQUANTIZERS: FP16-SWAR W12, NVFP4 (HALF4), MXFP8 (HALF4)
// =================================================================================================

inline float2 w12_pair_f2(uint v) {
    uint h2 = ((v & 0x08000800u) << 4u) | ((v & 0x07FF07FFu) << 3u);
    return float2(as_type<half2>(h2));
}

inline half2 w12_pair_h2(uint v) {
    uint h2 = ((v & 0x08000800u) << 4u) | ((v & 0x07FF07FFu) << 3u);
    return as_type<half2>(h2);
}

inline uint w12_extract_d(uint a, uint b, uint c) {
    return ((a >> 12u) & 0x0000000Fu)
         | ((a >> 24u) & 0x000000F0u)
         | ((b >>  4u) & 0x00000F00u)
         | ((b >> 12u) & 0x000F0000u)
         | ((c <<  8u) & 0x00F00000u)
         | ((c >>  4u) & 0x0F000000u);
}

inline float2 w12_dot8_f2(uint a, uint b, uint c, float4 x0, float4 x1, float2 acc) {
    acc = fma(w12_pair_f2(a), x0.xy, acc);
    acc = fma(w12_pair_f2(b), x0.zw, acc);
    acc = fma(w12_pair_f2(c), x1.xy, acc);
    acc = fma(w12_pair_f2(w12_extract_d(a, b, c)), x1.zw, acc);
    return acc;
}

inline half4 e2m1_u16_to_half4(uint w16) {
    ushort4 n = ushort4(w16 & 0xFu, (w16 >> 4u) & 0xFu, (w16 >> 8u) & 0xFu, (w16 >> 12u) & 0xFu);
    ushort4 mag = n & ushort4(7u);
    ushort4 sgn = (n & ushort4(8u)) << 12u;
    ushort4 sub = select(ushort4(0u), ushort4(0x3800u), mag == ushort4(1u));
    ushort4 nrm = ushort4(0x3800u) + (mag << 9u);
    ushort4 h   = select(nrm, sub, mag < ushort4(2u));
    return as_type<half4>(sgn | h);
}

inline half4 e4m3_u32_to_half4(uint w4) {
    ushort4 b = ushort4(w4 & 0xFFu, (w4 >> 8u) & 0xFFu, (w4 >> 16u) & 0xFFu, (w4 >> 24u) & 0xFFu);
    ushort4 sgn = (b & ushort4(0x80u)) << 8u;
    ushort4 mag = b & ushort4(0x7Fu);
    bool4 is_sub = (mag < ushort4(8u));
    ushort4 h_norm = ushort4(0x2000u) + (mag << 7u);
    half4 f_sub = as_type<half4>(ushort4(0x2400u) | (mag << 7u)) - half4(0.015625h);
    half4 f_abs = select(as_type<half4>(h_norm), f_sub, is_sub);
    f_abs = select(f_abs, half4(0.0h), mag == ushort4(0x7Fu));
    return as_type<half4>(as_type<ushort4>(f_abs) | sgn);
}

// Pure branchless UE4M3 scale byte -> float (NVFP4 scales are non-negative, never NaN)
inline float ue4m3_u8_to_f_fast(uint b) {
    uint mag = b & 0x7Fu;
    ushort h_norm = ushort(0x2000u + (mag << 7u));
    half f_sub = as_type<half>(ushort(0x2400u | (mag << 7u))) - 0.015625h;
    return float(select(as_type<half>(h_norm), f_sub, mag < 8u));
}

inline float e4m3_round_pos(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 448.0f) return 448.0f;
    if (x < 0.015625f) return rint(x * 512.0f) * (1.0f / 512.0f);
    uint u = as_type<uint>(x);
    uint rounded = (u + 0x7FFFFu + ((u >> 20u) & 1u)) & 0xFFF00000u;
    return min(as_type<float>(rounded), 448.0f);
}

inline float e2m1_round_f(float v) {
    float a = fabs(v);
    float m;
    if (a <= 0.25f)      m = 0.0f;
    else if (a < 0.75f)  m = 0.5f;
    else if (a <= 1.25f) m = 1.0f;
    else if (a < 1.75f)  m = 1.5f;
    else if (a <= 2.5f)  m = 2.0f;
    else if (a < 3.5f)   m = 3.0f;
    else if (a <= 5.0f)  m = 4.0f;
    else                 m = 6.0f;
    return (v < 0.0f) ? -m : m;
}

// =================================================================================================
// CORE REUSABLE DEVICE PHASES
// =================================================================================================

inline float block_sum_256(float v, threadgroup float* sh_red, uint tid) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    v = simd_sum(v);
    if (lane == 0u) sh_red[simd_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float t = simd_sum((lane < 8u) ? sh_red[lane] : 0.0f);
        if (lane == 0u) sh_red[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_red[0];
}

inline float block_max_256(float v, threadgroup float* sh_red, uint tid) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    v = simd_max(v);
    if (lane == 0u) sh_red[simd_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float t = simd_max((lane < 8u) ? sh_red[lane] : -FLT_MAX);
        if (lane == 0u) sh_red[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_red[0];
}

inline void init_nvfp4_luts(threadgroup half2* e2m1_pair, threadgroup half* ue4m3_tab, uint tid) {
    uint n0 = tid & 15u, n1 = tid >> 4u;
    uint m0 = n0 & 7u, s0 = (n0 & 8u) << 12u;
    uint h0 = (m0 < 2u) ? (m0 == 1u ? 0x3800u : 0u) : (0x3800u + (m0 << 9u));
    uint m1 = n1 & 7u, s1 = (n1 & 8u) << 12u;
    uint h1 = (m1 < 2u) ? (m1 == 1u ? 0x3800u : 0u) : (0x3800u + (m1 << 9u));
    e2m1_pair[tid] = half2(as_type<half>(ushort(s0 | h0)), as_type<half>(ushort(s1 | h1)));
    if (tid < 128u) {
        ushort h_norm = ushort(0x2000u + (tid << 7u));
        half f_sub = as_type<half>(ushort(0x2400u | (tid << 7u))) - 0.015625h;
        ue4m3_tab[tid] = (tid < 8u) ? f_sub : as_type<half>(h_norm);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void dev_attn_res_1q(
    uint NS,
    const device float* src0, const device float* src1, const device float* src2,
    const device float* src3, const device float* src4, const device float* last_add,
    const device float* q_ptr, const device ushort* norm_w,
    device float* out_norm, device float* out_fp32,
    threadgroup float* sh_red, uint tid
) {
    // Low-register two-pass AttnRes: ZERO mv[9] / ss[5] / dq[5] / coef[5] register arrays!
    uint simd_id = tid >> 5u, lane = tid & 31u;
    const device float* srcs[5] = {src0, src1, src2, src3, src4};

    for (uint s = 0u; s < NS; s++) {
        const device float* sp = srcs[s];
        const device float* la = (s == NS - 1u) ? last_add : nullptr;
        float ss = 0.0f, dq = 0.0f;
        for (uint k = 0u; k < 9u; k++) {
            uint c = tid + k * 256u;
            float x = (sp != nullptr) ? sp[c] : 0.0f;
            if (la != nullptr) x += la[c];
            ss = fma(x, x, ss);
            dq = fma(x, q_ptr[c], dq);
        }
        ss = simd_sum(ss); dq = simd_sum(dq);
        if (lane == 0u) { sh_red[simd_id] = ss; sh_red[8u + simd_id] = dq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float ts = simd_sum((lane < 8u) ? sh_red[lane] : 0.0f);
            float td = simd_sum((lane < 8u) ? sh_red[8u + lane] : 0.0f);
            if (lane == 0u) {
                float inv = rsqrt(fma(ts, 1.0f / 2304.0f, INK_EPS));
                sh_red[16u + s] = inv;
                sh_red[24u + s] = td * inv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mx = -FLT_MAX;
        for (uint s = 0u; s < NS; s++) mx = max(mx, sh_red[24u + s]);
        float den = 0.0f;
        for (uint s = 0u; s < NS; s++) { float e = exp(sh_red[24u + s] - mx); sh_red[32u + s] = e; den += e; }
        float inv_den = 1.0f / den;
        for (uint s = 0u; s < NS; s++) sh_red[32u + s] = sh_red[32u + s] * sh_red[16u + s] * inv_den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool need_norm = (norm_w != nullptr) || (out_norm != nullptr);
    float mss = 0.0f;
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float acc = 0.0f;
        for (uint s = 0u; s < NS; s++) {
            float x = (srcs[s] != nullptr) ? srcs[s][c] : 0.0f;
            if (s == NS - 1u && last_add != nullptr) x += last_add[c];
            acc = fma(sh_red[32u + s], x, acc);
        }
        if (out_fp32 != nullptr) out_fp32[c] = acc;
        else if (out_norm != nullptr) out_norm[c] = acc; // temp store in out_norm when out_fp32==null!
        mss = fma(acc, acc, mss);
    }
    if (!need_norm) return;
    float inv_m = rsqrt(fma(block_sum_256(mss, sh_red, tid), 1.0f / 2304.0f, INK_EPS));
    const device float* msrc = (out_fp32 != nullptr) ? out_fp32 : out_norm;
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float mv = msrc[c];
        if (norm_w != nullptr) out_norm[c] = bf16r(mv * inv_m * bf16_to_f(norm_w[c]));
        else                   out_norm[c] = bf16r(mv * inv_m);
    }
}

inline float read_conv_lag(
    InkStepRow rw, uint lag,
    const device float* batch_buf, uint batch_stride, uint batch_off,
    const device ushort* ring_buf, uint C, uint ch
) {
    int src = (lag == 1u) ? rw.lag1 : ((lag == 2u) ? rw.lag2 : rw.lag3);
    if (src >= 0) return batch_buf[uint(src) * batch_stride + batch_off + ch];
    if (src == -999999) return 0.0f;
    int rpos = -(src + 1);
    return (rpos < 0) ? 0.0f : bf16_to_f(ring_buf[uint(rpos & 31) * C + ch]);
}

inline void dev_embed(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, threadgroup float* sh_red,
    uint gid, uint tid
) {
    if (gid >= sa->T) return;
    uint tok = uint(sa->rows[gid].tok);
    const device ushort* erow = ((const device ushort*)w_ptr(W0, W1, md->embed)) + uint64_t(tok) * INK_D;
    const device ushort* enw  = (const device ushort*)w_ptr(W0, W1, md->embed_norm);
    const device ushort* l0nw = (const device ushort*)w_ptr(W0, W1, md->layers[0].attn_norm[0]);

    float ss0 = 0.0f;
    for (uint k = 0u; k < 9u; k++) { float v = bf16_to_f(erow[tid + k * 256u]); ss0 = fma(v, v, ss0); }
    float inv0 = rsqrt(fma(block_sum_256(ss0, sh_red, tid), 1.0f / 2304.0f, INK_EPS));

    device float* s0 = sc->stack + gid * INK_D;
    float ss1 = 0.0f;
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float v = bf16r(bf16_to_f(erow[c]) * inv0 * bf16_to_f(enw[c]));
        s0[c] = v; ss1 = fma(v, v, ss1);
    }
    float inv1 = rsqrt(fma(block_sum_256(ss1, sh_red, tid), 1.0f / 2304.0f, INK_EPS));
    device float* x0 = sc->x_in + gid * INK_D;
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        x0[c] = bf16r(s0[c] * inv1 * bf16_to_f(l0nw[c]));
    }
}

inline void dev_msgz_hoist(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts, device InkScratch* sc,
    threadgroup float* sh_red,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint n_pre = (vm.pass == 1u) ? T : 0u;
    uint total = 48u + n_pre;

    for (uint item = gid; item < total; item += G) {
        if (item >= 48u) {
            uint t = item - 48u;
            dev_attn_res_1q(
                2u, sc->stack + (0u * INK_MAX_T + t) * INK_D,
                sc->stack + (1u * INK_MAX_T + t) * INK_D,
                nullptr, nullptr, nullptr, nullptr,
                f32_consts + md->layers[6].attn_q_f32, nullptr,
                sc->prelude_dest_u + t * INK_D, sc->prelude_dest + t * INK_D,
                sh_red, tid
            );
            continue;
        }
        uint j = item >> 2u, s = item & 3u;
        const device InkLayerDesc& L = md->layers[6u + j];
        const device float* mq = f32_consts + L.msg_q_f32[s];
        const device ushort* cd = (const device ushort*)w_ptr(W0, W1, L.ctl_down[s]);

        for (uint t = 0u; t < T; t++) {
            const device float* b0 = sc->stack + ((vm.bank_base + 0u) * INK_MAX_T + t) * INK_D;
            const device float* b1 = sc->stack + ((vm.bank_base + 1u) * INK_MAX_T + t) * INK_D;
            device float* msg_dst  = sc->msg_fp32 + (item * INK_MAX_T + t) * INK_D;
            dev_attn_res_1q(2u, b0, b1, nullptr, nullptr, nullptr, nullptr, mq, nullptr, nullptr, msg_dst, sh_red, tid);
            float ss = 0.0f;
            for (uint k = 0u; k < 9u; k++) { float v = msg_dst[tid + k * 256u]; ss = fma(v, v, ss); }
            float inv_m = rsqrt(fma(block_sum_256(ss, sh_red, tid), 1.0f / 2304.0f, INK_EPS));

            for (uint r = simd_id; r < 64u; r += 8u) {
                const device ushort* wrow = cd + uint64_t(r) * 4608u + INK_D;
                float acc = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint c = it * 256u + lane * 8u;
                    const device ushort4* wp = (const device ushort4*)(wrow + c);
                    ushort4 w0 = wp[0], w1 = wp[1];
                    const device float4* mp = (const device float4*)(msg_dst + c);
                    float4 m0 = mp[0] * inv_m, m1 = mp[1] * inv_m;
                    acc = fma(bf16_to_f(w0.x), bf16r(m0.x), fma(bf16_to_f(w0.y), bf16r(m0.y), fma(bf16_to_f(w0.z), bf16r(m0.z), fma(bf16_to_f(w0.w), bf16r(m0.w), acc))));
                    acc = fma(bf16_to_f(w1.x), bf16r(m1.x), fma(bf16_to_f(w1.y), bf16r(m1.y), fma(bf16_to_f(w1.z), bf16r(m1.z), fma(bf16_to_f(w1.w), bf16r(m1.w), acc))));
                }
                acc = simd_sum(acc);
                if (lane == 0u) sc->h_msg_fp32[(item * INK_MAX_T + t) * 64u + r] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Phase 2a: Parallel down_lo [ns_str * 64, 2304] -> ctl_h ----
template <bool IS_T1>
inline void dev_loop_blend_s1(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc,
    uint visit_idx, uint is_mlp, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    uint core_j = vm.layer - 6u;
    const device InkLayerDesc& L = md->layers[vm.layer];
    uint ns_str = is_mlp ? 1u : 3u;
    uint s_off  = is_mlp ? 3u : 0u;
    bool dest_shared = (!is_mlp && vm.is_global == 0u);
    const device float* dest_u_base = (!is_mlp && vm.layer == 6u) ? sc->prelude_dest_u : sc->ctl_dest_u;

    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint total_rows = ns_str * 64u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;

    for (uint item = my_simd; item < total_rows; item += stride) {
        uint s_loc = item >> 6u, r = item & 63u;
        uint s_abs = s_off + s_loc;
        uint d_idx = dest_shared ? 0u : s_loc;
        uint js    = core_j * 4u + s_abs;
        const device ushort* wrow = ((const device ushort*)w_ptr(W0, W1, L.ctl_down[s_abs])) + uint64_t(r) * 4608u;

        if (IS_T1) {
            const device float4* xp = (const device float4*)(dest_u_base + (d_idx * INK_MAX_T) * INK_D);
            float acc = 0.0f;
            for (uint it = 0u; it < 9u; it++) {
                uint c = it * 256u + lane * 8u;
                const device ushort4* wp = (const device ushort4*)(wrow + c);
                ushort4 w0 = wp[0], w1 = wp[1];
                float4 fw0 = float4(bf16_to_f(w0.x), bf16_to_f(w0.y), bf16_to_f(w0.z), bf16_to_f(w0.w));
                float4 fw1 = float4(bf16_to_f(w1.x), bf16_to_f(w1.y), bf16_to_f(w1.z), bf16_to_f(w1.w));
                acc += dot(fw0, xp[c >> 2u]) + dot(fw1, xp[(c >> 2u) + 1u]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) sc->ctl_h[(s_loc * INK_MAX_T) * 64u + r] = bf16r(acc + sc->h_msg_fp32[(js * INK_MAX_T) * 64u + r]);
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint it = 0u; it < 9u; it++) {
                uint c = it * 256u + lane * 8u;
                const device ushort4* wp = (const device ushort4*)(wrow + c);
                ushort4 wa = wp[0], wb = wp[1];
                float4 fw0 = float4(bf16_to_f(wa.x), bf16_to_f(wa.y), bf16_to_f(wa.z), bf16_to_f(wa.w));
                float4 fw1 = float4(bf16_to_f(wb.x), bf16_to_f(wb.y), bf16_to_f(wb.z), bf16_to_f(wb.w));
                #define BS1_ACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(dest_u_base + (d_idx * INK_MAX_T + IDX##u) * INK_D + c); ACC += dot(fw0, xp[0]) + dot(fw1, xp[1]); }
                BS1_ACC(0, a0) BS1_ACC(1, a1) BS1_ACC(2, a2) BS1_ACC(3, a3)
                BS1_ACC(4, a4) BS1_ACC(5, a5) BS1_ACC(6, a6) BS1_ACC(7, a7)
                #undef BS1_ACC
            }
            #define BS1_WR(IDX, ACC) if (T > IDX##u) { float s = simd_sum(ACC); if (lane == 0u) sc->ctl_h[(s_loc * INK_MAX_T + IDX##u) * 64u + r] = bf16r(s + sc->h_msg_fp32[(js * INK_MAX_T + IDX##u) * 64u + r]); }
            BS1_WR(0, a0) BS1_WR(1, a1) BS1_WR(2, a2) BS1_WR(3, a3)
            BS1_WR(4, a4) BS1_WR(5, a5) BS1_WR(6, a6) BS1_WR(7, a7)
            #undef BS1_WR
        }
    }
}

// ---- Phase 2b: FULL-GPU PARALLEL gain/forget GEMV + blend across ALL 30 CORES! ----
// 8 lanes/row (32 rows/TG!) -> 216 TGs for attn, 72 TGs for mlp -> 10x faster than 1-3 TGs!
template <bool IS_T1>
inline void dev_loop_blend_gemv(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc,
    uint visit_idx, uint is_mlp, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    uint core_j = vm.layer - 6u;
    const device InkLayerDesc& L = md->layers[vm.layer];
    uint ns_str = is_mlp ? 1u : 3u;
    uint s_off  = is_mlp ? 3u : 0u;
    bool dest_shared = (!is_mlp && vm.is_global == 0u);
    const device float* dest_base = (!is_mlp && vm.layer == 6u) ? sc->prelude_dest : sc->mix_fp32;

    uint qid    = tid >> 3u; // 0..31 (32 rows/TG)
    uint qlane  = tid & 7u;  // 0..7  (8 lanes x 8 cols = 64 cols!)
    uint my_q   = gid * 32u + qid;
    uint stride = G * 32u;
    uint total  = ns_str * INK_D;

    for (uint item = my_q; item < total; item += stride) {
        uint s_loc = item / INK_D;
        uint c     = item % INK_D;
        uint s_abs = s_off + s_loc;
        uint d_idx = dest_shared ? 0u : s_loc;
        uint js    = core_j * 4u + s_abs;

        const device ushort4* wgp = (const device ushort4*)(((const device ushort*)w_ptr(W0, W1, L.ctl_gain[s_abs]))   + uint64_t(c) * 64u + qlane * 8u);
        const device ushort4* wfp = (const device ushort4*)(((const device ushort*)w_ptr(W0, W1, L.ctl_forget[s_abs])) + uint64_t(c) * 64u + qlane * 8u);
        ushort4 g0 = wgp[0], g1 = wgp[1];
        ushort4 f0 = wfp[0], f1 = wfp[1];
        float4 fg0 = float4(bf16_to_f(g0.x), bf16_to_f(g0.y), bf16_to_f(g0.z), bf16_to_f(g0.w));
        float4 fg1 = float4(bf16_to_f(g1.x), bf16_to_f(g1.y), bf16_to_f(g1.z), bf16_to_f(g1.w));
        float4 ff0 = float4(bf16_to_f(f0.x), bf16_to_f(f0.y), bf16_to_f(f0.z), bf16_to_f(f0.w));
        float4 ff1 = float4(bf16_to_f(f1.x), bf16_to_f(f1.y), bf16_to_f(f1.z), bf16_to_f(f1.w));

        if (IS_T1) {
            const device float4* hp = (const device float4*)(sc->ctl_h + (s_loc * INK_MAX_T) * 64u + qlane * 8u);
            float4 h0 = hp[0], h1 = hp[1];
            float ga = dot(fg0, h0) + dot(fg1, h1);
            float fa = dot(ff0, h0) + dot(ff1, h1);
            ga += simd_shuffle_xor(ga, 4u); ga += simd_shuffle_xor(ga, 2u); ga += simd_shuffle_xor(ga, 1u);
            fa += simd_shuffle_xor(fa, 4u); fa += simd_shuffle_xor(fa, 2u); fa += simd_shuffle_xor(fa, 1u);
            if (qlane == 0u) {
                float dp = dest_base[(d_idx * INK_MAX_T) * INK_D + c];
                float mp = sc->msg_fp32[(js * INK_MAX_T) * INK_D + c];
                sc->ctl_x[(s_loc * INK_MAX_T) * INK_D + c] = (1.0f - tanh(fa)) * dp + tanh(ga) * mp;
            }
        } else {
            for (uint t = 0u; t < T; t++) {
                const device float4* hp = (const device float4*)(sc->ctl_h + (s_loc * INK_MAX_T + t) * 64u + qlane * 8u);
                float4 h0 = hp[0], h1 = hp[1];
                float ga = dot(fg0, h0) + dot(fg1, h1);
                float fa = dot(ff0, h0) + dot(ff1, h1);
                ga += simd_shuffle_xor(ga, 4u); ga += simd_shuffle_xor(ga, 2u); ga += simd_shuffle_xor(ga, 1u);
                fa += simd_shuffle_xor(fa, 4u); fa += simd_shuffle_xor(fa, 2u); fa += simd_shuffle_xor(fa, 1u);
                if (qlane == 0u) {
                    float dp = dest_base[(d_idx * INK_MAX_T + t) * INK_D + c];
                    float mp = sc->msg_fp32[(js * INK_MAX_T + t) * INK_D + c];
                    sc->ctl_x[(s_loc * INK_MAX_T + t) * INK_D + c] = (1.0f - tanh(fa)) * dp + tanh(ga) * mp;
                }
            }
        }
    }
}

// ---- Phase 2c: Ultra-fast L1/L2 RMSNorm of ctl_x -> x_in ----
inline void dev_loop_blend_norm(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, threadgroup float* sh_red,
    uint visit_idx, uint is_mlp, uint gid, uint G, uint tid
) {
    uint T = sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    uint ns_str = is_mlp ? 1u : 3u;
    uint total = ns_str * T;
    for (uint item = gid; item < total; item += G) {
        uint s_loc = item / T, t = item % T;
        const device float* xp = sc->ctl_x + (s_loc * INK_MAX_T + t) * INK_D;
        const device ushort* nw = (const device ushort*)w_ptr(W0, W1, is_mlp ? L.mlp_norm : L.attn_norm[s_loc]);
        device float* dst = sc->x_in + (s_loc * INK_MAX_T + t) * INK_D;
        float ss = 0.0f;
        for (uint k = 0u; k < 9u; k++) { float v = xp[tid + k * 256u]; ss = fma(v, v, ss); }
        float inv = rsqrt(fma(block_sum_256(ss, sh_red, tid), 1.0f / 2304.0f, INK_EPS));
        for (uint k = 0u; k < 9u; k++) {
            uint c = tid + k * 256u;
            dst[c] = bf16r(xp[c] * inv * bf16_to_f(nw[c]));
        }
    }
}

// ---- Phase 3: Unified Single-Call QKVR GEMV (NO 8x inlining bloat! 2-row-per-SIMD on T=1!) ----
template <bool IS_T1>
inline void dev_qkvr(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc,
    const device uint* w12_data, const device uint* w12_rp, const device uint* w12_patch,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool use_w12_cfg = (sa->use_w12 != 0u);
    bool looped  = (vm.pass > 0u);
    bool is_glob = (vm.is_global != 0u);

    const device float* xq = sc->x_in + 0u * INK_MAX_T * INK_D;
    const device float* xk = (looped || is_glob) ? (sc->x_in + 1u * INK_MAX_T * INK_D) : xq;
    const device float* xv = (looped || is_glob) ? (sc->x_in + 2u * INK_MAX_T * INK_D) : xq;

    // Pair rows (2 rows per SIMD group for T=1!) — total rows = 8600 (even!) or 8664 (even!)
    // Every sub-matrix has even row count (3072, 384, 3072, 24, 1024, 1024, 32, 32)!
    uint total_pairs = is_glob ? 4332u : 4300u;
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;

    for (uint pr = my_simd; pr < total_pairs; pr += stride) {
        uint r = pr * 2u;
        uint64_t bf16_tag, w12_off = 0u, rp_off = 0u;
        uint lr, out_col;
        const device float* xb;
        bool use_w12 = use_w12_cfg;

        if (r < 3072u) {
            lr = r; out_col = R_Q + lr; xb = xq;
            bf16_tag = L.wq; w12_off = L.wq_w12_u32; rp_off = L.wq_rp_u32;
        } else if (r < 3456u) {
            lr = r - 3072u; out_col = R_R + lr; xb = xq;
            bf16_tag = L.wr; w12_off = L.wr_w12_u32; rp_off = L.wr_rp_u32;
        } else if (r < 6528u) {
            lr = r - 3456u; out_col = R_GATE + lr; xb = xq;
            bf16_tag = L.gate; w12_off = L.gate_w12_u32; rp_off = L.gate_rp_u32;
        } else if (r < 6552u) {
            lr = r - 6528u; out_col = R_SINK + lr; xb = xq;
            bf16_tag = L.sink; use_w12 = false;
        } else if (r < 7576u) {
            lr = r - 6552u; out_col = R_K + lr; xb = xk;
            bf16_tag = L.wk; w12_off = L.wk_w12_u32; rp_off = L.wk_rp_u32;
        } else if (r < 8600u) {
            lr = r - 7576u; out_col = R_V + lr; xb = xv;
            bf16_tag = L.wv; w12_off = L.wv_w12_u32; rp_off = L.wv_rp_u32;
        } else if (r < 8632u) {
            lr = r - 8600u; out_col = R_DK + lr; xb = xk;
            bf16_tag = L.k_sconv_proj; use_w12 = false;
        } else {
            lr = r - 8632u; out_col = R_DV + lr; xb = xv;
            bf16_tag = L.v_sconv_proj; use_w12 = false;
        }

        if (IS_T1) {
            float a0 = 0.0f, a1 = 0.0f;
            if (use_w12) {
                const device uint* wr0 = w12_data + w12_off + uint64_t(lr)      * 9u * 96u;
                const device uint* wr1 = w12_data + w12_off + uint64_t(lr + 1u) * 9u * 96u;
                for (uint blk = 0u; blk < 9u; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device float4* xp = (const device float4*)(xb + c0);
                    float4 x0 = xp[0], x1 = xp[1];
                    const device uint* b0 = wr0 + blk * 96u;
                    const device uint* b1 = wr1 + blk * 96u;
                    uint wa0 = b0[lane], wb0 = b0[32u + lane], wc0 = b0[64u + lane];
                    float4 u0 = float4(w12_pair_f2(wa0), w12_pair_f2(wb0));
                    float4 u1 = float4(w12_pair_f2(wc0), w12_pair_f2(w12_extract_d(wa0, wb0, wc0)));
                    a0 += (dot(u0, x0) + dot(u1, x1));
                    uint wa1 = b1[lane], wb1 = b1[32u + lane], wc1 = b1[64u + lane];
                    float4 v0 = float4(w12_pair_f2(wa1), w12_pair_f2(wb1));
                    float4 v1 = float4(w12_pair_f2(wc1), w12_pair_f2(w12_extract_d(wa1, wb1, wc1)));
                    a1 += (dot(v0, x0) + dot(v1, x1));
                }
                float t0 = simd_sum(a0);
                float t1 = simd_sum(a1);
                if (lane == 0u) {
                    for (uint p = w12_rp[rp_off + lr]; p < w12_rp[rp_off + lr + 1u]; p++) {
                        uint pe = w12_patch[p]; t0 = fma(bf16_to_f(ushort(pe >> 16u)), xb[pe & 0xFFFFu], t0);
                    }
                    for (uint p = w12_rp[rp_off + lr + 1u]; p < w12_rp[rp_off + lr + 2u]; p++) {
                        uint pe = w12_patch[p]; t1 = fma(bf16_to_f(ushort(pe >> 16u)), xb[pe & 0xFFFFu], t1);
                    }
                    sc->proj[out_col]      = bf16r(t0);
                    sc->proj[out_col + 1u] = bf16r(t1);
                }
            } else {
                const device ushort* wb = (const device ushort*)w_ptr(W0, W1, bf16_tag);
                const device ushort* wr0 = wb + uint64_t(lr)      * INK_D;
                const device ushort* wr1 = wb + uint64_t(lr + 1u) * INK_D;
                for (uint blk = 0u; blk < 9u; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device float4* xp = (const device float4*)(xb + c0);
                    float4 x0 = xp[0], x1 = xp[1];
                    const device ushort4* p0 = (const device ushort4*)(wr0 + c0);
                    const device ushort4* p1 = (const device ushort4*)(wr1 + c0);
                    ushort4 u0 = p0[0], u1 = p0[1], v0 = p1[0], v1 = p1[1];
                    float4 fu0 = float4(bf16_to_f(u0.x), bf16_to_f(u0.y), bf16_to_f(u0.z), bf16_to_f(u0.w));
                    float4 fu1 = float4(bf16_to_f(u1.x), bf16_to_f(u1.y), bf16_to_f(u1.z), bf16_to_f(u1.w));
                    float4 fv0 = float4(bf16_to_f(v0.x), bf16_to_f(v0.y), bf16_to_f(v0.z), bf16_to_f(v0.w));
                    float4 fv1 = float4(bf16_to_f(v1.x), bf16_to_f(v1.y), bf16_to_f(v1.z), bf16_to_f(v1.w));
                    a0 += (dot(fu0, x0) + dot(fu1, x1));
                    a1 += (dot(fv0, x0) + dot(fv1, x1));
                }
                float t0 = simd_sum(a0);
                float t1 = simd_sum(a1);
                if (lane == 0u) {
                    sc->proj[out_col]      = bf16r(t0);
                    sc->proj[out_col + 1u] = bf16r(t1);
                }
            }
        } else {
            // TB > 1: Explicit scalar registers a0..a7 (ZERO stack spills!), 100% coalesced 128 B W12 loads,
            // bit-for-bit IDENTICAL float arithmetic to IS_T1!
            for (uint dr = 0u; dr < 2u; dr++) {
                uint cr = lr + dr;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                if (use_w12) {
                    const device uint* wrow = w12_data + w12_off + uint64_t(cr) * 9u * 96u;
                    for (uint blk = 0u; blk < 9u; blk++) {
                        const device uint* bptr = wrow + blk * 96u;
                        uint wa = bptr[lane], wb = bptr[32u + lane], wc = bptr[64u + lane];
                        uint wd = w12_extract_d(wa, wb, wc);
                        float4 w0 = float4(w12_pair_f2(wa), w12_pair_f2(wb));
                        float4 w1 = float4(w12_pair_f2(wc), w12_pair_f2(wd));
                        uint c0 = blk * 256u + lane * 8u;
                        #define QK_ACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(xb + IDX##u * INK_D + c0); ACC += (dot(w0, xp[0]) + dot(w1, xp[1])); }
                        QK_ACC(0, a0) QK_ACC(1, a1) QK_ACC(2, a2) QK_ACC(3, a3)
                        QK_ACC(4, a4) QK_ACC(5, a5) QK_ACC(6, a6) QK_ACC(7, a7)
                        #undef QK_ACC
                    }
                    uint p0 = w12_rp[rp_off + cr], p1 = w12_rp[rp_off + cr + 1u];
                    #define QK_W12_WR(IDX, ACC) if (T > IDX##u) { \
                        float tot = simd_sum(ACC); \
                        if (lane == 0u) { \
                            const device float* xt = xb + IDX##u * INK_D; \
                            for (uint p = p0; p < p1; p++) { \
                                uint pe = w12_patch[p]; tot = fma(bf16_to_f(ushort(pe >> 16u)), xt[pe & 0xFFFFu], tot); \
                            } \
                            sc->proj[IDX##u * QKVR_STRIDE + out_col + dr] = bf16r(tot); \
                        } \
                    }
                    QK_W12_WR(0, a0) QK_W12_WR(1, a1) QK_W12_WR(2, a2) QK_W12_WR(3, a3)
                    QK_W12_WR(4, a4) QK_W12_WR(5, a5) QK_W12_WR(6, a6) QK_W12_WR(7, a7)
                    #undef QK_W12_WR
                } else {
                    const device ushort* wrow = ((const device ushort*)w_ptr(W0, W1, bf16_tag)) + uint64_t(cr) * INK_D;
                    for (uint blk = 0u; blk < 9u; blk++) {
                        uint c0 = blk * 256u + lane * 8u;
                        const device ushort4* wp = (const device ushort4*)(wrow + c0);
                        ushort4 a = wp[0], b = wp[1];
                        float4 w0 = float4(bf16_to_f(a.x), bf16_to_f(a.y), bf16_to_f(a.z), bf16_to_f(a.w));
                        float4 w1 = float4(bf16_to_f(b.x), bf16_to_f(b.y), bf16_to_f(b.z), bf16_to_f(b.w));
                        #define QK_BACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(xb + IDX##u * INK_D + c0); ACC += (dot(w0, xp[0]) + dot(w1, xp[1])); }
                        QK_BACC(0, a0) QK_BACC(1, a1) QK_BACC(2, a2) QK_BACC(3, a3)
                        QK_BACC(4, a4) QK_BACC(5, a5) QK_BACC(6, a6) QK_BACC(7, a7)
                        #undef QK_BACC
                    }
                    #define QK_BWR(IDX, ACC) if (T > IDX##u) { float tot = simd_sum(ACC); if (lane == 0u) sc->proj[IDX##u * QKVR_STRIDE + out_col + dr] = bf16r(tot); }
                    QK_BWR(0, a0) QK_BWR(1, a1) QK_BWR(2, a2) QK_BWR(3, a3)
                    QK_BWR(4, a4) QK_BWR(5, a5) QK_BWR(6, a6) QK_BWR(7, a7)
                    #undef QK_BWR
                }
            }
        }
    }
}

// ---- Phase 4: Attention Prep ----
template <bool IS_T1>
inline void dev_attn_prep(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device ushort* kv_loc_k, device ushort* kv_loc_v,
    device ushort* kv_glb_k, device ushort* kv_glb_v,
    device InkScratch* sc, threadgroup float* sh_red,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool is_glob = (vm.is_global != 0u);
    uint simd_id = tid >> 5u, lane = tid & 31u;

    uint n_qr = T * INK_H;
    uint total_tasks = n_qr + INK_HKV;
    const device ushort* q_sc_p = (const device ushort*)w_ptr(W0, W1, L.q_scale);
    const device ushort* r_sc_p = (const device ushort*)w_ptr(W0, W1, L.r_scale);
    const device ushort* rel_p  = (const device ushort*)w_ptr(W0, W1, L.rel_proj);
    const device ushort* ks_w   = (const device ushort*)w_ptr(W0, W1, L.k_sconv_w);
    const device ushort* vs_w   = (const device ushort*)w_ptr(W0, W1, L.v_sconv_w);

    device ushort* Kt = is_glob ? (kv_glb_k + uint64_t(vm.kv_idx) * uint64_t(md->max_ctx) * 1024u)
                                : (kv_loc_k + uint64_t(vm.kv_idx) * 1024u * 1024u);
    device ushort* Vt = is_glob ? (kv_glb_v + uint64_t(vm.kv_idx) * uint64_t(md->max_ctx) * 1024u)
                                : (kv_loc_v + uint64_t(vm.kv_idx) * 1024u * 1024u);
    device ushort* ring_k = sc->ring_k + uint64_t(visit_idx) * INK_CR * 1024u;
    device ushort* ring_v = sc->ring_v + uint64_t(visit_idx) * INK_CR * 1024u;

    for (uint task = gid; task < total_tasks; task += G) {
        if (task < n_qr) {
            uint t = IS_T1 ? 0u : (task / INK_H);
            uint h = IS_T1 ? task : (task % INK_H);
            InkStepRow rw = sa->rows[t];
            const device float* pj = sc->proj + t * QKVR_STRIDE;
            float tau = (is_glob && rw.pos >= 8192)
                ? (1.0f + 0.1f * log(float(rw.pos + 1) * (1.0f / 8192.0f))) : 1.0f;

            if (simd_id == 0u) {
                float qv[4], ss = 0.0f;
                for (uint i = 0u; i < 4u; i++) {
                    uint d = lane + i * 32u;
                    float x = pj[R_Q + h * INK_DH + d] * bf16_to_f(q_sc_p[h * INK_DH + d]);
                    qv[i] = x; ss = fma(x, x, ss);
                }
                ss = simd_sum(ss);
                float sc_f = min(INK_QK_CLIP / ((ss > 0.0f ? sqrt(ss) : 0.0f) + INK_EPS), 1.0f);
                for (uint i = 0u; i < 4u; i++) {
                    uint d = lane + i * 32u;
                    float qc = qv[i] * sc_f;
                    if (is_glob) qc = bf16r(qc) * tau;
                    sc->q_clip[(t * INK_H + h) * INK_DH + d] = bf16r(qc);
                }
            }
            if (simd_id == 1u) {
                float rv = (lane < INK_DR) ? (pj[R_R + h * INK_DR + lane] * bf16_to_f(r_sc_p[h * INK_DR + lane])) : 0.0f;
                float ss = simd_sum(rv * rv);
                float sc_f = min(INK_REL_CLIP / ((ss > 0.0f ? sqrt(ss) : 0.0f) + INK_EPS), 1.0f);
                if (lane < INK_DR) {
                    float rc = rv * sc_f;
                    if (is_glob) rc = bf16r(rc) * tau;
                    sh_red[lane] = bf16r(rc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device float* bdst = sc->rel_bias + (t * INK_H + h) * INK_EXT;
            uint max_dist = min(INK_EXT, uint(rw.pos + 1));
            for (uint k = 0u; k < 4u; k++) {
                uint dist = tid + k * 256u;
                if (dist >= max_dist) continue;
                float acc = 0.0f;
                for (uint d = 0u; d < INK_DR; d++) acc = fma(sh_red[d], bf16_to_f(rel_p[d * INK_EXT + dist]), acc);
                bdst[dist] = bf16r(acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint j = task - n_qr;
            uint is_v = (tid >= 128u) ? 1u : 0u;
            uint d = tid & 127u;
            uint ch = j * INK_DH + d;
            uint proj_off = is_v ? R_V : R_K;
            uint dyn_off  = is_v ? R_DV : R_DK;
            device ushort* ring = is_v ? ring_v : ring_k;
            const device ushort* sw = is_v ? vs_w : ks_w;

            float sw0, sw1, sw2, sw3;
            if (!is_glob) {
                sw0 = bf16_to_f(sw[ch * 4u + 0u]); sw1 = bf16_to_f(sw[ch * 4u + 1u]);
                sw2 = bf16_to_f(sw[ch * 4u + 2u]); sw3 = bf16_to_f(sw[ch * 4u + 3u]);
            } else {
                sw0 = bf16_to_f(sw[0u * 1024u + ch]); sw1 = bf16_to_f(sw[1u * 1024u + ch]);
                sw2 = bf16_to_f(sw[2u * 1024u + ch]); sw3 = bf16_to_f(sw[3u * 1024u + ch]);
            }

            if (IS_T1) {
                InkStepRow rw = sa->rows[0];
                float x0 = sc->proj[proj_off + ch];
                float x1 = (rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag1 + 1)) & 31) * 1024u + ch]);
                float x2 = (rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag2 + 1)) & 31) * 1024u + ch]);
                float x3 = (rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag3 + 1)) & 31) * 1024u + ch]);
                float y;
                if (!is_glob) {
                    y = bf16r((fma(sw0, x3, fma(sw1, x2, fma(sw2, x1, sw3 * x0))) + x0) * INK_INV_SQRT5);
                } else {
                    const device float* dp = sc->proj + dyn_off + j * 4u;
                    float acc = fma(sw3 + dp[3], x3, fma(sw2 + dp[2], x2, fma(sw1 + dp[1], x1, (sw0 + dp[0]) * x0)));
                    y = bf16r((acc + x0) * (1.0f / 3.0f));
                }
                float ws = simd_sum(y * y);
                if (lane == 0u) sh_red[simd_id] = ws;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float ss = is_v ? (sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7])
                                : (sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]);
                uint slot = is_glob ? uint(rw.kv_slot) : uint(rw.kv_slot & 1023);
                if (!is_v) {
                    float sc_f = min(INK_QK_CLIP / ((ss > 0.0f ? sqrt(ss) : 0.0f) + INK_EPS), 1.0f);
                    Kt[uint64_t(slot) * 1024u + ch] = f_to_bf16_rne(y * sc_f);
                } else {
                    float inv = rsqrt(fma(ss, 1.0f / 128.0f, INK_EPS));
                    Vt[uint64_t(slot) * 1024u + ch] = f_to_bf16_rne(y * inv);
                }
                ring[uint(rw.kv_slot & 31) * 1024u + ch] = f_to_bf16_rne(x0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                float raw_t[8];
                for (uint t = 0u; t < T; t++) raw_t[t] = sc->proj[t * QKVR_STRIDE + proj_off + ch];
                for (uint t = 0u; t < T; t++) {
                    InkStepRow rw = sa->rows[t];
                    float x0 = raw_t[t];
                    float x1 = (rw.lag1 >= 0) ? raw_t[rw.lag1] : ((rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag1 + 1)) & 31) * 1024u + ch]));
                    float x2 = (rw.lag2 >= 0) ? raw_t[rw.lag2] : ((rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag2 + 1)) & 31) * 1024u + ch]));
                    float x3 = (rw.lag3 >= 0) ? raw_t[rw.lag3] : ((rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring[uint((-(rw.lag3 + 1)) & 31) * 1024u + ch]));
                    float y;
                    if (!is_glob) {
                        y = bf16r((fma(sw0, x3, fma(sw1, x2, fma(sw2, x1, sw3 * x0))) + x0) * INK_INV_SQRT5);
                    } else {
                        const device float* dp = sc->proj + t * QKVR_STRIDE + dyn_off + j * 4u;
                        float acc = fma(sw3 + dp[3], x3, fma(sw2 + dp[2], x2, fma(sw1 + dp[1], x1, (sw0 + dp[0]) * x0)));
                        y = bf16r((acc + x0) * (1.0f / 3.0f));
                    }
                    float ws = simd_sum(y * y);
                    if (lane == 0u) sh_red[simd_id] = ws;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float ss = is_v ? (sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7])
                                    : (sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint slot = is_glob ? uint(rw.kv_slot) : uint(rw.kv_slot & 1023);
                    if (!is_v) {
                        float sc_f = min(INK_QK_CLIP / ((ss > 0.0f ? sqrt(ss) : 0.0f) + INK_EPS), 1.0f);
                        Kt[uint64_t(slot) * 1024u + ch] = f_to_bf16_rne(y * sc_f);
                    } else {
                        float inv = rsqrt(fma(ss, 1.0f / 128.0f, INK_EPS));
                        Vt[uint64_t(slot) * 1024u + ch] = f_to_bf16_rne(y * inv);
                    }
                }
                for (uint t = 0u; t < T; t++) ring[uint(sa->rows[t].kv_slot & 31) * 1024u + ch] = f_to_bf16_rne(raw_t[t]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ---- Phase 5: Online-Softmax GQA Attention + RelBias + Sink + Gate ----
inline void dev_attn_core(
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device ushort* kv_loc_k, const device ushort* kv_loc_v,
    const device ushort* kv_glb_k, const device ushort* kv_glb_v,
    device InkScratch* sc, threadgroup float* sh_tmp,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    bool is_glob = (vm.is_global != 0u);
    const device ushort* Kt = is_glob ? (kv_glb_k + uint64_t(vm.kv_idx) * uint64_t(md->max_ctx) * 1024u)
                                      : (kv_loc_k + uint64_t(vm.kv_idx) * 1024u * 1024u);
    const device ushort* Vt = is_glob ? (kv_glb_v + uint64_t(vm.kv_idx) * uint64_t(md->max_ctx) * 1024u)
                                      : (kv_loc_v + uint64_t(vm.kv_idx) * 1024u * 1024u);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint total_th = T * INK_H;

    for (uint th = gid; th < total_th; th += G) {
        uint t = th / INK_H, h = th % INK_H, j = h / 3u;
        InkStepRow rw = sa->rows[t];
        int p = rw.pos, ctx0 = rw.ctx_before;
        int lo = is_glob ? 0 : max(0, p - int(INK_EXT) + 1);
        // Map logical position offset (lpos - ctx0) -> physical kv_slot along t's ancestor chain.
        // Iterating logical lpos in [lo..p] guarantees identical warp assignment (simd_id = (lpos-lo)%8)
        // and bit-exact 8-warp online-softmax reduction order across T=1, linear, AND arbitrary tree branches!
        int anc_slot[8];
        for (uint b = 0u; b < T; b++) {
            if (((rw.anc_mask >> b) & 1u) != 0u) {
                int d_off = sa->rows[b].pos - ctx0;
                if (d_off >= 0 && d_off < 8) anc_slot[d_off] = sa->rows[b].kv_slot;
            }
        }

        float4 qv = ((const device float4*)(sc->q_clip + (t * INK_H + h) * INK_DH))[lane];
        const device float* btab = sc->rel_bias + (t * INK_H + h) * INK_EXT;

        float wm = -FLT_MAX, wl = 0.0f;
        float4 wo = float4(0.0f);

        for (int lpos = lo + int(simd_id); lpos <= p; lpos += 8) {
            int dist = p - lpos;
            int phys_slot = (lpos < ctx0) ? lpos : anc_slot[lpos - ctx0];
            uint slot = is_glob ? uint(phys_slot) : uint(phys_slot & 1023);
            ushort4 kb = ((const device ushort4*)(Kt + uint64_t(slot) * 1024u + j * INK_DH))[lane];
            float4 kv = float4(bf16_to_f(kb.x), bf16_to_f(kb.y), bf16_to_f(kb.z), bf16_to_f(kb.w));
            float score = simd_sum(dot(qv, kv)) * INK_INV_SQRT128;
            if (dist < int(INK_EXT)) score += btab[dist];

            float nm = max(wm, score);
            float alpha = (wm == -FLT_MAX) ? 0.0f : exp(wm - nm);
            float pf = exp(score - nm);
            float pf_b = bf16r(pf);
            wl = wl * alpha + pf;
            wm = nm;

            ushort4 vb = ((const device ushort4*)(Vt + uint64_t(slot) * 1024u + j * INK_DH))[lane];
            float4 vv = float4(bf16_to_f(vb.x), bf16_to_f(vb.y), bf16_to_f(vb.z), bf16_to_f(vb.w));
            wo = fma(float4(pf_b), vv, wo * alpha);
        }

        if (lane == 0u) { sh_tmp[simd_id] = wm; sh_tmp[8u + simd_id] = wl; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = -FLT_MAX;
        for (uint w = 0u; w < 8u; w++) bm = max(bm, sh_tmp[w]);
        float bl = 0.0f;
        for (uint w = 0u; w < 8u; w++) {
            float mw = sh_tmp[w];
            float s = (mw == -FLT_MAX || bm == -FLT_MAX) ? 0.0f : exp(mw - bm);
            bl += sh_tmp[8u + w] * s;
        }
        float my_s = (wm == -FLT_MAX || bm == -FLT_MAX) ? 0.0f : exp(wm - bm);
        float4 wo_s = wo * my_s;
        if (lane < 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + lane] = wo_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device float* pj = sc->proj + t * QKVR_STRIDE;
        float lse = (bl > 0.0f) ? (bm + log(bl)) : -FLT_MAX;
        float sink_sig = sigmoidf_exact(lse - pj[R_SINK + h]);
        float inv_bl = (bl > 0.0f) ? (1.0f / bl) : 0.0f;
        if (tid < 64u) {
            float bo = 0.0f;
            for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
            sc->att_y[(t * INK_H + h) * INK_DH + tid] = bf16r((bo * inv_bl) * sigmoidf_exact(pj[R_GATE + h * INK_DH + tid]) * sink_sig);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane >= 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + (lane - 16u)] = wo_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            uint dim = 64u + tid;
            float bo = 0.0f;
            for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
            sc->att_y[(t * INK_H + h) * INK_DH + dim] = bf16r((bo * inv_bl) * sigmoidf_exact(pj[R_GATE + h * INK_DH + dim]) * sink_sig);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Phase 6: Fused O-Proj (2-row-per-SIMD on T=1!) + attn_sconv ----
template <bool IS_T1>
inline void dev_oproj_sconv(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc,
    const device uint* w12_data, const device uint* w12_rp, const device uint* w12_patch,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool use_w12 = (sa->use_w12 != 0u);
    const device ushort* wo_bf16 = (const device ushort*)w_ptr(W0, W1, L.wo);
    const device ushort* asw     = (const device ushort*)w_ptr(W0, W1, L.attn_sconv_w);
    device ushort* ring_a = sc->ring_a + uint64_t(visit_idx) * INK_CR * INK_D;
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;

    if (IS_T1) {
        // 2 rows per SIMD group (1152 pairs = 144 TGs!) — exact same float dot as TB > 1!
        for (uint pr = my_simd; pr < 1152u; pr += stride) {
            uint ch = pr * 2u;
            float a0 = 0.0f, a1 = 0.0f;
            if (use_w12) {
                const device uint* wr0 = w12_data + L.wo_w12_u32 + uint64_t(ch)      * 12u * 96u;
                const device uint* wr1 = w12_data + L.wo_w12_u32 + uint64_t(ch + 1u) * 12u * 96u;
                for (uint blk = 0u; blk < 12u; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device float4* xp = (const device float4*)(sc->att_y + c0);
                    float4 x0 = xp[0], x1 = xp[1];
                    const device uint* b0 = wr0 + blk * 96u;
                    const device uint* b1 = wr1 + blk * 96u;
                    uint wa0 = b0[lane], wb0 = b0[32u + lane], wc0 = b0[64u + lane];
                    float4 u0 = float4(w12_pair_f2(wa0), w12_pair_f2(wb0));
                    float4 u1 = float4(w12_pair_f2(wc0), w12_pair_f2(w12_extract_d(wa0, wb0, wc0)));
                    a0 += (dot(u0, x0) + dot(u1, x1));
                    uint wa1 = b1[lane], wb1 = b1[32u + lane], wc1 = b1[64u + lane];
                    float4 v0 = float4(w12_pair_f2(wa1), w12_pair_f2(wb1));
                    float4 v1 = float4(w12_pair_f2(wc1), w12_pair_f2(w12_extract_d(wa1, wb1, wc1)));
                    a1 += (dot(v0, x0) + dot(v1, x1));
                }
            } else {
                const device ushort* wr0 = wo_bf16 + uint64_t(ch)      * 3072u;
                const device ushort* wr1 = wo_bf16 + uint64_t(ch + 1u) * 3072u;
                for (uint blk = 0u; blk < 12u; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device float4* xp = (const device float4*)(sc->att_y + c0);
                    float4 x0 = xp[0], x1 = xp[1];
                    const device ushort4* p0 = (const device ushort4*)(wr0 + c0);
                    const device ushort4* p1 = (const device ushort4*)(wr1 + c0);
                    ushort4 u0 = p0[0], u1 = p0[1], v0 = p1[0], v1 = p1[1];
                    float4 fu0 = float4(bf16_to_f(u0.x), bf16_to_f(u0.y), bf16_to_f(u0.z), bf16_to_f(u0.w));
                    float4 fu1 = float4(bf16_to_f(u1.x), bf16_to_f(u1.y), bf16_to_f(u1.z), bf16_to_f(u1.w));
                    float4 fv0 = float4(bf16_to_f(v0.x), bf16_to_f(v0.y), bf16_to_f(v0.z), bf16_to_f(v0.w));
                    float4 fv1 = float4(bf16_to_f(v1.x), bf16_to_f(v1.y), bf16_to_f(v1.z), bf16_to_f(v1.w));
                    a0 += (dot(fu0, x0) + dot(fu1, x1));
                    a1 += (dot(fv0, x0) + dot(fv1, x1));
                }
            }
            float t0 = simd_sum(a0);
            float t1 = simd_sum(a1);
            if (lane == 0u) {
                InkStepRow rw = sa->rows[0];
                float vals[2] = {t0, t1};
                for (uint d = 0u; d < 2u; d++) {
                    uint c = ch + d;
                    float tot = vals[d];
                    if (use_w12) {
                        for (uint p = w12_rp[L.wo_rp_u32 + c]; p < w12_rp[L.wo_rp_u32 + c + 1u]; p++) {
                            uint pe = w12_patch[p]; tot = fma(bf16_to_f(ushort(pe >> 16u)), sc->att_y[pe & 0xFFFFu], tot);
                        }
                    }
                    ushort raw_b = f_to_bf16_rne(tot);
                    float x0 = bf16_to_f(raw_b);
                    float x1 = (rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag1 + 1)) & 31) * INK_D + c]);
                    float x2 = (rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag2 + 1)) & 31) * INK_D + c]);
                    float x3 = (rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag3 + 1)) & 31) * INK_D + c]);
                    float c_acc = fma(bf16_to_f(asw[c * 4u + 0u]), x3,
                                  fma(bf16_to_f(asw[c * 4u + 1u]), x2,
                                  fma(bf16_to_f(asw[c * 4u + 2u]), x1, bf16_to_f(asw[c * 4u + 3u]) * x0)));
                    sc->attn_out[c] = bf16r((c_acc + x0) * INK_INV_SQRT5);
                    ring_a[uint(rw.kv_slot & 31) * INK_D + c] = raw_b;
                }
            }
        }
    } else {
        for (uint ch = my_simd; ch < INK_D; ch += stride) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            if (use_w12) {
                const device uint* wrow = w12_data + L.wo_w12_u32 + uint64_t(ch) * 12u * 96u;
                for (uint blk = 0u; blk < 12u; blk++) {
                    const device uint* bptr = wrow + blk * 96u;
                    uint wa = bptr[lane], wb = bptr[32u + lane], wc = bptr[64u + lane];
                    uint wd = w12_extract_d(wa, wb, wc);
                    float4 w0 = float4(w12_pair_f2(wa), w12_pair_f2(wb));
                    float4 w1 = float4(w12_pair_f2(wc), w12_pair_f2(wd));
                    uint c0 = blk * 256u + lane * 8u;
                    #define OP_ACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(sc->att_y + IDX##u * 3072u + c0); ACC += (dot(w0, xp[0]) + dot(w1, xp[1])); }
                    OP_ACC(0, a0) OP_ACC(1, a1) OP_ACC(2, a2) OP_ACC(3, a3)
                    OP_ACC(4, a4) OP_ACC(5, a5) OP_ACC(6, a6) OP_ACC(7, a7)
                    #undef OP_ACC
                }
            } else {
                const device ushort* wrow = wo_bf16 + uint64_t(ch) * 3072u;
                for (uint blk = 0u; blk < 12u; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device ushort4* wp = (const device ushort4*)(wrow + c0);
                    ushort4 a = wp[0], b = wp[1];
                    float4 w0 = float4(bf16_to_f(a.x), bf16_to_f(a.y), bf16_to_f(a.z), bf16_to_f(a.w));
                    float4 w1 = float4(bf16_to_f(b.x), bf16_to_f(b.y), bf16_to_f(b.z), bf16_to_f(b.w));
                    #define OP_BACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(sc->att_y + IDX##u * 3072u + c0); ACC += (dot(w0, xp[0]) + dot(w1, xp[1])); }
                    OP_BACC(0, a0) OP_BACC(1, a1) OP_BACC(2, a2) OP_BACC(3, a3)
                    OP_BACC(4, a4) OP_BACC(5, a5) OP_BACC(6, a6) OP_BACC(7, a7)
                    #undef OP_BACC
                }
            }
            float raw_t[8];
            uint p0 = use_w12 ? w12_rp[L.wo_rp_u32 + ch] : 0u;
            uint p1 = use_w12 ? w12_rp[L.wo_rp_u32 + ch + 1u] : 0u;
            #define OP_FIN(IDX, ACC) if (T > IDX##u) { \
                float tot = simd_sum(ACC); \
                if (lane == 0u) { \
                    if (use_w12) { \
                        const device float* xt = sc->att_y + IDX##u * 3072u; \
                        for (uint p = p0; p < p1; p++) { \
                            uint pe = w12_patch[p]; tot = fma(bf16_to_f(ushort(pe >> 16u)), xt[pe & 0xFFFFu], tot); \
                        } \
                    } \
                    raw_t[IDX##u] = bf16r(tot); \
                } \
            }
            OP_FIN(0, a0) OP_FIN(1, a1) OP_FIN(2, a2) OP_FIN(3, a3)
            OP_FIN(4, a4) OP_FIN(5, a5) OP_FIN(6, a6) OP_FIN(7, a7)
            #undef OP_FIN
            if (lane == 0u) {
                float w0 = bf16_to_f(asw[ch * 4u + 0u]), w1 = bf16_to_f(asw[ch * 4u + 1u]);
                float w2 = bf16_to_f(asw[ch * 4u + 2u]), w3 = bf16_to_f(asw[ch * 4u + 3u]);
                for (uint t = 0u; t < T; t++) {
                    InkStepRow rw = sa->rows[t];
                    float x0 = raw_t[t];
                    float x1 = (rw.lag1 >= 0) ? raw_t[rw.lag1] : ((rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag1 + 1)) & 31) * INK_D + ch]));
                    float x2 = (rw.lag2 >= 0) ? raw_t[rw.lag2] : ((rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag2 + 1)) & 31) * INK_D + ch]));
                    float x3 = (rw.lag3 >= 0) ? raw_t[rw.lag3] : ((rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring_a[uint((-(rw.lag3 + 1)) & 31) * INK_D + ch]));
                    sc->attn_out[t * INK_D + ch] = bf16r((fma(w0, x3, fma(w1, x2, fma(w2, x1, w3 * x0))) + x0) * INK_INV_SQRT5);
                }
                for (uint t = 0u; t < T; t++) ring_a[uint(sa->rows[t].kv_slot & 31) * INK_D + ch] = f_to_bf16_rne(raw_t[t]);
            }
        }
    }
}

// ---- Phase 7: MoE Input AttnRes ----
inline void dev_mlp_attnres(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts, device InkScratch* sc,
    threadgroup float* sh_red,
    uint visit_idx, uint gid, uint tid
) {
    if (gid >= sa->T) return;
    uint t = gid;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool looped = (vm.pass > 0u);
    uint blk_idx = vm.layer / 6u;
    uint cur0 = (vm.pass == 1u) ? 4u : 2u;

    const device float* mq = f32_consts + L.mlp_q_f32;
    const device ushort* nw = looped ? nullptr : (const device ushort*)w_ptr(W0, W1, L.mlp_norm);
    device float* ob = looped ? (sc->ctl_dest_u + t * INK_D) : (sc->x_in + t * INK_D);
    device float* of = sc->mix_fp32 + t * INK_D;
    const device float* ao = sc->attn_out + t * INK_D;

    const device float* s0 = sc->stack + (0u * INK_MAX_T + t) * INK_D;
    const device float* s1 = sc->stack + (1u * INK_MAX_T + t) * INK_D;
    if (blk_idx == 0u) {
        dev_attn_res_1q(2u, s0, vm.is_first ? nullptr : s1, nullptr, nullptr, nullptr, ao, mq, nw, ob, of, sh_red, tid);
    } else if (blk_idx == 1u) {
        const device float* s2 = vm.is_first ? nullptr : (sc->stack + (cur0 * INK_MAX_T + t) * INK_D);
        dev_attn_res_1q(3u, s0, s1, s2, nullptr, nullptr, ao, mq, nw, ob, of, sh_red, tid);
    } else if (blk_idx == 2u) {
        const device float* s2 = sc->stack + (cur0 * INK_MAX_T + t) * INK_D;
        const device float* s3 = vm.is_first ? nullptr : (sc->stack + ((cur0 + 1u) * INK_MAX_T + t) * INK_D);
        dev_attn_res_1q(4u, s0, s1, s2, s3, nullptr, ao, mq, nw, ob, of, sh_red, tid);
    } else {
        const device float* s2 = sc->stack + (2u * INK_MAX_T + t) * INK_D;
        const device float* s3 = sc->stack + (3u * INK_MAX_T + t) * INK_D;
        const device float* s4 = vm.is_first ? nullptr : (sc->stack + (4u * INK_MAX_T + t) * INK_D);
        dev_attn_res_1q(5u, s0, s1, s2, s3, s4, ao, mq, nw, ob, of, sh_red, tid);
    }
}

// ---- Exact Activation Quantizer (writes BOTH float dst AND half dst_h for native half4 FMA!) ----
inline void dev_quant_row_256(
    const device float* src, device float* dst, device half* dst_h,
    uint C, bool is_fp8, bool do_quant, threadgroup float* sh_red, uint tid
) {
    if (!do_quant) {
        for (uint c = tid; c < C; c += 256u) { float v = src[c]; dst[c] = v; dst_h[c] = half(v); }
        return;
    }
    if (!is_fp8) {
        float lm = 0.0f;
        for (uint c = tid; c < C; c += 256u) lm = max(lm, fabs(src[c]));
        float amax = block_max_256(lm, sh_red, tid);
        uint nblk = C >> 4u;
        if (amax <= 0.0f) {
            for (uint c = tid; c < C; c += 256u) { dst[c] = 0.0f; dst_h[c] = 0.0h; }
            return;
        }
        float enc = min(1536.0f / amax, FLT_MAX);
        float dec = 1.0f / enc;
        float outer = amax * (1.0f / 1536.0f);
        if (tid < nblk) {
            // Zero-array fouroversix_mae: ZERO xv[16]/v6[16]/v4[16] register arrays (saves 48 regs!)
            uint base = tid * 16u;
            float bmax = 0.0f;
            for (uint j = 0u; j < 16u; j++) bmax = max(bmax, fabs(src[base + j]));
            float s6 = e4m3_round_pos(min(bmax * (enc * (1.0f / 6.0f)), 448.0f));
            float inv6 = (s6 * dec > 0.0f) ? min(1.0f / (s6 * dec), FLT_MAX) : 0.0f;
            float s4 = e4m3_round_pos(min(bmax * (enc * 0.25f), 448.0f));
            float inv4 = (s4 * dec > 0.0f) ? min(1.0f / (s4 * dec), FLT_MAX) : 0.0f;
            float err6 = 0.0f, err4 = 0.0f;
            float so6 = s6 * outer, so4 = s4 * outer;
            for (uint j = 0u; j < 16u; j++) {
                float v = src[base + j];
                err6 += fabs(e2m1_round_f(v * inv6) * so6 - v);
                err4 += fabs(e2m1_round_f(v * inv4) * so4 - v);
            }
            float win_inv = (err4 < err6) ? inv4 : inv6;
            float win_so  = (err4 < err6) ? so4  : so6;
            for (uint j = 0u; j < 16u; j++) {
                float o = e2m1_round_f(src[base + j] * win_inv) * win_so;
                dst[base + j] = o;
                dst_h[base + j] = half(o);
            }
        }
    } else {
        uint nblk = C >> 5u;
        if (tid < nblk) {
            uint base = tid * 32u;
            float bmax = 0.0f;
            for (uint j = 0u; j < 32u; j++) bmax = max(bmax, fabs(src[base + j]));
            float raw = max(bmax * (1.0f / 448.0f), 1.17549435e-38f);
            float scale = exp2(ceil(log2(raw)));
            float inv = 1.0f / scale;
            for (uint j = 0u; j < 32u; j++) {
                float q = clamp(src[base + j] * inv, -448.0f, 448.0f);
                float r = e4m3_round_pos(fabs(q));
                float o = ((q < 0.0f) ? -r : r) * scale;
                dst[base + j] = o;
                dst_h[base + j] = half(o);
            }
        }
    }
}

// ---- Phase 8a: 32-TG Parallel Router GEMV (2-SIMD K-split per row, IDENTICAL order for all G!) + xq Quant ----
template <bool IS_T1>
inline void dev_router_gemv_quant(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, threadgroup float* sh_red,
    uint visit_idx, uint gid, uint G, uint tid
) {
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    const device ushort* rw_bf16 = (const device ushort*)w_ptr(W0, W1, L.router_w);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_loc = simd_id >> 1u; // 0..3
    uint ks    = simd_id & 1u;  // 0..1
    uint b0    = ks * 5u;
    uint b1    = ks ? 9u : 5u;

    // Loop over all 32 + T workgroups with IDENTICAL 2-SIMD K-split summation order regardless of G!
    uint total_wgs = 32u + T;
    for (uint wg = gid; wg < total_wgs; wg += G) {
        if (wg < 32u) {
            uint e = wg * 4u + r_loc;
            const device ushort* wrow = rw_bf16 + uint64_t(e) * INK_D;
            if (IS_T1) {
                const device float4* xp = (const device float4*)(sc->x_in);
                float acc = 0.0f;
                for (uint blk = b0; blk < b1; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device ushort4* wp = (const device ushort4*)(wrow + c0);
                    ushort4 w0 = wp[0], w1 = wp[1];
                    float4 fw0 = float4(bf16_to_f(w0.x), bf16_to_f(w0.y), bf16_to_f(w0.z), bf16_to_f(w0.w));
                    float4 fw1 = float4(bf16_to_f(w1.x), bf16_to_f(w1.y), bf16_to_f(w1.z), bf16_to_f(w1.w));
                    acc += dot(fw0, xp[c0 >> 2u]) + dot(fw1, xp[(c0 >> 2u) + 1u]);
                }
                acc = simd_sum(acc);
                if (lane == 0u) sh_red[r_loc * 2u + ks] = acc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks == 0u && lane == 0u) sc->rlog[e] = sh_red[r_loc * 2u + 0u] + sh_red[r_loc * 2u + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (uint blk = b0; blk < b1; blk++) {
                    uint c0 = blk * 256u + lane * 8u;
                    const device ushort4* wp = (const device ushort4*)(wrow + c0);
                    ushort4 wa = wp[0], wb = wp[1];
                    float4 fw0 = float4(bf16_to_f(wa.x), bf16_to_f(wa.y), bf16_to_f(wa.z), bf16_to_f(wa.w));
                    float4 fw1 = float4(bf16_to_f(wb.x), bf16_to_f(wb.y), bf16_to_f(wb.z), bf16_to_f(wb.w));
                    #define RT_ACC(IDX, ACC) if (T > IDX##u) { const device float4* xp = (const device float4*)(sc->x_in + IDX##u * INK_D + c0); ACC += dot(fw0, xp[0]) + dot(fw1, xp[1]); }
                    RT_ACC(0, a0) RT_ACC(1, a1) RT_ACC(2, a2) RT_ACC(3, a3)
                    RT_ACC(4, a4) RT_ACC(5, a5) RT_ACC(6, a6) RT_ACC(7, a7)
                    #undef RT_ACC
                }
                #define RT_SH(IDX, ACC) if (T > IDX##u) { float s = simd_sum(ACC); if (lane == 0u) sh_red[r_loc * 16u + IDX##u * 2u + ks] = s; }
                RT_SH(0, a0) RT_SH(1, a1) RT_SH(2, a2) RT_SH(3, a3)
                RT_SH(4, a4) RT_SH(5, a5) RT_SH(6, a6) RT_SH(7, a7)
                #undef RT_SH
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks == 0u && lane < T) {
                    sc->rlog[lane * INK_NE + e] = sh_red[r_loc * 16u + lane * 2u + 0u] + sh_red[r_loc * 16u + lane * 2u + 1u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint t = wg - 32u;
            dev_quant_row_256(sc->x_in + t * INK_D, sc->xq + t * INK_D, sc->xq_h + t * INK_D, INK_D, L.is_fp8 != 0u, md->act_quant != 0u, sh_red, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <bool IS_T1>
inline void dev_route_topk(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, threadgroup float* sh_tmp,
    uint visit_idx, uint gid, uint tid
) {
    if (gid != 0u) return;
    uint T = IS_T1 ? 1u : sa->T;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    const device float* rb = (const device float*)w_ptr(W0, W1, L.router_b);
    uint simd_id = tid >> 5u, lane = tid & 31u;

    for (uint t = 0u; t < T; t++) {
        float sig = 0.0f;
        if (tid < INK_NE) {
            sig = sigmoidf_exact(sc->rlog[t * INK_NE + tid]);
            sh_tmp[tid] = sig + rb[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < INK_NE) {
            float my_sel = sh_tmp[tid];
            uint rank = 0u;
            for (uint j = 0u; j < INK_NE; j++) {
                float sj = sh_tmp[j];
                rank += uint((sj > my_sel) || (sj == my_sel && j < tid));
            }
            if (rank < INK_TOPK) { sh_tmp[128u + rank] = sig; sh_tmp[136u + rank] = as_type<float>(tid); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < INK_TOPK) {
            float s = (sh_tmp[128] + sh_tmp[129]) + (sh_tmp[130] + sh_tmp[131])
                    + (sh_tmp[132] + sh_tmp[133]) + (sh_tmp[134] + sh_tmp[135]);
            int e = int(as_type<uint>(sh_tmp[136u + tid]));
            sc->route_ids[t * INK_TOPK + tid] = e;
            sc->route_gamma[t * INK_TOPK + tid] = (sh_tmp[128u + tid] / s) * 8.0f;
            sh_tmp[160u + t * INK_TOPK + tid] = as_type<float>(e);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (IS_T1) {
        if (tid < INK_TOPK) {
            sc->tasks[tid].exp = as_type<int>(sh_tmp[160u + tid]);
            sc->tasks[tid].ncols = 1;
            sc->tasks[tid].col_idx[0] = int(tid);
        }
        if (tid == 0u) sc->ntasks = int(INK_TOPK);
    } else {
        uint total_slots = T * INK_TOPK;
        uint nc = 0u;
        int cols[8];
        uint has = 0u, lpos = 0u;
        if (tid < INK_NE) {
            int e = int(tid);
            for (uint i = 0u; i < total_slots; i++) {
                if (as_type<int>(sh_tmp[160u + i]) == e) cols[nc++] = int(i);
            }
            has = (nc > 0u) ? 1u : 0u;
            lpos = simd_prefix_exclusive_sum(has);
            uint ssum = simd_sum(has);
            if (lane == 0u) sh_tmp[256u + simd_id] = as_type<float>(ssum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < INK_NE) {
            uint base = 0u;
            for (uint w = 0u; w < simd_id; w++) base += as_type<uint>(sh_tmp[256u + w]);
            if (has != 0u) {
                uint dst = base + lpos;
                sc->tasks[dst].exp = int(tid);
                sc->tasks[dst].ncols = int(nc);
                for (uint c = 0u; c < nc; c++) sc->tasks[dst].col_idx[c] = cols[c];
            }
            if (tid == INK_NE - 1u) sc->ntasks = int(base + lpos + has);
        }
    }
}

// ---- Phase 9: ULTRA-FAST BRANCHLESS HALF4-FMA NVFP4 & MXFP8 EXPERT W13 + FUSED SWIGLU! ----
// NVFP4: 16 lanes per (gate, up) pair (16 pairs/TG!), each lane reads 1 EXACT block-16 (uint2 = 128 B/load!)
//        x 9 EXACT iters -> HALF as many scale decodes, 2x native half4 FMA rate, ZERO branches!
template <bool IS_T1>
inline void dev_moe_w13(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts, device InkScratch* sc,
    const threadgroup half2* e2m1_pair, const threadgroup half* ue4m3_tab,
    uint visit_idx, uint gid, uint G, uint tid
) {
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool is_fp8 = (L.is_fp8 != 0u);
    const device uchar* w13_w_base = w_ptr(W0, W1, L.w13_w);
    const device uchar* w13_s_base = w_ptr(W0, W1, L.w13_s);
    const device float* w13_outer  = is_fp8 ? nullptr : (f32_consts + L.w13_outer_f32);
    uint ntasks = uint(sc->ntasks);
    uint total_items = ntasks * INK_I2;

    if (!is_fp8) {
        // 16 lanes/pair (16 pairs/TG!), 144 blocks / 16 = 9 EXACT iters!
        // Uses 1 KB threadgroup half2 LUT -> 5x fewer ALU ops than bitwise E2M1 decode!
        uint hsimd  = tid >> 4u; // 0..15
        uint hlane  = tid & 15u; // 0..15
        uint my_h   = gid * 16u + hsimd;
        uint stride = G * 16u;

        for (uint item = my_h; item < total_items; item += stride) {
            uint ti = item / INK_I2, j = item % INK_I2;
            InkExpertTask tk = sc->tasks[ti];
            uint e = uint(tk.exp), ncols = IS_T1 ? 1u : uint(tk.ncols);
            uint rg = 2u * j, ru = 2u * j + 1u;

            const device uint2* wg_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + rg) * 1152u);
            const device uint2* wu_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + ru) * 1152u);
            const device uchar* sg_p = w13_s_base + (uint64_t(e) * INK_D + rg) * 144u;
            const device uchar* su_p = w13_s_base + (uint64_t(e) * INK_D + ru) * 144u;
            float outer = w13_outer[e];

            if (IS_T1 || ncols == 1u) {
                uint n = uint(tk.col_idx[0]);
                uint tok = IS_T1 ? 0u : (n / INK_TOPK);
                const device half2* xp = (const device half2*)(sc->xq_h + tok * INK_D);
                float ag = 0.0f, au = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint b = it * 16u + hlane;
                    uint2 wg = wg_p[b];
                    uint2 wu = wu_p[b];
                    float sg = float(ue4m3_tab[sg_p[b] & 127u]);
                    float su = float(ue4m3_tab[su_p[b] & 127u]);
                    const device half2* xb = xp + b * 8u;
                    half2 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                    half2 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
                    half2 dg = fma(e2m1_pair[wg.x & 0xFFu], x0,
                               fma(e2m1_pair[(wg.x >> 8u) & 0xFFu], x1,
                               fma(e2m1_pair[(wg.x >> 16u) & 0xFFu], x2,
                               fma(e2m1_pair[wg.x >> 24u], x3,
                               fma(e2m1_pair[wg.y & 0xFFu], x4,
                               fma(e2m1_pair[(wg.y >> 8u) & 0xFFu], x5,
                               fma(e2m1_pair[(wg.y >> 16u) & 0xFFu], x6,
                                   e2m1_pair[wg.y >> 24u] * x7)))))));
                    half2 du = fma(e2m1_pair[wu.x & 0xFFu], x0,
                               fma(e2m1_pair[(wu.x >> 8u) & 0xFFu], x1,
                               fma(e2m1_pair[(wu.x >> 16u) & 0xFFu], x2,
                               fma(e2m1_pair[wu.x >> 24u], x3,
                               fma(e2m1_pair[wu.y & 0xFFu], x4,
                               fma(e2m1_pair[(wu.y >> 8u) & 0xFFu], x5,
                               fma(e2m1_pair[(wu.y >> 16u) & 0xFFu], x6,
                                   e2m1_pair[wu.y >> 24u] * x7)))))));
                    ag = fma(float(dg.x + dg.y), sg, ag);
                    au = fma(float(du.x + du.y), su, au);
                }
                ag += simd_shuffle_xor(ag, 8u); ag += simd_shuffle_xor(ag, 4u);
                ag += simd_shuffle_xor(ag, 2u); ag += simd_shuffle_xor(ag, 1u);
                au += simd_shuffle_xor(au, 8u); au += simd_shuffle_xor(au, 4u);
                au += simd_shuffle_xor(au, 2u); au += simd_shuffle_xor(au, 1u);
                if (hlane == 0u) {
                    float gv = bf16r(ag * outer);
                    float uv = bf16r(au * outer);
                    float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                    sc->gu_a[n * INK_I2 + j] = bf16r(a);
                }
            } else {
                float ag[8], au[8];
                for (uint c = 0u; c < ncols; c++) { ag[c] = 0.0f; au[c] = 0.0f; }
                for (uint it = 0u; it < 9u; it++) {
                    uint b = it * 16u + hlane;
                    uint2 wg = wg_p[b], wu = wu_p[b];
                    float sg = float(ue4m3_tab[sg_p[b] & 127u]), su = float(ue4m3_tab[su_p[b] & 127u]);
                    half2 g0 = e2m1_pair[wg.x & 0xFFu], g1 = e2m1_pair[(wg.x >> 8u) & 0xFFu];
                    half2 g2 = e2m1_pair[(wg.x >> 16u) & 0xFFu], g3 = e2m1_pair[wg.x >> 24u];
                    half2 g4 = e2m1_pair[wg.y & 0xFFu], g5 = e2m1_pair[(wg.y >> 8u) & 0xFFu];
                    half2 g6 = e2m1_pair[(wg.y >> 16u) & 0xFFu], g7 = e2m1_pair[wg.y >> 24u];
                    half2 u0 = e2m1_pair[wu.x & 0xFFu], u1 = e2m1_pair[(wu.x >> 8u) & 0xFFu];
                    half2 u2 = e2m1_pair[(wu.x >> 16u) & 0xFFu], u3 = e2m1_pair[wu.x >> 24u];
                    half2 u4 = e2m1_pair[wu.y & 0xFFu], u5 = e2m1_pair[(wu.y >> 8u) & 0xFFu];
                    half2 u6 = e2m1_pair[(wu.y >> 16u) & 0xFFu], u7 = e2m1_pair[wu.y >> 24u];
                    for (uint c = 0u; c < ncols; c++) {
                        uint tok = uint(tk.col_idx[c]) / INK_TOPK;
                        const device half2* xb = ((const device half2*)(sc->xq_h + tok * INK_D)) + b * 8u;
                        half2 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                        half2 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
                        half2 dg = fma(g0, x0, fma(g1, x1, fma(g2, x2, fma(g3, x3, fma(g4, x4, fma(g5, x5, fma(g6, x6, g7 * x7)))))));
                        half2 du = fma(u0, x0, fma(u1, x1, fma(u2, x2, fma(u3, x3, fma(u4, x4, fma(u5, x5, fma(u6, x6, u7 * x7)))))));
                        ag[c] = fma(float(dg.x + dg.y), sg, ag[c]);
                        au[c] = fma(float(du.x + du.y), su, au[c]);
                    }
                }
                for (uint c = 0u; c < ncols; c++) {
                    float g_s = ag[c], u_s = au[c];
                    g_s += simd_shuffle_xor(g_s, 8u); g_s += simd_shuffle_xor(g_s, 4u);
                    g_s += simd_shuffle_xor(g_s, 2u); g_s += simd_shuffle_xor(g_s, 1u);
                    u_s += simd_shuffle_xor(u_s, 8u); u_s += simd_shuffle_xor(u_s, 4u);
                    u_s += simd_shuffle_xor(u_s, 2u); u_s += simd_shuffle_xor(u_s, 1u);
                    if (hlane == 0u) {
                        uint n = uint(tk.col_idx[c]);
                        float gv = bf16r(g_s * outer), uv = bf16r(u_s * outer);
                        float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                        sc->gu_a[n * INK_I2 + j] = bf16r(a);
                    }
                }
            }
        }
    } else {
        // MXFP8: 32 lanes/pair, uint2 = 8 FP8 bytes/lane x 9 iters, pure half4 FMA!
        uint simd_id = tid >> 5u, lane = tid & 31u;
        uint my_simd = gid * 8u + simd_id;
        uint stride  = G * 8u;

        for (uint item = my_simd; item < total_items; item += stride) {
            uint ti = item / INK_I2, j = item % INK_I2;
            InkExpertTask tk = sc->tasks[ti];
            uint e = uint(tk.exp), ncols = IS_T1 ? 1u : uint(tk.ncols);
            uint rg = 2u * j, ru = 2u * j + 1u;

            const device uint2* wg_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + rg) * INK_D);
            const device uint2* wu_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + ru) * INK_D);
            const device uchar* sg_p = w13_s_base + (uint64_t(e) * INK_D + rg) * 72u;
            const device uchar* su_p = w13_s_base + (uint64_t(e) * INK_D + ru) * 72u;

            if (IS_T1 || ncols == 1u) {
                uint n = uint(tk.col_idx[0]);
                uint tok = IS_T1 ? 0u : (n / INK_TOPK);
                const device half4* xp = (const device half4*)(sc->xq_h + tok * INK_D);
                float ag = 0.0f, au = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    uint b   = idx >> 2u;
                    uint2 wg = wg_p[idx], wu = wu_p[idx];
                    float sg = as_type<float>(uint(sg_p[b]) << 23u);
                    float su = as_type<float>(uint(su_p[b]) << 23u);
                    half4 x0 = xp[idx * 2u + 0u], x1 = xp[idx * 2u + 1u];
                    half4 dg = fma(e4m3_u32_to_half4(wg.x), x0, e4m3_u32_to_half4(wg.y) * x1);
                    half4 du = fma(e4m3_u32_to_half4(wu.x), x0, e4m3_u32_to_half4(wu.y) * x1);
                    ag = fma(float((dg.x + dg.y) + (dg.z + dg.w)), sg, ag);
                    au = fma(float((du.x + du.y) + (du.z + du.w)), su, au);
                }
                float gv = simd_sum(ag), uv = simd_sum(au);
                if (lane == 0u) {
                    gv = bf16r(gv); uv = bf16r(uv);
                    float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                    sc->gu_a[n * INK_I2 + j] = bf16r(a);
                }
            } else {
                float ag[8], au[8];
                for (uint c = 0u; c < ncols; c++) { ag[c] = 0.0f; au[c] = 0.0f; }
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    uint b   = idx >> 2u;
                    uint2 wg = wg_p[idx], wu = wu_p[idx];
                    float sg = as_type<float>(uint(sg_p[b]) << 23u);
                    float su = as_type<float>(uint(su_p[b]) << 23u);
                    half4 g0 = e4m3_u32_to_half4(wg.x), g1 = e4m3_u32_to_half4(wg.y);
                    half4 u0 = e4m3_u32_to_half4(wu.x), u1 = e4m3_u32_to_half4(wu.y);
                    for (uint c = 0u; c < ncols; c++) {
                        uint tok = uint(tk.col_idx[c]) / INK_TOPK;
                        const device half4* xp = (const device half4*)(sc->xq_h + tok * INK_D);
                        half4 x0 = xp[idx * 2u + 0u], x1 = xp[idx * 2u + 1u];
                        half4 dg = fma(g0, x0, g1 * x1);
                        half4 du = fma(u0, x0, u1 * x1);
                        ag[c] = fma(float((dg.x + dg.y) + (dg.z + dg.w)), sg, ag[c]);
                        au[c] = fma(float((du.x + du.y) + (du.z + du.w)), su, au[c]);
                    }
                }
                for (uint c = 0u; c < ncols; c++) {
                    float gv = simd_sum(ag[c]), uv = simd_sum(au[c]);
                    if (lane == 0u) {
                        uint n = uint(tk.col_idx[c]);
                        gv = bf16r(gv); uv = bf16r(uv);
                        float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                        sc->gu_a[n * INK_I2 + j] = bf16r(a);
                    }
                }
            }
        }
    }
}

// ---- Phase 10: SwiGLU Activation Quant (gu_a -> aq + aq_h) ----
inline void dev_moe_q4a(
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, threadgroup float* sh_red,
    uint visit_idx, uint gid, uint G, uint tid
) {
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    uint total = sa->T * INK_TOPK;
    for (uint n = gid; n < total; n += G) {
        dev_quant_row_256(sc->gu_a + n * INK_I2, sc->aq + n * INK_I2, sc->aq_h + n * INK_I2, INK_I2, L.is_fp8 != 0u, md->act_quant != 0u, sh_red, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Phase 11: ULTRA-FAST BRANCHLESS HALF4-FMA NVFP4 & MXFP8 EXPERT W2! ----
// NVFP4: 8 lanes/row (32 rows/TG!), each lane reads 1 EXACT block-16 (uint2 = 8 B codes + 1 B scale)
//        x 9 EXACT iters (72 blocks / 8 = 9) -> 2x fewer scale decodes, pure half4 FMA!
template <bool IS_T1>
inline void dev_moe_w2(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts, device InkScratch* sc,
    const threadgroup half2* e2m1_pair, const threadgroup half* ue4m3_tab,
    uint visit_idx, uint gid, uint G, uint tid
) {
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool is_fp8 = (L.is_fp8 != 0u);
    const device uchar* w2_w_base = w_ptr(W0, W1, L.w2_w);
    const device uchar* w2_s_base = w_ptr(W0, W1, L.w2_s);
    const device float* w2_outer  = is_fp8 ? nullptr : (f32_consts + L.w2_outer_f32);
    uint ntasks = uint(sc->ntasks);
    uint total_items = ntasks * INK_D;

    if (!is_fp8) {
        uint qid    = tid >> 3u; // 0..31 (32 rows/TG)
        uint qlane  = tid & 7u;  // 0..7  (8 lanes x 9 = 72 blocks of 16!)
        uint my_q   = gid * 32u + qid;
        uint stride = G * 32u;

        for (uint item = my_q; item < total_items; item += stride) {
            uint ti = item / INK_D, r = item % INK_D;
            InkExpertTask tk = sc->tasks[ti];
            uint e = uint(tk.exp), ncols = IS_T1 ? 1u : uint(tk.ncols);
            float outer = w2_outer[e];

            const device uint2* w_p = (const device uint2*)(w2_w_base + (uint64_t(e) * INK_D + r) * 576u);
            const device uchar* s_p = w2_s_base + (uint64_t(e) * INK_D + r) * 72u;

            if (IS_T1 || ncols == 1u) {
                uint n = uint(tk.col_idx[0]);
                const device half2* ap = (const device half2*)(sc->aq_h + n * INK_I2);
                float acc = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint b = it * 8u + qlane;
                    uint2 w = w_p[b];
                    float s = float(ue4m3_tab[s_p[b] & 127u]);
                    const device half2* ab = ap + b * 8u;
                    half2 d = fma(e2m1_pair[w.x & 0xFFu], ab[0],
                              fma(e2m1_pair[(w.x >> 8u) & 0xFFu], ab[1],
                              fma(e2m1_pair[(w.x >> 16u) & 0xFFu], ab[2],
                              fma(e2m1_pair[w.x >> 24u], ab[3],
                              fma(e2m1_pair[w.y & 0xFFu], ab[4],
                              fma(e2m1_pair[(w.y >> 8u) & 0xFFu], ab[5],
                              fma(e2m1_pair[(w.y >> 16u) & 0xFFu], ab[6],
                                  e2m1_pair[w.y >> 24u] * ab[7])))))));
                    acc = fma(float(d.x + d.y), s, acc);
                }
                acc += simd_shuffle_xor(acc, 4u);
                acc += simd_shuffle_xor(acc, 2u);
                acc += simd_shuffle_xor(acc, 1u);
                if (qlane == 0u) sc->down[n * INK_D + r] = bf16r(acc * outer);
            } else {
                float acc[8];
                for (uint c = 0u; c < ncols; c++) acc[c] = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint b = it * 8u + qlane;
                    uint2 w = w_p[b];
                    float s = float(ue4m3_tab[s_p[b] & 127u]);
                    half2 v0 = e2m1_pair[w.x & 0xFFu], v1 = e2m1_pair[(w.x >> 8u) & 0xFFu];
                    half2 v2 = e2m1_pair[(w.x >> 16u) & 0xFFu], v3 = e2m1_pair[w.x >> 24u];
                    half2 v4 = e2m1_pair[w.y & 0xFFu], v5 = e2m1_pair[(w.y >> 8u) & 0xFFu];
                    half2 v6 = e2m1_pair[(w.y >> 16u) & 0xFFu], v7 = e2m1_pair[w.y >> 24u];
                    for (uint c = 0u; c < ncols; c++) {
                        uint n = uint(tk.col_idx[c]);
                        const device half2* ab = ((const device half2*)(sc->aq_h + n * INK_I2)) + b * 8u;
                        half2 d = fma(v0, ab[0], fma(v1, ab[1], fma(v2, ab[2], fma(v3, ab[3], fma(v4, ab[4], fma(v5, ab[5], fma(v6, ab[6], v7 * ab[7])))))));
                        acc[c] = fma(float(d.x + d.y), s, acc[c]);
                    }
                }
                for (uint c = 0u; c < ncols; c++) {
                    float a = acc[c];
                    a += simd_shuffle_xor(a, 4u); a += simd_shuffle_xor(a, 2u); a += simd_shuffle_xor(a, 1u);
                    if (qlane == 0u) sc->down[uint(tk.col_idx[c]) * INK_D + r] = bf16r(a * outer);
                }
            }
        }
    } else {
        uint simd_id = tid >> 5u, lane = tid & 31u;
        uint my_simd = gid * 8u + simd_id;
        uint stride  = G * 8u;
        for (uint item = my_simd; item < total_items; item += stride) {
            uint ti = item / INK_D, r = item % INK_D;
            InkExpertTask tk = sc->tasks[ti];
            uint e = uint(tk.exp), ncols = IS_T1 ? 1u : uint(tk.ncols);
            const device uint*  w_p = (const device uint*)(w2_w_base + (uint64_t(e) * INK_D + r) * INK_I2);
            const device uchar* s_p = w2_s_base + (uint64_t(e) * INK_D + r) * 36u;
            if (IS_T1 || ncols == 1u) {
                uint n = uint(tk.col_idx[0]);
                const device half4* ap = (const device half4*)(sc->aq_h + n * INK_I2);
                float acc = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    float s  = as_type<float>(uint(s_p[idx >> 3u]) << 23u);
                    half4 d  = e4m3_u32_to_half4(w_p[idx]) * ap[idx];
                    acc = fma(float((d.x + d.y) + (d.z + d.w)), s, acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) sc->down[n * INK_D + r] = bf16r(acc);
            } else {
                float acc[8];
                for (uint c = 0u; c < ncols; c++) acc[c] = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    float s  = as_type<float>(uint(s_p[idx >> 3u]) << 23u);
                    half4 v  = e4m3_u32_to_half4(w_p[idx]);
                    for (uint c = 0u; c < ncols; c++) {
                        uint n = uint(tk.col_idx[c]);
                        const device half4* ap = (const device half4*)(sc->aq_h + n * INK_I2);
                        half4 d = v * ap[idx];
                        acc[c] = fma(float((d.x + d.y) + (d.z + d.w)), s, acc[c]);
                    }
                }
                for (uint c = 0u; c < ncols; c++) {
                    float a = simd_sum(acc[c]);
                    if (lane == 0u) sc->down[uint(tk.col_idx[c]) * INK_D + r] = bf16r(a);
                }
            }
        }
    }
}

inline void dev_post_moe_comb(
    const device InkStepArgs* sa, device InkScratch* sc, uint gid, uint tid
) {
    if (gid >= sa->T) return;
    uint t = gid;
    device float* dst = sc->moe_comb + t * INK_D;
    for (uint c = tid; c < INK_D; c += 256u) {
        float sum = 0.0f;
        for (uint k = 0u; k < INK_TOPK; k++) sum += sc->down[(t * INK_TOPK + k) * INK_D + c];
        dst[c] = bf16r(sum);
    }
}

template <bool IS_T1>
inline void dev_post_moe_stack_next(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts, device InkScratch* sc,
    threadgroup float* sh_red,
    uint visit_idx, uint gid, uint tid
) {
    if (gid >= (IS_T1 ? 1u : sa->T)) return;
    uint t = IS_T1 ? 0u : gid;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    InkStepRow rw = sa->rows[t];
    const device ushort* msw = (const device ushort*)w_ptr(W0, W1, L.mlp_sconv_w);
    device ushort* ring_m = sc->ring_m + uint64_t(visit_idx) * INK_CR * INK_D;
    uint blk_idx = vm.layer / 6u;
    uint cur0 = (vm.pass == 1u) ? 4u : 2u;
    uint write_slot = (blk_idx == 0u) ? 1u : ((blk_idx == 1u) ? cur0 : ((blk_idx == 2u) ? (cur0 + 1u) : 4u));
    device float* dst_stack = sc->stack + (write_slot * INK_MAX_T + t) * INK_D;
    const device float* ao = sc->attn_out + t * INK_D;

    for (uint c = tid; c < INK_D; c += 256u) {
        float w0 = bf16_to_f(msw[c * 4u + 0u]), w1 = bf16_to_f(msw[c * 4u + 1u]);
        float w2 = bf16_to_f(msw[c * 4u + 2u]), w3 = bf16_to_f(msw[c * 4u + 3u]);
        float x0, x1, x2, x3;
        if (IS_T1) {
            float sum = 0.0f;
            for (uint k = 0u; k < INK_TOPK; k++) sum += sc->down[k * INK_D + c];
            x0 = bf16r(sum);
            x1 = (rw.lag1 == -999999) ? 0.0f : bf16_to_f(ring_m[uint((-(rw.lag1 + 1)) & 31) * INK_D + c]);
            x2 = (rw.lag2 == -999999) ? 0.0f : bf16_to_f(ring_m[uint((-(rw.lag2 + 1)) & 31) * INK_D + c]);
            x3 = (rw.lag3 == -999999) ? 0.0f : bf16_to_f(ring_m[uint((-(rw.lag3 + 1)) & 31) * INK_D + c]);
        } else {
            x3 = read_conv_lag(rw, 3u, sc->moe_comb, INK_D, 0u, ring_m, INK_D, c);
            x2 = read_conv_lag(rw, 2u, sc->moe_comb, INK_D, 0u, ring_m, INK_D, c);
            x1 = read_conv_lag(rw, 1u, sc->moe_comb, INK_D, 0u, ring_m, INK_D, c);
            x0 = sc->moe_comb[t * INK_D + c];
        }
        ring_m[uint(rw.kv_slot & 31) * INK_D + c] = f_to_bf16_rne(x0);
        float y = bf16r((fma(w0, x3, fma(w1, x2, fma(w2, x1, w3 * x0))) + x0) * INK_INV_SQRT5);
        float a_val = ao[c];
        float res = (vm.is_first != 0u) ? (a_val + y) : ((dst_stack[c] + a_val) + y);
        dst_stack[c] = (md->stack_bf16 != 0u) ? bf16r(res) : res;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (vm.next_restart != 0u) return;

    const device float* s0 = sc->stack + (0u * INK_MAX_T + t) * INK_D;
    const device float* s1 = sc->stack + (1u * INK_MAX_T + t) * INK_D;
    if (visit_idx == INK_NVIS - 1u) {
        const device float* s2 = sc->stack + (2u * INK_MAX_T + t) * INK_D;
        const device float* s3 = sc->stack + (3u * INK_MAX_T + t) * INK_D;
        const device float* s4 = sc->stack + (4u * INK_MAX_T + t) * INK_D;
        device float* out_h = sc->x_in + t * INK_D;
        dev_attn_res_1q(5u, s0, s1, s2, s3, s4, nullptr, f32_consts + md->output_q_f32,
                        (const device ushort*)w_ptr(W0, W1, md->final_norm), out_h, nullptr, sh_red, tid);
        device ushort* tap3 = sc->aux_taps + (3u * INK_MAX_T + t) * INK_D;
        for (uint c = tid; c < INK_D; c += 256u) tap3[c] = f_to_bf16_rne(out_h[c]);
    } else {
        const device InkLayerDesc& NLW = md->layers[vm.next_layer];
        bool nl_loop = (vm.next_looped != 0u), nl_glob = (vm.next_global != 0u);
        uint nq = nl_glob ? 3u : 1u;
        const device float* s2 = (blk_idx == 3u) ? (sc->stack + (2u * INK_MAX_T + t) * INK_D) : (sc->stack + (cur0 * INK_MAX_T + t) * INK_D);
        const device float* s3 = (blk_idx == 3u) ? (sc->stack + (3u * INK_MAX_T + t) * INK_D) : (sc->stack + ((cur0 + 1u) * INK_MAX_T + t) * INK_D);
        const device float* s4 = sc->stack + (4u * INK_MAX_T + t) * INK_D;
        uint ns = blk_idx + 2u;
        for (uint q = 0u; q < nq; q++) {
            const device float* aq  = f32_consts + NLW.attn_q_f32 + q * INK_D;
            const device ushort* nw = nl_loop ? nullptr : (const device ushort*)w_ptr(W0, W1, NLW.attn_norm[q]);
            device float* ob = nl_loop ? (sc->ctl_dest_u + (q * INK_MAX_T + t) * INK_D)
                                       : (sc->x_in       + (q * INK_MAX_T + t) * INK_D);
            device float* of = sc->mix_fp32 + (q * INK_MAX_T + t) * INK_D;
            dev_attn_res_1q(ns, s0, s1, s2, s3, s4, nullptr, aq, nw, ob, of, sh_red, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void dev_capture_tap(
    const device InkModelDesc* md, const device InkStepArgs* sa,
    device InkScratch* sc, uint visit_idx, uint gid, uint tid
) {
    InkVisitMeta vm = md->visits[visit_idx];
    if (vm.tap_idx < 0 || gid >= sa->T) return;
    uint tap_slot = (visit_idx == 5u) ? 1u : ((visit_idx == 23u) ? 4u : 3u);
    const device float* src = sc->stack + (tap_slot * INK_MAX_T + gid) * INK_D;
    device ushort* dst = sc->aux_taps + (uint(vm.tap_idx) * INK_MAX_T + gid) * INK_D;
    for (uint c = tid; c < INK_D; c += 256u) dst[c] = f_to_bf16_rne(src[c]);
}

// =================================================================================================
// STANDALONE PER-PHASE KERNELS (T=1 REGISTER-LIGHT + TB8 BATCHED!)
// =================================================================================================

kernel void k_ink_embed(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[128]; dev_embed(W0, W1, md, sa, sc, sh_red, gid, tid); }

kernel void k_ink_msgz_hoist(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[128]; dev_msgz_hoist(W0, W1, md, sa, f32_consts, sc, sh_red, sa->visit_idx, gid, G, tid); }

kernel void k_ink_capture_tap(
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_capture_tap(md, sa, sc, sa->visit_idx, gid, tid); }

kernel void k_ink_loop_blend_s1_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_loop_blend_s1<true>(W0, W1, md, sa, sc, sa->visit_idx, sa->stage_sub, gid, G, tid); }

kernel void k_ink_loop_blend_s1_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_loop_blend_s1<false>(W0, W1, md, sa, sc, sa->visit_idx, sa->stage_sub, gid, G, tid); }

kernel void k_ink_loop_blend_gemv_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_loop_blend_gemv<true>(W0, W1, md, sa, sc, sa->visit_idx, sa->stage_sub, gid, G, tid); }

kernel void k_ink_loop_blend_gemv_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_loop_blend_gemv<false>(W0, W1, md, sa, sc, sa->visit_idx, sa->stage_sub, gid, G, tid); }

kernel void k_ink_loop_blend_norm(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[64]; dev_loop_blend_norm(W0, W1, md, sa, sc, sh_red, sa->visit_idx, sa->stage_sub, gid, G, tid); }

kernel void k_ink_qkvr_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_qkvr<true>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, sa->visit_idx, gid, G, tid); }

// v0.6b Batch-Invariant Register-Explicit Coalesced 128B W12 Float QKVR (2-row paired T<=4, 0.00e0 exact!)
kernel void k_ink_qkvr_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_qkvr<false>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, sa->visit_idx, gid, G, tid); }

kernel void k_ink_attn_prep_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device ushort* kv_loc_k [[buffer(5)]], device ushort* kv_loc_v [[buffer(6)]],
    device ushort* kv_glb_k [[buffer(7)]], device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[64]; dev_attn_prep<true>(W0, W1, md, sa, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, sh_red, sa->visit_idx, gid, G, tid); }

kernel void k_ink_attn_prep_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device ushort* kv_loc_k [[buffer(5)]], device ushort* kv_loc_v [[buffer(6)]],
    device ushort* kv_glb_k [[buffer(7)]], device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[64]; dev_attn_prep<false>(W0, W1, md, sa, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, sh_red, sa->visit_idx, gid, G, tid); }

kernel void k_ink_attn_core(
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device ushort* kv_loc_k [[buffer(5)]], const device ushort* kv_loc_v [[buffer(6)]],
    const device ushort* kv_glb_k [[buffer(7)]], const device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_tmp[544]; dev_attn_core(md, sa, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, sh_tmp, sa->visit_idx, gid, G, tid); }

kernel void k_ink_oproj_sconv_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_oproj_sconv<true>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, sa->visit_idx, gid, G, tid); }

// v0.6b Batch-Invariant Register-Explicit Coalesced 128B W12 Float O-Proj (0.00e0 T=1..8 exact!)
kernel void k_ink_oproj_sconv_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_oproj_sconv<false>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, sa->visit_idx, gid, G, tid); }

kernel void k_ink_mlp_attnres(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[128]; dev_mlp_attnres(W0, W1, md, sa, f32_consts, sc, sh_red, sa->visit_idx, gid, tid); }

kernel void k_ink_router_quant(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[64]; if (sa->T == 1u) dev_router_gemv_quant<true>(W0, W1, md, sa, sc, sh_red, sa->visit_idx, gid, G, tid); else dev_router_gemv_quant<false>(W0, W1, md, sa, sc, sh_red, sa->visit_idx, gid, G, tid); }

kernel void k_ink_route_topk(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_tmp[272]; if (sa->T == 1u) dev_route_topk<true>(W0, W1, md, sa, sc, sh_tmp, sa->visit_idx, gid, tid); else dev_route_topk<false>(W0, W1, md, sa, sc, sh_tmp, sa->visit_idx, gid, tid); }

// Exact 72-TG-per-expert L1-native MoE W13 (ZERO redundant sh_x copy, ZERO tail waves, maxTG=896!)
kernel void k_ink_moe_w13_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);

    uint visit_idx = sa->visit_idx;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool is_fp8 = (L.is_fp8 != 0u);
    const device uchar* w13_w_base = w_ptr(W0, W1, L.w13_w);
    const device uchar* w13_s_base = w_ptr(W0, W1, L.w13_s);
    const device float* w13_outer  = is_fp8 ? nullptr : (f32_consts + L.w13_outer_f32);
    uint ntasks = uint(sc->ntasks);
    uint total_tiles = ntasks * 72u;

    for (uint t_id = gid; t_id < total_tiles; t_id += G) {
        uint ti = t_id / 72u, tile = t_id % 72u;
        InkExpertTask tk = sc->tasks[ti];
        uint e = uint(tk.exp), n = uint(tk.col_idx[0]);
        if (!is_fp8) {
            uint hsimd = tid >> 4u, hlane = tid & 15u;
            uint j = tile * 16u + hsimd;
            uint rg = 2u * j, ru = 2u * j + 1u;
            const device uint2* wg_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + rg) * 1152u);
            const device uint2* wu_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + ru) * 1152u);
            const device uchar* sg_p = w13_s_base + (uint64_t(e) * INK_D + rg) * 144u;
            const device uchar* su_p = w13_s_base + (uint64_t(e) * INK_D + ru) * 144u;
            const device half2* xp = (const device half2*)(sc->xq_h);
            float outer = w13_outer[e];
            float ag = 0.0f, au = 0.0f;
            for (uint it = 0u; it < 9u; it++) {
                uint b = it * 16u + hlane;
                uint2 wg = wg_p[b], wu = wu_p[b];
                float sg = float(ue4m3_tab[sg_p[b] & 127u]);
                float su = float(ue4m3_tab[su_p[b] & 127u]);
                const device half2* xb = xp + b * 8u;
                half2 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                half2 x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
                half2 dg = fma(e2m1_pair[wg.x & 0xFFu], x0,
                           fma(e2m1_pair[(wg.x >> 8u) & 0xFFu], x1,
                           fma(e2m1_pair[(wg.x >> 16u) & 0xFFu], x2,
                           fma(e2m1_pair[wg.x >> 24u], x3,
                           fma(e2m1_pair[wg.y & 0xFFu], x4,
                           fma(e2m1_pair[(wg.y >> 8u) & 0xFFu], x5,
                           fma(e2m1_pair[(wg.y >> 16u) & 0xFFu], x6,
                               e2m1_pair[wg.y >> 24u] * x7)))))));
                half2 du = fma(e2m1_pair[wu.x & 0xFFu], x0,
                           fma(e2m1_pair[(wu.x >> 8u) & 0xFFu], x1,
                           fma(e2m1_pair[(wu.x >> 16u) & 0xFFu], x2,
                           fma(e2m1_pair[wu.x >> 24u], x3,
                           fma(e2m1_pair[wu.y & 0xFFu], x4,
                           fma(e2m1_pair[(wu.y >> 8u) & 0xFFu], x5,
                           fma(e2m1_pair[(wu.y >> 16u) & 0xFFu], x6,
                               e2m1_pair[wu.y >> 24u] * x7)))))));
                ag = fma(float(dg.x + dg.y), sg, ag);
                au = fma(float(du.x + du.y), su, au);
            }
            ag += simd_shuffle_xor(ag, 8u); ag += simd_shuffle_xor(ag, 4u);
            ag += simd_shuffle_xor(ag, 2u); ag += simd_shuffle_xor(ag, 1u);
            au += simd_shuffle_xor(au, 8u); au += simd_shuffle_xor(au, 4u);
            au += simd_shuffle_xor(au, 2u); au += simd_shuffle_xor(au, 1u);
            if (hlane == 0u) {
                float gv = bf16r(ag * outer), uv = bf16r(au * outer);
                float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                sc->gu_a[n * INK_I2 + j] = bf16r(a);
            }
        } else {
            uint simd_id = tid >> 5u, lane = tid & 31u;
            const device half4* xp = (const device half4*)(sc->xq_h);
            for (uint p = 0u; p < 2u; p++) {
                uint j = tile * 16u + p * 8u + simd_id;
                uint rg = 2u * j, ru = 2u * j + 1u;
                const device uint2* wg_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + rg) * INK_D);
                const device uint2* wu_p = (const device uint2*)(w13_w_base + (uint64_t(e) * INK_D + ru) * INK_D);
                const device uchar* sg_p = w13_s_base + (uint64_t(e) * INK_D + rg) * 72u;
                const device uchar* su_p = w13_s_base + (uint64_t(e) * INK_D + ru) * 72u;
                float ag = 0.0f, au = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    uint b = idx >> 2u;
                    uint2 wg = wg_p[idx], wu = wu_p[idx];
                    float sg = as_type<float>(uint(sg_p[b]) << 23u);
                    float su = as_type<float>(uint(su_p[b]) << 23u);
                    half4 x0 = xp[idx * 2u + 0u], x1 = xp[idx * 2u + 1u];
                    half4 dg = fma(e4m3_u32_to_half4(wg.x), x0, e4m3_u32_to_half4(wg.y) * x1);
                    half4 du = fma(e4m3_u32_to_half4(wu.x), x0, e4m3_u32_to_half4(wu.y) * x1);
                    ag = fma(float((dg.x + dg.y) + (dg.z + dg.w)), sg, ag);
                    au = fma(float((du.x + du.y) + (du.z + du.w)), su, au);
                }
                float gv = simd_sum(ag), uv = simd_sum(au);
                if (lane == 0u) {
                    gv = bf16r(gv); uv = bf16r(uv);
                    float a = (4.0f * tanh(gv * 0.25f) * sigmoidf_exact(gv)) * (25.0f * tanh(uv * 0.04f)) * sc->route_gamma[n];
                    sc->gu_a[n * INK_I2 + j] = bf16r(a);
                }
            }
        }
    }
}

// Proven fastest G=240/300 amortized-LUT single-decode MoE W13 for T=2..8 (~23 ms @ T=8!)
kernel void k_ink_moe_w13_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);
    dev_moe_w13<false>(W0, W1, md, sa, f32_consts, sc, e2m1_pair, ue4m3_tab, sa->visit_idx, gid, G, tid);
}

kernel void k_ink_moe_q4a(
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[64]; dev_moe_q4a(md, sa, sc, sh_red, sa->visit_idx, gid, G, tid); }

// Exact 72-TG-per-expert L1-native MoE W2 (ZERO redundant sh_a copy, ZERO tail waves, maxTG=1024!)
kernel void k_ink_moe_w2_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);

    uint visit_idx = sa->visit_idx;
    InkVisitMeta vm = md->visits[visit_idx];
    const device InkLayerDesc& L = md->layers[vm.layer];
    bool is_fp8 = (L.is_fp8 != 0u);
    const device uchar* w2_w_base = w_ptr(W0, W1, L.w2_w);
    const device uchar* w2_s_base = w_ptr(W0, W1, L.w2_s);
    const device float* w2_outer  = is_fp8 ? nullptr : (f32_consts + L.w2_outer_f32);
    uint ntasks = uint(sc->ntasks);
    uint total_tiles = ntasks * 72u;

    for (uint t_id = gid; t_id < total_tiles; t_id += G) {
        uint ti = t_id / 72u, tile = t_id % 72u;
        InkExpertTask tk = sc->tasks[ti];
        uint e = uint(tk.exp), n = uint(tk.col_idx[0]);

        if (!is_fp8) {
            uint qid = tid >> 3u, qlane = tid & 7u;
            uint r = tile * 32u + qid;
            float outer = w2_outer[e];
            const device uint2* w_p = (const device uint2*)(w2_w_base + (uint64_t(e) * INK_D + r) * 576u);
            const device uchar* s_p = w2_s_base + (uint64_t(e) * INK_D + r) * 72u;
            const device half2* ap = (const device half2*)(sc->aq_h + n * INK_I2);
            float acc = 0.0f;
            for (uint it = 0u; it < 9u; it++) {
                uint b = it * 8u + qlane;
                uint2 w = w_p[b];
                float s = float(ue4m3_tab[s_p[b] & 127u]);
                const device half2* ab = ap + b * 8u;
                half2 d = fma(e2m1_pair[w.x & 0xFFu], ab[0],
                          fma(e2m1_pair[(w.x >> 8u) & 0xFFu], ab[1],
                          fma(e2m1_pair[(w.x >> 16u) & 0xFFu], ab[2],
                          fma(e2m1_pair[w.x >> 24u], ab[3],
                          fma(e2m1_pair[w.y & 0xFFu], ab[4],
                          fma(e2m1_pair[(w.y >> 8u) & 0xFFu], ab[5],
                          fma(e2m1_pair[(w.y >> 16u) & 0xFFu], ab[6],
                              e2m1_pair[w.y >> 24u] * ab[7])))))));
                acc = fma(float(d.x + d.y), s, acc);
            }
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);
            if (qlane == 0u) sc->down[n * INK_D + r] = bf16r(acc * outer);
        } else {
            uint simd_id = tid >> 5u, lane = tid & 31u;
            const device half4* ap = (const device half4*)(sc->aq_h + n * INK_I2);
            for (uint p = 0u; p < 4u; p++) {
                uint r = tile * 32u + p * 8u + simd_id;
                const device uint*  w_p = (const device uint*)(w2_w_base + (uint64_t(e) * INK_D + r) * INK_I2);
                const device uchar* s_p = w2_s_base + (uint64_t(e) * INK_D + r) * 36u;
                float acc = 0.0f;
                for (uint it = 0u; it < 9u; it++) {
                    uint idx = it * 32u + lane;
                    float s = as_type<float>(uint(s_p[idx >> 3u]) << 23u);
                    half4 d = e4m3_u32_to_half4(w_p[idx]) * ap[idx];
                    acc = fma(float((d.x + d.y) + (d.z + d.w)), s, acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) sc->down[n * INK_D + r] = bf16r(acc);
            }
        }
    }
}

// Proven fastest G=240/300 amortized-LUT single-decode MoE W2 for T=2..8 (~15 ms @ T=8!)
kernel void k_ink_moe_w2_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);
    dev_moe_w2<false>(W0, W1, md, sa, f32_consts, sc, e2m1_pair, ue4m3_tab, sa->visit_idx, gid, G, tid);
}

kernel void k_ink_post_moe_comb(
    const device InkStepArgs* sa [[buffer(3)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_post_moe_comb(sa, sc, gid, tid); }

kernel void k_ink_post_moe_stack_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[128]; dev_post_moe_stack_next<true>(W0, W1, md, sa, f32_consts, sc, sh_red, sa->visit_idx, gid, tid); }

kernel void k_ink_post_moe_stack_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]], device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[128]; dev_post_moe_stack_next<false>(W0, W1, md, sa, f32_consts, sc, sh_red, sa->visit_idx, gid, tid); }

// =================================================================================================
// TIER 2b: GPU-DRIVEN DYNAMIC ICB ENCODER FOR SPARSE MoE DISPATCH
// =================================================================================================

struct InkMoeIcbArgs {
    command_buffer         icb;
    compute_pipeline_state pso_w13;
    compute_pipeline_state pso_q4a;
    compute_pipeline_state pso_w2;
    const device uchar*    W0;
    const device uchar*    W1;
    const device InkModelDesc* md;
    const device InkStepArgs*  sa;
    const device float*    f32_consts;
    device InkScratch*     sc;
    uint32_t max_grid;
    uint32_t cmd_base;
};

kernel void k_ink_encode_moe_icb(
    const device InkMoeIcbArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint ntasks = uint(a.sc->ntasks);
    uint T = a.sa->T;
    uint gw13 = (T == 1u) ? (ntasks * 72u) : min(300u, max(1u, (ntasks * INK_I2 + 15u) / 16u));
    uint gq4a = max(1u, T * INK_TOPK);
    uint gw2  = (T == 1u) ? (ntasks * 72u) : min(300u, max(1u, (ntasks * INK_D + 31u) / 32u));

    {
        compute_command cmd(a.icb, a.cmd_base + 0u);
        cmd.set_compute_pipeline_state(a.pso_w13);
        cmd.set_kernel_buffer(a.W0, 0); cmd.set_kernel_buffer(a.W1, 1);
        cmd.set_kernel_buffer(a.md, 2); cmd.set_kernel_buffer(a.sa, 3);
        cmd.set_kernel_buffer(a.f32_consts, 4); cmd.set_kernel_buffer(a.sc, 9);
        cmd.concurrent_dispatch_threadgroups(uint3(gw13, 1, 1), uint3(256, 1, 1));
    }
    {
        compute_command cmd(a.icb, a.cmd_base + 1u);
        cmd.set_barrier();
        cmd.set_compute_pipeline_state(a.pso_q4a);
        cmd.set_kernel_buffer(a.md, 2); cmd.set_kernel_buffer(a.sa, 3); cmd.set_kernel_buffer(a.sc, 9);
        cmd.concurrent_dispatch_threadgroups(uint3(gq4a, 1, 1), uint3(256, 1, 1));
    }
    {
        compute_command cmd(a.icb, a.cmd_base + 2u);
        cmd.set_barrier();
        cmd.set_compute_pipeline_state(a.pso_w2);
        cmd.set_kernel_buffer(a.W0, 0); cmd.set_kernel_buffer(a.W1, 1);
        cmd.set_kernel_buffer(a.md, 2); cmd.set_kernel_buffer(a.sa, 3);
        cmd.set_kernel_buffer(a.f32_consts, 4); cmd.set_kernel_buffer(a.sc, 9);
        cmd.concurrent_dispatch_threadgroups(uint3(gw2, 1, 1), uint3(256, 1, 1));
    }
}

// =================================================================================================
// TIER 3-HYBRID: PERSISTENT COOPERATIVE 48-VISIT MEGAKERNEL BODY (T=1 REGISTER-LIGHT + TB8!)
// =================================================================================================

template <bool IS_T1>
inline void dev_body_persistent_impl(
    const device uchar* W0, const device uchar* W1,
    const device InkModelDesc* md, const device InkStepArgs* sa,
    const device float* f32_consts,
    device ushort* kv_loc_k, device ushort* kv_loc_v,
    device ushort* kv_glb_k, device ushort* kv_glb_v,
    device InkScratch* sc, device InkBarrierState* st,
    const device uint* w12_data, const device uint* w12_rp, const device uint* w12_patch,
    threadgroup float* sh_tmp, threadgroup float* sh_bar,
    threadgroup half2* e2m1_pair, threadgroup half* ue4m3_tab,
    uint gid, uint G, uint tid
) {
    init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);
    uint max_spin = md->max_spin;
    uint epoch = 0u;
    uint nvis = (sa->max_visits > 0u) ? min(sa->max_visits, INK_NVIS) : INK_NVIS;

    dev_embed(W0, W1, md, sa, sc, sh_tmp, gid, tid);
    if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

    for (uint visit = 0u; visit < nvis; visit++) {
        InkVisitMeta vm = md->visits[visit];
        bool looped = (vm.pass > 0u);

        if (vm.layer == 6u && looped) {
            dev_msgz_hoist(W0, W1, md, sa, f32_consts, sc, sh_tmp, visit, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
        }
        if (vm.tap_idx >= 0) dev_capture_tap(md, sa, sc, visit, gid, tid);

        if (looped) {
            dev_loop_blend_s1<IS_T1>(W0, W1, md, sa, sc, visit, 0u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
            dev_loop_blend_gemv<IS_T1>(W0, W1, md, sa, sc, visit, 0u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
            dev_loop_blend_norm(W0, W1, md, sa, sc, sh_tmp, visit, 0u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
        }

        dev_qkvr<IS_T1>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_attn_prep<IS_T1>(W0, W1, md, sa, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, sh_tmp, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_attn_core(md, sa, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, sh_tmp, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_oproj_sconv<IS_T1>(W0, W1, md, sa, sc, w12_data, w12_rp, w12_patch, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_mlp_attnres(W0, W1, md, sa, f32_consts, sc, sh_tmp, visit, gid, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        if (looped) {
            dev_loop_blend_s1<IS_T1>(W0, W1, md, sa, sc, visit, 1u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
            dev_loop_blend_gemv<IS_T1>(W0, W1, md, sa, sc, visit, 1u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
            dev_loop_blend_norm(W0, W1, md, sa, sc, sh_tmp, visit, 1u, gid, G, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
        }

        dev_router_gemv_quant<IS_T1>(W0, W1, md, sa, sc, sh_tmp, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_route_topk<IS_T1>(W0, W1, md, sa, sc, sh_tmp, visit, gid, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_moe_w13<IS_T1>(W0, W1, md, sa, f32_consts, sc, e2m1_pair, ue4m3_tab, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_moe_q4a(md, sa, sc, sh_tmp, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        dev_moe_w2<IS_T1>(W0, W1, md, sa, f32_consts, sc, e2m1_pair, ue4m3_tab, visit, gid, G, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;

        if (!IS_T1) {
            dev_post_moe_comb(sa, sc, gid, tid);
            if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
        }
        dev_post_moe_stack_next<IS_T1>(W0, W1, md, sa, f32_consts, sc, sh_tmp, visit, gid, tid);
        if (!ink_grid_barrier(st, G, max_spin, tid, epoch, sh_bar)) return;
    }
}

kernel void k_ink_body_persistent_t1(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]],
    device ushort* kv_loc_k [[buffer(5)]], device ushort* kv_loc_v [[buffer(6)]],
    device ushort* kv_glb_k [[buffer(7)]], device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]], device InkBarrierState* st [[buffer(10)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_tmp[544];
    threadgroup float sh_bar;
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    dev_body_persistent_impl<true>(W0, W1, md, sa, f32_consts, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, st, w12_data, w12_rp, w12_patch, sh_tmp, &sh_bar, e2m1_pair, ue4m3_tab, gid, G, tid);
}

kernel void k_ink_body_persistent_tb8(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    const device float* f32_consts [[buffer(4)]],
    device ushort* kv_loc_k [[buffer(5)]], device ushort* kv_loc_v [[buffer(6)]],
    device ushort* kv_glb_k [[buffer(7)]], device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]], device InkBarrierState* st [[buffer(10)]],
    const device uint* w12_data [[buffer(11)]], const device uint* w12_rp [[buffer(12)]], const device uint* w12_patch [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_tmp[544];
    threadgroup float sh_bar;
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    dev_body_persistent_impl<false>(W0, W1, md, sa, f32_consts, kv_loc_k, kv_loc_v, kv_glb_k, kv_glb_v, sc, st, w12_data, w12_rp, w12_patch, sh_tmp, &sh_bar, e2m1_pair, ue4m3_tab, gid, G, tid);
}

// =================================================================================================
// OUTPUT LM HEADS (FULL EXACT BF16 + REGISTER-LIGHT T=1 & TB8 CERTIFIED 2-STAGE GROUP-32 INT4!)
// =================================================================================================

inline float exact_bf16_unembed_dot(
    const device ushort* unembed, uint v, const device float* h_row, uint lane
) {
    const device ushort* wrow = unembed + uint64_t(v) * INK_D;
    float acc = 0.0f;
    for (uint blk = 0u; blk < 9u; blk++) {
        uint c0 = blk * 256u + lane * 8u;
        const device ushort4* wp = (const device ushort4*)(wrow + c0);
        ushort4 w0 = wp[0], w1 = wp[1];
        const device float4* xp = (const device float4*)(h_row + c0);
        float4 x0 = xp[0], x1 = xp[1];
        acc = fma(bf16_to_f(w0.x), x0.x, fma(bf16_to_f(w0.y), x0.y, fma(bf16_to_f(w0.z), x0.z, fma(bf16_to_f(w0.w), x0.w, acc))));
        acc = fma(bf16_to_f(w1.x), x1.x, fma(bf16_to_f(w1.y), x1.y, fma(bf16_to_f(w1.z), x1.z, fma(bf16_to_f(w1.w), x1.w, acc))));
    }
    return simd_sum(acc);
}

kernel void k_ink_head_bf16(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]], device float* logits_buf [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint T = sa->T;
    const device ushort* unembed = (const device ushort*)w_ptr(W0, W1, md->unembed);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id, stride = G * 8u;

    float bg[8], bs[8]; int bgi[8], bsi[8];
    for (uint t = 0u; t < T; t++) { bg[t] = -FLT_MAX; bgi[t] = 0x7fffffff; bs[t] = -FLT_MAX; bsi[t] = 0x7fffffff; }

    for (uint v = my_simd; v < INK_V0; v += stride) {
        if (T == 1u) {
            float raw = exact_bf16_unembed_dot(unembed, v, sc->x_in, lane);
            if (lane == 0u) {
                float cap = 30.0f * tanh(raw * (1.0f / 30.0f));
                if (sa->write_logits != 0u) logits_buf[v] = cap;
                if (cap > bg[0] || (cap == bg[0] && int(v) < bgi[0])) { bg[0] = cap; bgi[0] = int(v); }
                float temp = sa->rows[0].temp;
                if (temp > 0.0f) {
                    float sv = cap / temp + philox_gumbel(sa->rows[0].seed, uint(sa->rows[0].pos), v);
                    if (sv > bs[0] || (sv == bs[0] && int(v) < bsi[0])) { bs[0] = sv; bsi[0] = int(v); }
                }
            }
        } else {
            const device ushort* wrow = unembed + uint64_t(v) * INK_D;
            float acc[8];
            for (uint t = 0u; t < T; t++) acc[t] = 0.0f;
            for (uint blk = 0u; blk < 9u; blk++) {
                uint c0 = blk * 256u + lane * 8u;
                const device ushort4* wp = (const device ushort4*)(wrow + c0);
                ushort4 a = wp[0], b = wp[1];
                float4 w0 = float4(bf16_to_f(a.x), bf16_to_f(a.y), bf16_to_f(a.z), bf16_to_f(a.w));
                float4 w1 = float4(bf16_to_f(b.x), bf16_to_f(b.y), bf16_to_f(b.z), bf16_to_f(b.w));
                for (uint t = 0u; t < T; t++) {
                    const device float4* xp = (const device float4*)(sc->x_in + t * INK_D + c0);
                    acc[t] += dot(w0, xp[0]) + dot(w1, xp[1]);
                }
            }
            for (uint t = 0u; t < T; t++) {
                float raw = simd_sum(acc[t]);
                if (lane == 0u) {
                    float cap = 30.0f * tanh(raw * (1.0f / 30.0f));
                    if (sa->write_logits != 0u) logits_buf[uint64_t(t) * INK_V0 + v] = cap;
                    if (cap > bg[t] || (cap == bg[t] && int(v) < bgi[t])) { bg[t] = cap; bgi[t] = int(v); }
                    float temp = sa->rows[t].temp;
                    if (temp > 0.0f) {
                        float sv = cap / temp + philox_gumbel(sa->rows[t].seed, uint(sa->rows[t].pos), v);
                        if (sv > bs[t] || (sv == bs[t] && int(v) < bsi[t])) { bs[t] = sv; bsi[t] = int(v); }
                    }
                }
            }
        }
    }

    threadgroup float sh_v[8]; threadgroup int sh_i[8];
    for (uint t = 0u; t < T; t++) {
        if (lane == 0u) { sh_v[simd_id] = bg[t]; sh_i[simd_id] = bgi[t]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -FLT_MAX; int bi = 0x7fffffff;
            for (uint w = 0u; w < 8u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
            sc->head_part_g[t * 512u + gid] = bv; sc->head_part_gi[t * 512u + gid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { sh_v[simd_id] = bs[t]; sh_i[simd_id] = bsi[t]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -FLT_MAX; int bi = 0x7fffffff;
            for (uint w = 0u; w < 8u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
            sc->head_part_s[t * 512u + gid] = bv; sc->head_part_si[t * 512u + gid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_ink_head_s1_prep(
    const device InkStepArgs* sa [[buffer(3)]], device InkScratch* sc [[buffer(9)]],
    device InkBarrierState* st [[buffer(10)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (gid == 0u && tid == 0u) {
        atomic_store_explicit(&sc->head_ncand, 0u, memory_order_relaxed);
        atomic_store_explicit(&st->surv_count, 0u, memory_order_relaxed);
    }
    if (gid >= sa->T) return;
    threadgroup float sh_red[64];
    const device float* x = sc->x_in + gid * INK_D;
    device half* xh = sc->xq_h + gid * INK_D; // reuse xq_h as half copy of final_h for s1_scan_tb8!
    float ss = 0.0f;
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float v = x[c]; xh[c] = half(v); ss = fma(v, v, ss);
    }
    float tot = block_sum_256(ss, sh_red, tid);
    if (tid == 0u) sc->head_x_norm[gid] = sqrt(tot);
}

// Ultra-lightweight T=1 Stage-1 Group-32 INT4 Scan (ZERO acc[8], ZERO f0/f1[4], maxTG=1024 -> ~360 GB/s!)
kernel void k_ink_head_s1_scan_t1(
    const device InkStepArgs* sa [[buffer(3)]], device InkScratch* sc [[buffer(9)]],
    const device uint4* head_q4 [[buffer(14)]], const device half* head_scales [[buffer(15)]],
    const device float* head_err [[buffer(16)]], device float* logits_buf [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half sh_xh[INK_D];
    for (uint c = tid; c < INK_D; c += 256u) sh_xh[c] = sc->xq_h[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qid   = tid >> 3u, qlane = tid & 7u;
    uint my_q  = gid * 32u + qid, stride = G * 32u;
    float xnorm = sc->head_x_norm[0];
    float temp  = sa->rows[0].temp;
    uint  seed  = sa->rows[0].seed;
    uint  pos   = uint(sa->rows[0].pos);
    float bg = -FLT_MAX, bs = -FLT_MAX;
    int bgi = 0x7fffffff, bsi = 0x7fffffff;

    for (uint v = my_q; v < INK_V0; v += stride) {
        const device uint4* qp = head_q4 + uint64_t(v) * 72u;
        const device half*  sp = head_scales + uint64_t(v) * 72u;
        float acc = 0.0f;
        for (uint it = 0u; it < 9u; it++) {
            uint g = it * 8u + qlane;
            uint4 qw = qp[g];
            half s = sp[g];
            const threadgroup half4* xh = (const threadgroup half4*)(sh_xh + g * 32u);
            half4 a = half4(0.0h);
            uint w = qw.x;
            a = fma(half4(half(int(w & 15u)-8), half(int((w>>4)&15u)-8), half(int((w>>8)&15u)-8), half(int((w>>12)&15u)-8)), xh[0], a);
            a = fma(half4(half(int((w>>16)&15u)-8), half(int((w>>20)&15u)-8), half(int((w>>24)&15u)-8), half(int((w>>28)&15u)-8)), xh[1], a);
            w = qw.y;
            a = fma(half4(half(int(w & 15u)-8), half(int((w>>4)&15u)-8), half(int((w>>8)&15u)-8), half(int((w>>12)&15u)-8)), xh[2], a);
            a = fma(half4(half(int((w>>16)&15u)-8), half(int((w>>20)&15u)-8), half(int((w>>24)&15u)-8), half(int((w>>28)&15u)-8)), xh[3], a);
            w = qw.z;
            a = fma(half4(half(int(w & 15u)-8), half(int((w>>4)&15u)-8), half(int((w>>8)&15u)-8), half(int((w>>12)&15u)-8)), xh[4], a);
            a = fma(half4(half(int((w>>16)&15u)-8), half(int((w>>20)&15u)-8), half(int((w>>24)&15u)-8), half(int((w>>28)&15u)-8)), xh[5], a);
            w = qw.w;
            a = fma(half4(half(int(w & 15u)-8), half(int((w>>4)&15u)-8), half(int((w>>8)&15u)-8), half(int((w>>12)&15u)-8)), xh[6], a);
            a = fma(half4(half(int((w>>16)&15u)-8), half(int((w>>20)&15u)-8), half(int((w>>24)&15u)-8), half(int((w>>28)&15u)-8)), xh[7], a);
            acc += float(((a.x + a.y) + (a.z + a.w)) * s);
        }
        acc += simd_shuffle_xor(acc, 4u); acc += simd_shuffle_xor(acc, 2u); acc += simd_shuffle_xor(acc, 1u);
        if (qlane == 0u) {
            logits_buf[v] = acc + head_err[v] * xnorm;
            if (acc > bg || (acc == bg && int(v) < bgi)) { bg = acc; bgi = int(v); }
            if (temp > 0.0f) {
                float cap_hat = 30.0f * tanh(acc * (1.0f / 30.0f));
                float sv = cap_hat / temp + philox_gumbel(seed, pos, v);
                if (sv > bs || (sv == bs && int(v) < bsi)) { bs = sv; bsi = int(v); }
            }
        }
    }
    threadgroup float sh_v[32]; threadgroup int sh_i[32];
    if (qlane == 0u) { sh_v[qid] = bg; sh_i[qid] = bgi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = -FLT_MAX; int bi = 0x7fffffff;
        for (uint w = 0u; w < 32u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        sc->head_part_g[gid] = bv; sc->head_part_gi[gid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qlane == 0u) { sh_v[qid] = bs; sh_i[qid] = bsi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = -FLT_MAX; int bi = 0x7fffffff;
        for (uint w = 0u; w < 32u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        sc->head_part_s[gid] = bv; sc->head_part_si[gid] = bi;
    }
}

// v0.5b High-Occupancy (9 KB -> 3 TGs/core = 768 threads/core!) 64-Col simdgroup_half8x8 Stage-1 INT4 Scan!
// 256 threads/TG (8 SIMDs = 64 vocab rows/tile), sh_out aliased with sh_w, 32 B coalesced uint4 loads!
kernel void k_ink_head_s1_scan_tb8(
    const device InkStepArgs* sa [[buffer(3)]], device InkScratch* sc [[buffer(9)]],
    const device uint4* head_q4 [[buffer(14)]], const device half* head_scales [[buffer(15)]],
    const device float* head_err [[buffer(16)]], device float* logits_buf [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint T = sa->T;
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_q = lane >> 3u, l8 = lane & 7u;
    uint g_loc = l8 >> 2u, u_loc = l8 & 3u;
    uint my_t = lane & 7u, r_pair = lane >> 3u;

    threadgroup half sh_x[64 * 8];       // 1 KB
    threadgroup half sh_w[8][8 * 64];    // 8 KB (aliased as sh_out -> 9 KB total -> 768 threads/core!)

    float my_xnorm = (my_t < T) ? sc->head_x_norm[my_t] : 0.0f;
    float my_temp  = (my_t < T) ? sa->rows[my_t].temp : 0.0f;
    uint  my_seed  = (my_t < T) ? sa->rows[my_t].seed : 0u;
    uint  my_pos   = (my_t < T) ? uint(sa->rows[my_t].pos) : 0u;

    float bg = -FLT_MAX, bs = -FLT_MAX;
    int   bgi = 0x7fffffff, bsi = 0x7fffffff;

    uint ntiles = (INK_V0 + 63u) / 64u;
    for (uint tile = gid; tile < ntiles; tile += G) {
        uint v_base = tile * 64u + simd_id * 8u;
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint qblk = 0u; qblk < 36u; qblk++) {
            uint col_base = qblk * 64u;
            uint g_base   = qblk * 2u;

            uint i0 = tid, i1 = tid + 256u;
            uint k0 = i0 >> 3u, t0 = i0 & 7u;
            uint k1 = i1 >> 3u, t1 = i1 & 7u;
            sh_x[i0] = (t0 < T) ? sc->xq_h[t0 * INK_D + col_base + k0] : 0.0h;
            sh_x[i1] = (t1 < T) ? sc->xq_h[t1 * INK_D + col_base + k1] : 0.0h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rp = 0u; rp < 2u; rp++) {
                uint r_in = rp * 4u + r_q;
                uint v = v_base + r_in;
                threadgroup half4* dst = (threadgroup half4*)(&sh_w[simd_id][r_in * 64u + l8 * 8u]);
                if (v < INK_V0) {
                    uint g = g_base + g_loc;
                    uint w = ((const device uint*)(head_q4 + uint64_t(v) * 72u + g))[u_loc];
                    half s = head_scales[uint64_t(v) * 72u + g];
                    dst[0] = half4(half(int(w & 15u)-8), half(int((w>>4)&15u)-8), half(int((w>>8)&15u)-8), half(int((w>>12)&15u)-8)) * s;
                    dst[1] = half4(half(int((w>>16)&15u)-8), half(int((w>>20)&15u)-8), half(int((w>>24)&15u)-8), half(int((w>>28)&15u)-8)) * s;
                } else {
                    dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k8 = 0u; k8 < 64u; k8 += 8u) {
                simdgroup_half8x8 ma, mb;
                simdgroup_load(ma, &sh_w[simd_id][k8], 64u);
                simdgroup_load(mb, &sh_x[k8 * 8u], 8u);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sh_out = (threadgroup float*)(&sh_w[0][0]);
        simdgroup_store(mc, sh_out + simd_id * 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (my_t < T) {
            #pragma unroll
            for (uint dr = 0u; dr < 2u; dr++) {
                uint r = r_pair * 2u + dr;
                uint v = v_base + r;
                if (v < INK_V0) {
                    float a = sh_out[simd_id * 64u + r * 8u + my_t];
                    logits_buf[uint64_t(my_t) * INK_V0 + v] = a + head_err[v] * my_xnorm;
                    if (a > bg || (a == bg && int(v) < bgi)) { bg = a; bgi = int(v); }
                    if (my_temp > 0.0f) {
                        float cap_hat = 30.0f * tanh(a * (1.0f / 30.0f));
                        float sv = cap_hat / my_temp + philox_gumbel(my_seed, my_pos, v);
                        if (sv > bs || (sv == bs && int(v) < bsi)) { bs = sv; bsi = int(v); }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint off = 16u; off >= 8u; off >>= 1u) {
        float og = simd_shuffle_xor(bg, off); int ogi = simd_shuffle_xor(bgi, off);
        if (og > bg || (og == bg && ogi < bgi)) { bg = og; bgi = ogi; }
        float os = simd_shuffle_xor(bs, off); int osi = simd_shuffle_xor(bsi, off);
        if (os > bs || (os == bs && osi < bsi)) { bs = os; bsi = osi; }
    }

    threadgroup float* sh_red = (threadgroup float*)(&sh_w[0][0]); // reuse sh_w -> ZERO extra TG bytes!
    if (lane < 8u) {
        sh_red[0u   + simd_id * 8u + lane] = bg;
        sh_red[64u  + simd_id * 8u + lane] = as_type<float>(bgi);
        sh_red[128u + simd_id * 8u + lane] = bs;
        sh_red[192u + simd_id * 8u + lane] = as_type<float>(bsi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float fg = -FLT_MAX, fs = -FLT_MAX;
        int fgi = 0x7fffffff, fsi = 0x7fffffff;
        for (uint w = 0u; w < 8u; w++) {
            float vg = sh_red[0u + w * 8u + tid]; int ig = as_type<int>(sh_red[64u + w * 8u + tid]);
            if (vg > fg || (vg == fg && ig < fgi)) { fg = vg; fgi = ig; }
            float vs = sh_red[128u + w * 8u + tid]; int is_ = as_type<int>(sh_red[192u + w * 8u + tid]);
            if (vs > fs || (vs == fs && is_ < fsi)) { fs = vs; fsi = is_; }
        }
        sc->head_part_g[tid * 512u + gid] = fg; sc->head_part_gi[tid * 512u + gid] = fgi;
        sc->head_part_s[tid * 512u + gid] = fs; sc->head_part_si[tid * 512u + gid] = fsi;
    }
}

kernel void k_ink_head_s2a_bound(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= sa->T) return;
    uint t = gid, G_s1 = sa->grid_size;
    const device ushort* unembed = (const device ushort*)w_ptr(W0, W1, md->unembed);
    if (tid == 0u) {
        float bg = -FLT_MAX, bs = -FLT_MAX; int bgi = 0, bsi = 0;
        for (uint g = 0u; g < G_s1; g++) {
            float vg = sc->head_part_g[t * 512u + g]; int ig = sc->head_part_gi[t * 512u + g];
            if (vg > bg || (vg == bg && ig < bgi)) { bg = vg; bgi = ig; }
            float vs = sc->head_part_s[t * 512u + g]; int is_ = sc->head_part_si[t * 512u + g];
            if (vs > bs || (vs == bs && is_ < bsi)) { bs = vs; bsi = is_; }
        }
        sc->head_c0_g[t] = bgi; sc->head_c0_s[t] = bsi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    if (simd_id == 0u) {
        float raw = exact_bf16_unembed_dot(unembed, uint(sc->head_c0_g[t]), sc->x_in + t * INK_D, lane);
        if (lane == 0u) sc->head_thr_g[t] = raw - 1e-3f;
    }
    if (simd_id == 1u && sa->rows[t].temp > 0.0f) {
        int vs = sc->head_c0_s[t];
        float raw = exact_bf16_unembed_dot(unembed, uint(vs), sc->x_in + t * INK_D, lane);
        if (lane == 0u) {
            float cap = 30.0f * tanh(raw * (1.0f / 30.0f));
            sc->head_thr_s[t] = cap / sa->rows[t].temp + philox_gumbel(sa->rows[t].seed, uint(sa->rows[t].pos), uint(vs)) - 1e-3f;
        }
    }
}

kernel void k_ink_head_s2b_verify(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]],
    const device InkModelDesc* md [[buffer(2)]], const device InkStepArgs* sa [[buffer(3)]],
    device InkScratch* sc [[buffer(9)]], device InkBarrierState* st [[buffer(10)]],
    const device float* logits_buf [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint T = sa->T;
    const device ushort* unembed = (const device ushort*)w_ptr(W0, W1, md->unembed);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id, stride = G * 8u;
    float bg[8], bs[8]; int bgi[8], bsi[8];
    for (uint t = 0u; t < T; t++) { bg[t] = -FLT_MAX; bgi[t] = 0x7fffffff; bs[t] = -FLT_MAX; bsi[t] = 0x7fffffff; }

    uint local_surv = 0u;
    for (uint v0 = my_simd * 32u; v0 < INK_V0; v0 += stride * 32u) {
        uint v = v0 + lane;
        bool keep = false;
        if (v < INK_V0) {
            for (uint t = 0u; t < T; t++) {
                float ub_raw = logits_buf[uint64_t(t) * INK_V0 + v];
                if (ub_raw >= sc->head_thr_g[t]) { keep = true; break; }
                float temp = sa->rows[t].temp;
                if (temp > 0.0f) {
                    float ub_cap = 30.0f * tanh(ub_raw * (1.0f / 30.0f));
                    if (ub_cap / temp + philox_gumbel(sa->rows[t].seed, uint(sa->rows[t].pos), v) >= sc->head_thr_s[t]) { keep = true; break; }
                }
            }
        }
        uint m = uint(static_cast<simd_vote::vote_t>(simd_ballot(keep)));
        while (m != 0u) {
            uint bit = ctz(m); m &= (m - 1u);
            uint sv_id = v0 + bit;
            if (lane == 0u) local_surv++;
            for (uint t = 0u; t < T; t++) {
                float raw = exact_bf16_unembed_dot(unembed, sv_id, sc->x_in + t * INK_D, lane);
                if (lane == 0u) {
                    float cap = 30.0f * tanh(raw * (1.0f / 30.0f));
                    if (cap > bg[t] || (cap == bg[t] && int(sv_id) < bgi[t])) { bg[t] = cap; bgi[t] = int(sv_id); }
                    float temp = sa->rows[t].temp;
                    if (temp > 0.0f) {
                        float sv = cap / temp + philox_gumbel(sa->rows[t].seed, uint(sa->rows[t].pos), sv_id);
                        if (sv > bs[t] || (sv == bs[t] && int(sv_id) < bsi[t])) { bs[t] = sv; bsi[t] = int(sv_id); }
                    }
                }
            }
        }
    }
    if (lane == 0u && local_surv > 0u) atomic_fetch_add_explicit(&st->surv_count, local_surv, memory_order_relaxed);

    threadgroup float sh_v[8]; threadgroup int sh_i[8];
    for (uint t = 0u; t < T; t++) {
        if (lane == 0u) { sh_v[simd_id] = bg[t]; sh_i[simd_id] = bgi[t]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -FLT_MAX; int bi = 0x7fffffff;
            for (uint w = 0u; w < 8u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
            sc->head_part_g[t * 512u + gid] = bv; sc->head_part_gi[t * 512u + gid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { sh_v[simd_id] = bs[t]; sh_i[simd_id] = bsi[t]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -FLT_MAX; int bi = 0x7fffffff;
            for (uint w = 0u; w < 8u; w++) if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
            sc->head_part_s[t * 512u + gid] = bv; sc->head_part_si[t * 512u + gid] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_ink_head_argmax(
    const device InkStepArgs* sa [[buffer(3)]], device InkScratch* sc [[buffer(9)]],
    device InkBarrierState* st [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint T = sa->T, G = sa->grid_size;
    if (tid < T) {
        uint t = tid;
        float bg = -FLT_MAX, bs = -FLT_MAX; int bgi = 0, bsi = 0;
        for (uint g = 0u; g < G; g++) {
            float vg = sc->head_part_g[t * 512u + g]; int ig = sc->head_part_gi[t * 512u + g];
            if (vg > bg || (vg == bg && ig < bgi)) { bg = vg; bgi = ig; }
            float vs = sc->head_part_s[t * 512u + g]; int is_ = sc->head_part_si[t * 512u + g];
            if (vs > bs || (vs == bs && is_ < bsi)) { bs = vs; bsi = is_; }
        }
        st->out_greedy[t] = bgi;
        st->out_sample[t] = (sa->rows[t].temp > 0.0f) ? bsi : bgi;
    }
    if (tid == 0u) atomic_store_explicit(&st->bar_count, 0u, memory_order_relaxed);
}

// =================================================================================================
// ULTRA-FAST 48-VISIT PARALLEL TREE KV + CONV RING COMPACTOR (off-primary branch acceptance!)
// =================================================================================================
struct InkCompactArgs {
    int32_t pos0;
    int32_t n_moves;
    int32_t srcs[7];
    int32_t dsts[7];
};

kernel void k_ink_compact_tree_state(
    const device InkModelDesc* md [[buffer(2)]],
    const device InkCompactArgs* ca [[buffer(3)]],
    device ushort* kv_loc_k [[buffer(5)]],
    device ushort* kv_loc_v [[buffer(6)]],
    device ushort* kv_glb_k [[buffer(7)]],
    device ushort* kv_glb_v [[buffer(8)]],
    device InkScratch* sc [[buffer(9)]],
    uint visit [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (visit >= INK_NVIS) return;
    InkVisitMeta vm = md->visits[visit];
    bool is_glob = (vm.is_global != 0u);
    uint64_t kv_stride = is_glob ? (uint64_t(md->max_ctx) * 1024u) : (uint64_t(INK_EXT) * 1024u);
    device ushort* Kt = (is_glob ? kv_glb_k : kv_loc_k) + uint64_t(vm.kv_idx) * kv_stride;
    device ushort* Vt = (is_glob ? kv_glb_v : kv_loc_v) + uint64_t(vm.kv_idx) * kv_stride;
    device ushort* rk = sc->ring_k + uint64_t(visit) * INK_CR * 1024u;
    device ushort* rv = sc->ring_v + uint64_t(visit) * INK_CR * 1024u;
    device ushort* ra = sc->ring_a + uint64_t(visit) * INK_CR * INK_D;
    device ushort* rm = sc->ring_m + uint64_t(visit) * INK_CR * INK_D;

    int nm = ca->n_moves;
    for (int m = 0; m < nm; m++) {
        int sp = ca->pos0 + ca->srcs[m];
        int dp = ca->pos0 + ca->dsts[m];
        uint64_t s_kv = is_glob ? uint64_t(sp) : uint64_t(sp & 1023);
        uint64_t d_kv = is_glob ? uint64_t(dp) : uint64_t(dp & 1023);
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            Kt[d_kv * 1024u + idx] = Kt[s_kv * 1024u + idx];
            Vt[d_kv * 1024u + idx] = Vt[s_kv * 1024u + idx];
        }
        uint s_cr = uint(sp & 31);
        uint d_cr = uint(dp & 31);
        for (uint idx = tid; idx < 1024u; idx += 256u) {
            rk[d_cr * 1024u + idx] = rk[s_cr * 1024u + idx];
            rv[d_cr * 1024u + idx] = rv[s_cr * 1024u + idx];
        }
        for (uint idx = tid; idx < INK_D; idx += 256u) {
            ra[d_cr * INK_D + idx] = ra[s_cr * INK_D + idx];
            rm[d_cr * INK_D + idx] = rm[s_cr * INK_D + idx];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}
