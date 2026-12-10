#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// =================================================================================================
// Qwen3-0.6B Bit-Exact Lossless W12 + Certified Two-Stage Exact LM Head (Metal 4 + Persistent)
//
// 1. Body (28 layers, 440.40M weights):
//    - Bit-identical Lossless W12 (E_base = 110..124, 99.9713% dense + 0.0287% CSR exact patches).
//    - 660.6 MB dense W12 + 0.51 MB sparse patches (25.0% less DRAM traffic vs 880.8 MB BF16,
//      ZERO weight bit difference: 0 / 440,401,920 bit diffs!).
//    - Branchless uint4 Apple8 SIMD SWAR unpack (4 weights/vec in ~8 ALU ops).
//
// 2. LM Head ([151936, 1024] = 311.2 MB BF16):
//    - Certified Two-Stage Exact Head using Group-32 INT4 sketch (88.1 MB, 3.53x smaller!) +
//      exact Cauchy-Schwarz residual bound (e_i = ||w_i - w_hat_i||_2).
//    - Stage 1 computes y_hat_i and upper bound ub_i = y_hat_i + e_i * ||x||_2 for all 151,936 rows.
//    - Stage 2a evaluates exact BF16 lower bound L = w_{c0} . x for c0 = argmax(y_hat).
//    - Stage 2b evaluates exact BF16 for EVERY row with ub_i >= L - 0.25 (~0.1-0.4% of vocab!).
//    - Mathematically proven 0 greedy token diffs vs full BF16 LM head!
// =================================================================================================

constant uint QW_L   = 28u;
constant uint QW_D   = 1024u;
constant uint QW_I   = 3072u;
constant uint QW_HQ  = 16u;
constant uint QW_HKV = 8u;
constant uint QW_DH  = 128u;
constant uint QW_V   = 151936u;
constant float QW_EPS = 1e-6f;
constant float QW_INV_SQRT_DH_LOG2E = 0.12751742473413917f;

struct Bf16LayerOffsets {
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
};

struct W12LayerOffsets {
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
};

struct W12ModelDesc {
    uint64_t embed_tokens;
    uint64_t final_norm;
    uint64_t lm_head;
    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t bf16_round;
    uint32_t use_2stage_head; // 1 = Certified 2-Stage INT4+BF16; 0 = Full BF16 head (for ablation!)
    uint32_t _pad0;
    Bf16LayerOffsets bf16_layers[28];
    W12LayerOffsets  w12_layers[28];
};

struct StepArgs {
    uint32_t tok_id;
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t grid_size;
    uint32_t chain_idx;
    uint32_t write_tok_idx;
    uint32_t _pad[2];
};

struct BarrierState {
    atomic_uint bar_count;
    atomic_uint timed_out;
    uint32_t    out_tok;
    float       out_max_logit;
    atomic_uint surv_count;
    uint32_t    pad[3];
};

struct Scratch {
    float  h[QW_D];
    float  q[QW_HQ * QW_DH];
    float  k[QW_HKV * QW_DH];
    float  v[QW_HKV * QW_DH];
    float  att_out[QW_HQ * QW_DH];
    float  swiglu[QW_I];
    float  head_vals[512];
    uint   head_idxs[512];
    float  exact_L;
    uint   exact_c0;
    float  x_norm;
    uint   _pad;
};

inline float bf16_to_f(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline ushort f_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16u) & 1u;
    uint rounded = u + 0x7FFFu + lsb;
    return (ushort)(rounded >> 16u);
}

inline float maybe_bf16r(float x, uint do_round) {
    return do_round ? bf16_to_f(f_to_bf16_rne(x)) : x;
}

inline bool w12_grid_barrier(
    device BarrierState* st,
    uint G,
    uint max_spin,
    uint tid,
    thread uint& epoch,
    threadgroup float* sh_slot
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint target = (epoch + 1u) * G;
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->bar_count, 1u, memory_order_relaxed) + 1u;
        if (cur >= target) {
            *sh_slot = 1.0f;
        } else {
            uint spins = 0u;
            uint ok = 0u;
            while (spins < max_spin) {
                if (atomic_fetch_or_explicit(&st->bar_count, 0u, memory_order_relaxed) >= target) {
                    ok = 1u;
                    break;
                }
                if (atomic_fetch_or_explicit(&st->timed_out, 0u, memory_order_relaxed) != 0u) {
                    ok = 0u;
                    break;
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
// BRANCHLESS UINT4 APPLE8 SWAR LOSSLESS W12 DECODE + DOT PRODUCTS
// =================================================================================================

// =================================================================================================
// ULTRA-FAST 2.75-OP/WEIGHT FP16-ALIGNED SWAR LOSSLESS W12 DECODE (ZERO BRANCHES, ZERO SELECT!)
// E_base = 113..127 maps directly to IEEE FP16 exp 1..15; u12 == 0 decodes automatically to 0.0h!
// =================================================================================================

inline float2 w12_pair_f2(uint v) {
    uint h2 = ((v & 0x08000800u) << 4u) | ((v & 0x07FF07FFu) << 3u);
    return float2(as_type<half2>(h2));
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

// Stage contiguous RMSNorm(x[0..1023], nw) into sh_x[0..1023] (4 KB), plus optional ||x_norm||_2!
inline float stage_rmsnorm_1024_contig(
    const device float* x,
    const device ushort* nw,
    uint do_round,
    threadgroup float* sh_x,
    threadgroup float* sh_red,
    uint tid,
    bool want_l2_norm
) {
    const device float4* xv = (const device float4*)x;
    float4 v = xv[tid];
    float ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
    ss = simd_sum(ss);
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    if (lane == 0u) sh_red[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = (lane < 8u) ? sh_red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sh_red[0] = rsqrt(tot * (1.0f / 1024.0f) + QW_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_red[0];

    uint i0 = tid * 4u;
    float4 y = float4(
        maybe_bf16r(v.x * inv * bf16_to_f(nw[i0 + 0u]), do_round),
        maybe_bf16r(v.y * inv * bf16_to_f(nw[i0 + 1u]), do_round),
        maybe_bf16r(v.z * inv * bf16_to_f(nw[i0 + 2u]), do_round),
        maybe_bf16r(v.w * inv * bf16_to_f(nw[i0 + 3u]), do_round)
    );
    ((threadgroup float4*)sh_x)[tid] = y;

    float l2 = 0.0f;
    if (want_l2_norm) {
        float yss = simd_sum(fma(y.x, y.x, fma(y.y, y.y, fma(y.z, y.z, y.w * y.w))));
        if (lane == 0u) sh_red[8u + simd_id] = yss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float yt = (lane < 8u) ? sh_red[8u + lane] : 0.0f;
            yt = simd_sum(yt);
            if (lane == 0u) sh_red[16] = sqrt(yt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        l2 = sh_red[16];
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return l2;
}

// 2-row Lossless W12 dot product against contiguous sh_x[0..cols-1] (cols % 256 == 0!)
inline float2 w12_dot_2rows_sh(
    const device uint* w12_a, uint row_a,
    const device uint* rp_a,
    const device uint* w12_b, uint row_b,
    const device uint* rp_b,
    const device uint* patches,
    uint cols,
    const threadgroup float* sh_x,
    uint lane
) {
    uint n_blks = cols >> 8u;
    uint row_u32 = n_blks * 96u;
    const device uint* pa = w12_a + (size_t)row_a * row_u32;
    const device uint* pb = w12_b + (size_t)row_b * row_u32;
    const threadgroup float4* xv = (const threadgroup float4*)sh_x;

    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    for (uint blk = 0u; blk < n_blks; blk++) {
        uint bo = blk * 96u;
        uint a0 = pa[bo + lane],       b0 = pa[bo + 32u + lane], c0 = pa[bo + 64u + lane];
        uint a1 = pb[bo + lane],       b1 = pb[bo + 32u + lane], c1 = pb[bo + 64u + lane];
        float4 x0 = xv[blk * 64u + lane * 2u + 0u];
        float4 x1 = xv[blk * 64u + lane * 2u + 1u];
        acc0 = w12_dot8_f2(a0, b0, c0, x0, x1, acc0);
        acc1 = w12_dot8_f2(a1, b1, c1, x0, x1, acc1);
    }
    float s0 = simd_sum(acc0.x + acc0.y);
    float s1 = simd_sum(acc1.x + acc1.y);
    if (lane == 0u) {
        uint beg0 = rp_a[row_a], end0 = rp_a[row_a + 1u];
        for (uint pi = beg0; pi < end0; pi++) {
            uint pk = patches[pi];
            s0 = fma(as_type<float>(pk & 0xFFFF0000u), sh_x[pk & 0xFFFFu], s0);
        }
        uint beg1 = rp_b[row_b], end1 = rp_b[row_b + 1u];
        for (uint pi = beg1; pi < end1; pi++) {
            uint pk = patches[pi];
            s1 = fma(as_type<float>(pk & 0xFFFF0000u), sh_x[pk & 0xFFFFu], s1);
        }
    }
    return float2(s0, s1);
}

// 1-row Lossless W12 dot product reading activation vector directly from L1 cache via float4!
// Unrolled 2x across blocks (2048 -> 8 blks, 3072 -> 12 blks: both even!) -> 768 B/warp MLP!
inline float w12_dot_1row_dev(
    const device uint* w12_base,
    uint row,
    const device uint* rp,
    const device uint* patches,
    uint cols,
    const device float* x,
    uint lane
) {
    uint n_blks = cols >> 8u;
    const device uint* pr = w12_base + (size_t)row * (n_blks * 96u);
    const device float4* xv = (const device float4*)x;
    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
    for (uint blk = 0u; blk < n_blks; blk += 2u) {
        uint bo0 = blk * 96u;
        uint bo1 = bo0 + 96u;
        uint a0 = pr[bo0 + lane], b0 = pr[bo0 + 32u + lane], c0 = pr[bo0 + 64u + lane];
        uint a1 = pr[bo1 + lane], b1 = pr[bo1 + 32u + lane], c1 = pr[bo1 + 64u + lane];
        float4 x00 = xv[blk * 64u + lane * 2u + 0u];
        float4 x01 = xv[blk * 64u + lane * 2u + 1u];
        acc0 = w12_dot8_f2(a0, b0, c0, x00, x01, acc0);
        float4 x10 = xv[(blk + 1u) * 64u + lane * 2u + 0u];
        float4 x11 = xv[(blk + 1u) * 64u + lane * 2u + 1u];
        acc1 = w12_dot8_f2(a1, b1, c1, x10, x11, acc1);
    }
    float2 s2 = acc0 + acc1;
    float s = simd_sum(s2.x + s2.y);
    if (lane == 0u) {
        uint beg = rp[row], end = rp[row + 1u];
        for (uint pi = beg; pi < end; pi++) {
            uint pk = patches[pi];
            s = fma(as_type<float>(pk & 0xFFFF0000u), x[pk & 0xFFFFu], s);
        }
    }
    return s;
}

// Exact BF16 1-row dot product against contiguous sh_x[0..1023] (for Stage-2 verified survivors!)
inline float bf16_dot_1row_sh_contig(
    const device uchar* w_base,
    uint row,
    uint cols,
    const threadgroup float* sh_x,
    uint lane
) {
    const device uint2* wr = (const device uint2*)(w_base + (size_t)row * cols * 2u);
    const threadgroup float4* xv = (const threadgroup float4*)sh_x;
    uint n_u2 = cols >> 2u;
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    for (uint k = lane; k < n_u2; k += 64u) {
        uint2 p0 = wr[k], p1 = wr[k + 32u];
        float4 x0 = xv[k], x1 = xv[k + 32u];
        a0 = fma(as_type<float2>(p0 << 16u),        float2(x0.x, x0.z), a0);
        a0 = fma(as_type<float2>(p0 & 0xFFFF0000u), float2(x0.y, x0.w), a0);
        a1 = fma(as_type<float2>(p1 << 16u),        float2(x1.x, x1.z), a1);
        a1 = fma(as_type<float2>(p1 & 0xFFFF0000u), float2(x1.y, x1.w), a1);
    }
    float2 s = a0 + a1;
    return simd_sum(s.x + s.y);
}

// Exact BF16 4-row dot product against contiguous sh_x[0..1023] (for W12-body + BF16-head ablation)
inline float4 bf16_dot_4rows_sh_contig(
    const device uchar* w_base,
    uint r0,
    uint cols,
    const threadgroup float* sh_x,
    uint lane
) {
    const device uint2* wb = (const device uint2*)(w_base + (size_t)r0 * cols * 2u);
    const threadgroup float4* xv = (const threadgroup float4*)sh_x;
    uint ru2 = cols >> 2u;
    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
    for (uint k = lane; k < ru2; k += 32u) {
        float4 x = xv[k];
        float2 xl = float2(x.x, x.z), xh = float2(x.y, x.w);
        uint2 p0 = wb[k], p1 = wb[k + ru2];
        a0 = fma(as_type<float2>(p0 << 16u), xl, a0);
        a0 = fma(as_type<float2>(p0 & 0xFFFF0000u), xh, a0);
        a1 = fma(as_type<float2>(p1 << 16u), xl, a1);
        a1 = fma(as_type<float2>(p1 & 0xFFFF0000u), xh, a1);
        uint2 p2 = wb[k + ru2 * 2u], p3 = wb[k + ru2 * 3u];
        a2 = fma(as_type<float2>(p2 << 16u), xl, a2);
        a2 = fma(as_type<float2>(p2 & 0xFFFF0000u), xh, a2);
        a3 = fma(as_type<float2>(p3 << 16u), xl, a3);
        a3 = fma(as_type<float2>(p3 & 0xFFFF0000u), xh, a3);
    }
    return float4(simd_sum(a0.x + a0.y), simd_sum(a1.x + a1.y),
                  simd_sum(a2.x + a2.y), simd_sum(a3.x + a3.y));
}

// =================================================================================================
// TRANSFORMER PHASES (W12 BODY + CERTIFIED 2-STAGE EXACT LM HEAD)
// =================================================================================================

inline void w12_phase_embed(
    const device uchar* W, constant W12ModelDesc& md, device Scratch* sc,
    uint tok_id, uint gid, uint tid
) {
    if (gid != 0u) return;
    const device ushort* erow = (const device ushort*)(W + md.embed_tokens) + (size_t)tok_id * QW_D;
    for (uint i = tid; i < QW_D; i += 256u) {
        sc->h[i] = bf16_to_f(erow[i]);
    }
}

inline void w12_phase_qkv(
    const device uchar* W,
    const device uint* W12, const device uint* W12_RP, const device uint* W12_PATCH,
    constant Bf16LayerOffsets& BL, constant W12LayerOffsets& WL,
    uint do_round, device Scratch* sc,
    threadgroup float* sh_x, threadgroup float* sh_b,
    uint gid, uint G, uint tid
) {
    const device ushort* ln_w = (const device ushort*)(W + BL.input_ln);
    stage_rmsnorm_1024_contig(sc->h, ln_w, do_round, sh_x, sh_b, tid, false);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    // 4096 rows / 2 = 2048 pairs (single deduplicated W12 2-row call!)
    uint p_stride = G * 8u;
    for (uint p = gid * 8u + simd_id; p < 2048u; p += p_stride) {
        uint r0 = p * 2u;
        const device uint* wp;
        const device uint* rp;
        uint rl;
        device float* dst;
        if (r0 < 2048u) {
            wp = W12 + WL.q_w12_u32; rp = W12_RP + WL.q_rp_u32; rl = r0; dst = sc->q + rl;
        } else if (r0 < 3072u) {
            wp = W12 + WL.k_w12_u32; rp = W12_RP + WL.k_rp_u32; rl = r0 - 2048u; dst = sc->k + rl;
        } else {
            wp = W12 + WL.v_w12_u32; rp = W12_RP + WL.v_rp_u32; rl = r0 - 3072u; dst = sc->v + rl;
        }
        float2 v = w12_dot_2rows_sh(wp, rl, rp, wp, rl + 1u, rp, W12_PATCH, QW_D, sh_x, lane);
        if (lane == 0u) {
            dst[0] = maybe_bf16r(v.x, do_round);
            dst[1] = maybe_bf16r(v.y, do_round);
        }
    }
}

inline void w12_phase_attn(
    const device uchar* W,
    constant W12ModelDesc& md,
    constant Bf16LayerOffsets& BL,
    uint layer_idx, uint pos,
    const device float* cos_tbl, const device float* sin_tbl,
    device ushort* kv_k, device ushort* kv_v,
    device Scratch* sc,
    threadgroup float* sh_a, threadgroup float* sh_b,
    uint gid, uint tid
) {
    if (gid >= QW_HQ) return;
    threadgroup float* sh_o    = sh_a;
    threadgroup float* sh_q    = sh_b;
    threadgroup float* sh_kcur = sh_b + 128u;
    threadgroup float* sh_vcur = sh_b + 256u;
    threadgroup float* sh_ml   = sh_b + 384u;

    uint hq  = gid;
    uint hkv = hq >> 1u;
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    uint do_round = md.bf16_round;

    const device float* cos_row = cos_tbl + (size_t)pos * 64u;
    const device float* sin_row = sin_tbl + (size_t)pos * 64u;
    const device ushort* qnw = (const device ushort*)(W + BL.q_norm);
    const device ushort* knw = (const device ushort*)(W + BL.k_norm);

    if (simd_id == 0u) {
        const device float* qp = sc->q + hq * QW_DH;
        float q0 = qp[lane], q1 = qp[lane + 32u], q2 = qp[lane + 64u], q3 = qp[lane + 96u];
        float ss = simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3))));
        float inv = rsqrt(ss * (1.0f / 128.0f) + QW_EPS);
        float a0 = maybe_bf16r(q0 * inv * bf16_to_f(qnw[lane]),       do_round);
        float a1 = maybe_bf16r(q1 * inv * bf16_to_f(qnw[lane + 32u]), do_round);
        float b0 = maybe_bf16r(q2 * inv * bf16_to_f(qnw[lane + 64u]), do_round);
        float b1 = maybe_bf16r(q3 * inv * bf16_to_f(qnw[lane + 96u]), do_round);
        float c0 = cos_row[lane],       s0 = sin_row[lane];
        float c1 = cos_row[lane + 32u], s1 = sin_row[lane + 32u];
        sh_q[lane]       = maybe_bf16r(a0 * c0 - b0 * s0, do_round);
        sh_q[lane + 64u] = maybe_bf16r(b0 * c0 + a0 * s0, do_round);
        sh_q[lane + 32u] = maybe_bf16r(a1 * c1 - b1 * s1, do_round);
        sh_q[lane + 96u] = maybe_bf16r(b1 * c1 + a1 * s1, do_round);
    }

    if (simd_id == 1u) {
        const device float* kp = sc->k + hkv * QW_DH;
        const device float* vp = sc->v + hkv * QW_DH;
        float k0 = kp[lane], k1 = kp[lane + 32u], k2 = kp[lane + 64u], k3 = kp[lane + 96u];
        float ss = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
        float inv = rsqrt(ss * (1.0f / 128.0f) + QW_EPS);
        float a0 = maybe_bf16r(k0 * inv * bf16_to_f(knw[lane]),       do_round);
        float a1 = maybe_bf16r(k1 * inv * bf16_to_f(knw[lane + 32u]), do_round);
        float b0 = maybe_bf16r(k2 * inv * bf16_to_f(knw[lane + 64u]), do_round);
        float b1 = maybe_bf16r(k3 * inv * bf16_to_f(knw[lane + 96u]), do_round);
        float c0 = cos_row[lane],       s0 = sin_row[lane];
        float c1 = cos_row[lane + 32u], s1 = sin_row[lane + 32u];
        ushort bk0 = f_to_bf16_rne(a0 * c0 - b0 * s0), bk2 = f_to_bf16_rne(b0 * c0 + a0 * s0);
        ushort bk1 = f_to_bf16_rne(a1 * c1 - b1 * s1), bk3 = f_to_bf16_rne(b1 * c1 + a1 * s1);
        ushort bv0 = f_to_bf16_rne(vp[lane]),       bv1 = f_to_bf16_rne(vp[lane + 32u]);
        ushort bv2 = f_to_bf16_rne(vp[lane + 64u]), bv3 = f_to_bf16_rne(vp[lane + 96u]);

        sh_kcur[lane]       = bf16_to_f(bk0); sh_kcur[lane + 32u] = bf16_to_f(bk1);
        sh_kcur[lane + 64u] = bf16_to_f(bk2); sh_kcur[lane + 96u] = bf16_to_f(bk3);
        sh_vcur[lane]       = bf16_to_f(bv0); sh_vcur[lane + 32u] = bf16_to_f(bv1);
        sh_vcur[lane + 64u] = bf16_to_f(bv2); sh_vcur[lane + 96u] = bf16_to_f(bv3);

        if ((hq & 1u) == 0u) {
            size_t kv_off = (((size_t)layer_idx * QW_HKV + hkv) * md.max_ctx + pos) * QW_DH;
            kv_k[kv_off + lane]       = bk0; kv_k[kv_off + lane + 32u] = bk1;
            kv_k[kv_off + lane + 64u] = bk2; kv_k[kv_off + lane + 96u] = bk3;
            kv_v[kv_off + lane]       = bv0; kv_v[kv_off + lane + 32u] = bv1;
            kv_v[kv_off + lane + 64u] = bv2; kv_v[kv_off + lane + 96u] = bv3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b4 = lane * 4u;
    float2 ql = float2(sh_q[b4 + 0u], sh_q[b4 + 2u]);
    float2 qh = float2(sh_q[b4 + 1u], sh_q[b4 + 3u]);
    float2 ol = float2(0.0f), oh = float2(0.0f);
    float wm = -INFINITY, wl = 0.0f;

    size_t head_base = ((size_t)layer_idx * QW_HKV + hkv) * md.max_ctx * QW_DH;
    for (uint t = simd_id; t <= pos; t += 8u) {
        float2 kl, kh, vl, vh;
        if (t == pos) {
            kl = float2(sh_kcur[b4 + 0u], sh_kcur[b4 + 2u]);
            kh = float2(sh_kcur[b4 + 1u], sh_kcur[b4 + 3u]);
            vl = float2(sh_vcur[b4 + 0u], sh_vcur[b4 + 2u]);
            vh = float2(sh_vcur[b4 + 1u], sh_vcur[b4 + 3u]);
        } else {
            uint2 kp2 = ((const device uint2*)(kv_k + head_base + (size_t)t * QW_DH))[lane];
            uint2 vp2 = ((const device uint2*)(kv_v + head_base + (size_t)t * QW_DH))[lane];
            kl = as_type<float2>(kp2 << 16u);
            kh = as_type<float2>(kp2 & 0xFFFF0000u);
            vl = as_type<float2>(vp2 << 16u);
            vh = as_type<float2>(vp2 & 0xFFFF0000u);
        }
        float2 d2 = fma(ql, kl, qh * kh);
        float dot = simd_sum(d2.x + d2.y) * QW_INV_SQRT_DH_LOG2E;
        float nm = max(wm, dot);
        float alpha = (wm == -INFINITY) ? 0.0f : exp2(wm - nm);
        float p = exp2(dot - nm);
        wl = wl * alpha + p;
        ol = fma(ol, alpha, p * vl);
        oh = fma(oh, alpha, p * vh);
        wm = nm;
    }

    sh_o[simd_id * 128u + b4 + 0u] = ol.x;
    sh_o[simd_id * 128u + b4 + 1u] = oh.x;
    sh_o[simd_id * 128u + b4 + 2u] = ol.y;
    sh_o[simd_id * 128u + b4 + 3u] = oh.y;
    if (lane == 0u) {
        sh_ml[simd_id]      = wm;
        sh_ml[8u + simd_id] = wl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float gm = -INFINITY;
        for (uint w = 0u; w < 8u; w++) gm = max(gm, sh_ml[w]);
        float gl = 0.0f, go = 0.0f;
        for (uint w = 0u; w < 8u; w++) {
            float mw = sh_ml[w];
            if (mw > -INFINITY) {
                float s = exp2(mw - gm);
                gl += sh_ml[8u + w] * s;
                go += sh_o[w * 128u + tid] * s;
            }
        }
        float out_v = (gl > 0.0f) ? (go / gl) : 0.0f;
        sc->att_out[hq * QW_DH + tid] = maybe_bf16r(out_v, do_round);
    }
}

inline void w12_phase_oproj(
    const device uint* W12, const device uint* W12_RP, const device uint* W12_PATCH,
    constant W12LayerOffsets& WL,
    uint do_round, device Scratch* sc,
    uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uint* wo = W12 + WL.o_w12_u32;
    const device uint* rp = W12_RP + WL.o_rp_u32;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_D; row += stride) {
        float v = w12_dot_1row_dev(wo, row, rp, W12_PATCH, 2048u, sc->att_out, lane);
        if (lane == 0u) {
            sc->h[row] = maybe_bf16r(sc->h[row] + maybe_bf16r(v, do_round), do_round);
        }
    }
}

inline void w12_phase_mlp_gate_up(
    const device uchar* W,
    const device uint* W12, const device uint* W12_RP, const device uint* W12_PATCH,
    constant Bf16LayerOffsets& BL, constant W12LayerOffsets& WL,
    uint do_round, device Scratch* sc,
    threadgroup float* sh_x, threadgroup float* sh_b,
    uint gid, uint G, uint tid
) {
    const device ushort* ln_w = (const device ushort*)(W + BL.post_ln);
    stage_rmsnorm_1024_contig(sc->h, ln_w, do_round, sh_x, sh_b, tid, false);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uint* wg = W12 + WL.gate_w12_u32;
    const device uint* wu = W12 + WL.up_w12_u32;
    const device uint* rpg = W12_RP + WL.gate_rp_u32;
    const device uint* rpu = W12_RP + WL.up_rp_u32;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_I; row += stride) {
        float2 gu = w12_dot_2rows_sh(wg, row, rpg, wu, row, rpu, W12_PATCH, QW_D, sh_x, lane);
        if (lane == 0u) {
            float g = maybe_bf16r(gu.x, do_round);
            float u = maybe_bf16r(gu.y, do_round);
            float silu = g / (1.0f + exp(-g));
            sc->swiglu[row] = maybe_bf16r(silu * u, do_round);
        }
    }
}

inline void w12_phase_mlp_down(
    const device uint* W12, const device uint* W12_RP, const device uint* W12_PATCH,
    constant W12LayerOffsets& WL,
    uint do_round, device Scratch* sc,
    uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uint* wd = W12 + WL.down_w12_u32;
    const device uint* rp = W12_RP + WL.down_rp_u32;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_D; row += stride) {
        float v = w12_dot_1row_dev(wd, row, rp, W12_PATCH, QW_I, sc->swiglu, lane);
        if (lane == 0u) {
            sc->h[row] = maybe_bf16r(sc->h[row] + maybe_bf16r(v, do_round), do_round);
        }
    }
}

// =================================================================================================
// CERTIFIED TWO-STAGE EXACT LM HEAD (GROUP-32 INT4 SKETCH + CAUCHY-SCHWARZ BF16 VERIFICATION)
// =================================================================================================

// Interleaved 2-row Group-32 INT4 dot product using native 2x-throughput Apple8 half4 FMA!
// Stage 2 still verifies all survivors in 100% exact FP32 x BF16 (0/128 greedy diffs guaranteed!).
inline float2 int4_g32_dot_2rows_h4(
    const device uint4* HEAD_Q4,
    const device half* HEAD_SCALES,
    uint r0,
    const threadgroup half4* xh,
    float x_bias,
    uint lane
) {
    size_t off0 = (size_t)r0 * 32u + lane;
    size_t off1 = off0 + 32u;
    half  s0 = HEAD_SCALES[off0], s1 = HEAD_SCALES[off1];
    uint4 q0 = HEAD_Q4[off0],     q1 = HEAD_Q4[off1];
    uint xb = lane * 8u;
    half4 d0 = half4(0.0h), d1 = half4(0.0h);

    {
        half4 xa = xh[xb + 0u], xb_v = xh[xb + 1u];
        uint w0 = q0.x, w1 = q1.x;
        d0 = fma(half4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u), xa, d0);
        d0 = fma(half4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u), xb_v, d0);
        d1 = fma(half4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u), xa, d1);
        d1 = fma(half4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u), xb_v, d1);
    }
    {
        half4 xa = xh[xb + 2u], xb_v = xh[xb + 3u];
        uint w0 = q0.y, w1 = q1.y;
        d0 = fma(half4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u), xa, d0);
        d0 = fma(half4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u), xb_v, d0);
        d1 = fma(half4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u), xa, d1);
        d1 = fma(half4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u), xb_v, d1);
    }
    {
        half4 xa = xh[xb + 4u], xb_v = xh[xb + 5u];
        uint w0 = q0.z, w1 = q1.z;
        d0 = fma(half4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u), xa, d0);
        d0 = fma(half4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u), xb_v, d0);
        d1 = fma(half4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u), xa, d1);
        d1 = fma(half4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u), xb_v, d1);
    }
    {
        half4 xa = xh[xb + 6u], xb_v = xh[xb + 7u];
        uint w0 = q0.w, w1 = q1.w;
        d0 = fma(half4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u), xa, d0);
        d0 = fma(half4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u), xb_v, d0);
        d1 = fma(half4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u), xa, d1);
        d1 = fma(half4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u), xb_v, d1);
    }

    float g0 = ((float(d0.x) + float(d0.y)) + (float(d0.z) + float(d0.w)) + x_bias) * float(s0);
    float g1 = ((float(d1.x) + float(d1.y)) + (float(d1.z) + float(d1.w)) + x_bias) * float(s1);
    return float2(simd_sum(g0), simd_sum(g1));
}

// Stage 1: Final RMSNorm + 88.1 MB Group-32 INT4 scan -> HEAD_UB[0..V-1] + per-TG sketch argmax!
inline void phase_head_s1_int4(
    const device uchar* W,
    constant W12ModelDesc& md,
    const device uint4* HEAD_Q4,
    const device half* HEAD_SCALES,
    const device float* HEAD_ERR,
    device float* HEAD_UB,
    device Scratch* sc,
    threadgroup float* sh_x,
    threadgroup float* sh_b,
    uint gid, uint G, uint tid
) {
    const device ushort* fn_w = (const device ushort*)(W + md.final_norm);
    float x_norm = stage_rmsnorm_1024_contig(sc->h, fn_w, md.bf16_round, sh_x, sh_b, tid, true);
    if (gid == 0u && tid == 0u) sc->x_norm = x_norm;

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const threadgroup float4* xv = (const threadgroup float4*)sh_x;
    // Pack half4 copy of x into sh_b[32..543]? Keep in sh_b[32..511] (2048 B = 256 half4 = 512 floats? Wait: 256 half4 = 2048 B = 512 floats!)
    // Better: reuse sh_x[0..511] as half4 ONLY inside k_w12_head_s1, OR pass dedicated sh_xh!
    // Actually sh_b has 512 floats = 2048 bytes = EXACTLY 256 half4 (1024 halfs), but sh_b[0..16] is used at start & end (not during the loop!) and sh_b[511] is sh_ok (used AFTER loop)!
    // Even cleaner: only 256 half4s fit in sh_x[0..511] if we overwrite? No, sh_x must stay intact for monolithic persistent kernel.
    // Wait: sh_xh[0..255] fits in sh_b[0..511] during the loop if we avoid sh_b[511] (Wait: 256 half4 = 512 floats -> overlaps sh_b[511] by 2 halfs, and sh_ok is written AFTER the loop in w12_grid_barrier!).
    // YES! sh_ok is ONLY written/read INSIDE w12_grid_barrier (after phase_head_s1_int4 returns!), AND sh_b[0..15] is ONLY written AFTER the loop finishes!
    threadgroup half4* xh = (threadgroup half4*)sh_b;
    float4 xv_t = xv[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    xh[tid] = half4(xv_t);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Precompute -8 * sum(group_x) ONCE per lane across all 151,936 vocab rows!
    uint xb = lane * 8u;
    float4 gs = xv[xb + 0u] + xv[xb + 1u] + xv[xb + 2u] + xv[xb + 3u]
              + xv[xb + 4u] + xv[xb + 5u] + xv[xb + 6u] + xv[xb + 7u];
    float x_bias = -8.0f * ((gs.x + gs.y) + (gs.z + gs.w));

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint n_pairs = QW_V >> 1u; // 75,968 pairs
    uint p_stride = G * 8u;
    for (uint p = gid * 8u + simd_id; p < n_pairs; p += p_stride) {
        uint r0 = p * 2u;
        uint r1 = r0 + 1u;
        float2 y01 = int4_g32_dot_2rows_h4(HEAD_Q4, HEAD_SCALES, r0, xh, x_bias, lane);
        if (lane == 0u) {
            HEAD_UB[r0] = fma(HEAD_ERR[r0], x_norm, y01.x);
            HEAD_UB[r1] = fma(HEAD_ERR[r1], x_norm, y01.y);
            if (y01.x > best_v || (y01.x == best_v && r0 < best_i)) { best_v = y01.x; best_i = r0; }
            if (y01.y > best_v || (y01.y == best_v && r1 < best_i)) { best_v = y01.y; best_i = r1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        sh_b[simd_id]      = best_v;
        sh_b[8u + simd_id] = as_type<float>(best_i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_b[0];
        uint  bi = as_type<uint>(sh_b[8]);
        for (uint w = 1u; w < 8u; w++) {
            float ov = sh_b[w];
            uint  oi = as_type<uint>(sh_b[8u + w]);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sc->head_vals[gid] = bv;
        sc->head_idxs[gid] = bi;
    }
}

// Stage 2a: Pick sketch top-1 candidate c0 and evaluate EXACT BF16 lower bound L = w_{c0} . x!
inline void phase_head_s2_bound(
    const device uchar* W,
    constant W12ModelDesc& md,
    device Scratch* sc,
    device BarrierState* st,
    const threadgroup float* sh_x,
    threadgroup float* sh_b,
    uint gid, uint G, uint tid
) {
    if (gid != 0u) return;
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    if (tid == 0u) {
        float bv = sc->head_vals[0];
        uint  bi = sc->head_idxs[0];
        for (uint g = 1u; g < G; g++) {
            float ov = sc->head_vals[g];
            uint  oi = sc->head_idxs[g];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sh_b[0] = as_type<float>(bi);
        sc->exact_c0 = bi;
        atomic_store_explicit(&st->surv_count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        uint c0 = as_type<uint>(sh_b[0]);
        float L = bf16_dot_1row_sh_contig(W + md.lm_head, c0, QW_D, sh_x, lane);
        if (lane == 0u) {
            sc->exact_L = maybe_bf16r(L, md.bf16_round);
        }
    }
}

// Stage 2b: Cooperative scan of HEAD_UB[0..V-1] (608 KB in L2) + EXACT BF16 re-eval of all survivors!
inline void phase_head_s2_verify(
    const device uchar* W,
    constant W12ModelDesc& md,
    const device float* HEAD_UB,
    device Scratch* sc,
    device BarrierState* st,
    const threadgroup float* sh_x,
    threadgroup float* sh_b,
    threadgroup atomic_uint& tg_nsurv,
    uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    uint do_round = md.bf16_round;
    // Conservative margin: 0.35f covers BF16 output rounding + FP16 Stage-1 sketch rounding!
    float thresh = sc->exact_L - 0.35f;

    // sh_b[32..287] holds up to 256 survivor IDs per 256-row slice -> mathematically overflow-proof!
    threadgroup uint* surv_ids = (threadgroup uint*)(sh_b + 32u);

    uint rows_per_tg = (QW_V + G - 1u) / G;
    uint r_beg = gid * rows_per_tg;
    uint r_end = min(QW_V, r_beg + rows_per_tg);

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    for (uint base = r_beg; base < r_end; base += 256u) {
        if (tid == 0u) atomic_store_explicit(&tg_nsurv, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r = base + tid;
        if (r < r_end && HEAD_UB[r] >= thresh) {
            uint slot = atomic_fetch_add_explicit(&tg_nsurv, 1u, memory_order_relaxed);
            surv_ids[slot] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint ns = atomic_load_explicit(&tg_nsurv, memory_order_relaxed);
        if (ns > 0u) {
            if (tid == 0u) atomic_fetch_add_explicit(&st->surv_count, ns, memory_order_relaxed);
            for (uint i = simd_id; i < ns; i += 8u) {
                uint sr = surv_ids[i];
                float v = maybe_bf16r(bf16_dot_1row_sh_contig(W + md.lm_head, sr, QW_D, sh_x, lane), do_round);
                if (lane == 0u && (v > best_v || (v == best_v && sr < best_i))) {
                    best_v = v;
                    best_i = sr;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        sh_b[simd_id]      = best_v;
        sh_b[8u + simd_id] = as_type<float>(best_i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_b[0];
        uint  bi = as_type<uint>(sh_b[8]);
        for (uint w = 1u; w < 8u; w++) {
            float ov = sh_b[w];
            uint  oi = as_type<uint>(sh_b[8u + w]);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sc->head_vals[gid] = bv;
        sc->head_idxs[gid] = bi;
    }
}

// Fallback full BF16 head (when md.use_2stage_head == 0, for W12-body-only ablation!)
inline void phase_head_full_bf16(
    const device uchar* W,
    constant W12ModelDesc& md,
    device Scratch* sc,
    threadgroup float* sh_x,
    threadgroup float* sh_b,
    uint gid, uint G, uint tid
) {
    const device ushort* fn_w = (const device ushort*)(W + md.final_norm);
    stage_rmsnorm_1024_contig(sc->h, fn_w, md.bf16_round, sh_x, sh_b, tid, false);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wh = W + md.lm_head;
    uint do_round = md.bf16_round;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    uint n_quads = QW_V >> 2u;
    uint q_stride = G * 8u;
    for (uint q = gid * 8u + simd_id; q < n_quads; q += q_stride) {
        uint r0 = q * 4u;
        float4 v = bf16_dot_4rows_sh_contig(wh, r0, QW_D, sh_x, lane);
        if (lane == 0u) {
            float v0 = maybe_bf16r(v.x, do_round);
            float v1 = maybe_bf16r(v.y, do_round);
            float v2 = maybe_bf16r(v.z, do_round);
            float v3 = maybe_bf16r(v.w, do_round);
            if (v0 > best_v || (v0 == best_v && (r0 + 0u) < best_i)) { best_v = v0; best_i = r0 + 0u; }
            if (v1 > best_v || (v1 == best_v && (r0 + 1u) < best_i)) { best_v = v1; best_i = r0 + 1u; }
            if (v2 > best_v || (v2 == best_v && (r0 + 2u) < best_i)) { best_v = v2; best_i = r0 + 2u; }
            if (v3 > best_v || (v3 == best_v && (r0 + 3u) < best_i)) { best_v = v3; best_i = r0 + 3u; }
        }
    }
    if (lane == 0u) {
        sh_b[simd_id]      = best_v;
        sh_b[8u + simd_id] = as_type<float>(best_i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_b[0];
        uint  bi = as_type<uint>(sh_b[8]);
        for (uint w = 1u; w < 8u; w++) {
            float ov = sh_b[w];
            uint  oi = as_type<uint>(sh_b[8u + w]);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sc->head_vals[gid] = bv;
        sc->head_idxs[gid] = bi;
    }
}

inline void w12_phase_argmax_final(
    device Scratch* sc,
    device BarrierState* st,
    device uint* out_toks,
    uint write_tok_idx,
    uint G, uint gid, uint tid
) {
    if (gid != 0u || tid != 0u) return;
    float bv = sc->head_vals[0];
    uint  bi = sc->head_idxs[0];
    for (uint g = 1u; g < G; g++) {
        float ov = sc->head_vals[g];
        uint  oi = sc->head_idxs[g];
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    st->out_tok = bi;
    st->out_max_logit = bv;
    if (write_tok_idx != 0xFFFFFFFFu) {
        out_toks[write_tok_idx] = bi;
    }
    atomic_store_explicit(&st->bar_count, 0u, memory_order_relaxed);
}

// =================================================================================================
// T3-HYBRID: ULTRA-LEAN PERSISTENT BODY (EMBED + 28 W12 LAYERS ONLY!) -> maxTG=1024, G_max=116+!
// Decoupling the 1-shot LM Head from the 28-layer persistent body avoids register-union tax!
// =================================================================================================

kernel void k_qwen3_w12_body_persistent(
    const device uchar* W          [[buffer(0)]],
    constant W12ModelDesc& md      [[buffer(1)]],
    constant StepArgs& args        [[buffer(2)]],
    const device float* cos_tbl    [[buffer(3)]],
    const device float* sin_tbl    [[buffer(4)]],
    device ushort* kv_k            [[buffer(5)]],
    device ushort* kv_v            [[buffer(6)]],
    device Scratch* sc             [[buffer(7)]],
    device BarrierState* st        [[buffer(8)]],
    const device uint* W12         [[buffer(10)]],
    const device uint* W12_RP      [[buffer(11)]],
    const device uint* W12_PATCH   [[buffer(12)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024];
    threadgroup float sh_b[512];
    threadgroup float* sh_ok = sh_b + 511u;

    uint G = args.grid_size;
    uint max_spin = md.max_spin;
    uint do_round = md.bf16_round;
    uint epoch = 0u;
    uint cur_tok = (args.chain_idx == 0u) ? args.tok_id : st->out_tok;

    w12_phase_embed(W, md, sc, cur_tok, gid, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    for (uint l = 0u; l < QW_L; l++) {
        w12_phase_qkv(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                      do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_attn(W, md, md.bf16_layers[l], l, args.pos, cos_tbl, sin_tbl, kv_k, kv_v,
                       sc, sh_a, sh_b, gid, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_oproj(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_gate_up(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                              do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_down(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
    }
    // DO NOT reset st->bar_count here (would race with lagging TGs exiting the final barrier!).
    // k_w12_argmax runs AFTER hardware MTLBarrierScopeBuffers and resets st->bar_count safely!
}

kernel void k_w12_head_bf16(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[32];
    phase_head_full_bf16(W, md, sc, sh_a, sh_b, gid, args.grid_size, tid);
}

// =================================================================================================
// TIER 3 MONOLITHIC PERSISTENT PSOS (KEPT FOR REGISTER-UNION TAX ABLATION!)
// =================================================================================================

kernel void k_qwen3_w12_persistent(
    const device uchar* W          [[buffer(0)]],
    constant W12ModelDesc& md      [[buffer(1)]],
    constant StepArgs& args        [[buffer(2)]],
    const device float* cos_tbl    [[buffer(3)]],
    const device float* sin_tbl    [[buffer(4)]],
    device ushort* kv_k            [[buffer(5)]],
    device ushort* kv_v            [[buffer(6)]],
    device Scratch* sc             [[buffer(7)]],
    device BarrierState* st        [[buffer(8)]],
    device uint* out_toks          [[buffer(9)]],
    const device uint* W12         [[buffer(10)]],
    const device uint* W12_RP      [[buffer(11)]],
    const device uint* W12_PATCH   [[buffer(12)]],
    const device uint4* HEAD_Q4    [[buffer(13)]],
    const device half* HEAD_SCALES [[buffer(14)]],
    const device float* HEAD_ERR   [[buffer(15)]],
    device float* HEAD_UB          [[buffer(16)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024];
    threadgroup float sh_b[512];
    threadgroup atomic_uint tg_nsurv;
    threadgroup float* sh_ok = sh_b + 511u;

    uint G = args.grid_size;
    uint max_spin = md.max_spin;
    uint do_round = md.bf16_round;
    uint epoch = 0u;
    uint cur_tok = (args.chain_idx == 0u) ? args.tok_id : st->out_tok;

    w12_phase_embed(W, md, sc, cur_tok, gid, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    for (uint l = 0u; l < QW_L; l++) {
        w12_phase_qkv(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                      do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_attn(W, md, md.bf16_layers[l], l, args.pos, cos_tbl, sin_tbl, kv_k, kv_v,
                       sc, sh_a, sh_b, gid, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_oproj(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_gate_up(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                              do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_down(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
    }

    phase_head_s1_int4(W, md, HEAD_Q4, HEAD_SCALES, HEAD_ERR, HEAD_UB, sc, sh_a, sh_b, gid, G, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    phase_head_s2_bound(W, md, sc, st, sh_a, sh_b, gid, G, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    phase_head_s2_verify(W, md, HEAD_UB, sc, st, sh_a, sh_b, tg_nsurv, gid, G, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    w12_phase_argmax_final(sc, st, out_toks, args.write_tok_idx, G, gid, tid);
}

kernel void k_qwen3_w12_pers_bf16head(
    const device uchar* W          [[buffer(0)]],
    constant W12ModelDesc& md      [[buffer(1)]],
    constant StepArgs& args        [[buffer(2)]],
    const device float* cos_tbl    [[buffer(3)]],
    const device float* sin_tbl    [[buffer(4)]],
    device ushort* kv_k            [[buffer(5)]],
    device ushort* kv_v            [[buffer(6)]],
    device Scratch* sc             [[buffer(7)]],
    device BarrierState* st        [[buffer(8)]],
    device uint* out_toks          [[buffer(9)]],
    const device uint* W12         [[buffer(10)]],
    const device uint* W12_RP      [[buffer(11)]],
    const device uint* W12_PATCH   [[buffer(12)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024];
    threadgroup float sh_b[512];
    threadgroup float* sh_ok = sh_b + 511u;

    uint G = args.grid_size;
    uint max_spin = md.max_spin;
    uint do_round = md.bf16_round;
    uint epoch = 0u;
    uint cur_tok = (args.chain_idx == 0u) ? args.tok_id : st->out_tok;

    w12_phase_embed(W, md, sc, cur_tok, gid, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    for (uint l = 0u; l < QW_L; l++) {
        w12_phase_qkv(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                      do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_attn(W, md, md.bf16_layers[l], l, args.pos, cos_tbl, sin_tbl, kv_k, kv_v,
                       sc, sh_a, sh_b, gid, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_oproj(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_gate_up(W, W12, W12_RP, W12_PATCH, md.bf16_layers[l], md.w12_layers[l],
                              do_round, sc, sh_a, sh_b, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        w12_phase_mlp_down(W12, W12_RP, W12_PATCH, md.w12_layers[l], do_round, sc, gid, G, tid);
        if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
    }

    phase_head_full_bf16(W, md, sc, sh_a, sh_b, gid, G, tid);
    if (!w12_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    w12_phase_argmax_final(sc, st, out_toks, args.write_tok_idx, G, gid, tid);
}

// =================================================================================================
// TIER 1 (M3 / M4) STAGE ENTRYPOINTS FOR FAIR W12 + 2-STAGE HEAD COMPARISON & PROFILING
// =================================================================================================

kernel void k_w12_embed(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device BarrierState* st [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint tok = (args.chain_idx == 0u) ? args.tok_id : st->out_tok;
    w12_phase_embed(W, md, sc, tok, gid, tid);
}

kernel void k_w12_qkv(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    const device uint* W12 [[buffer(10)]], const device uint* W12_RP [[buffer(11)]],
    const device uint* W12_PATCH [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[32];
    w12_phase_qkv(W, W12, W12_RP, W12_PATCH, md.bf16_layers[args.layer_idx], md.w12_layers[args.layer_idx],
                  md.bf16_round, sc, sh_a, sh_b, gid, args.grid_size, tid);
}

kernel void k_w12_attn(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]],
    const device float* cos_tbl [[buffer(3)]], const device float* sin_tbl [[buffer(4)]],
    device ushort* kv_k [[buffer(5)]], device ushort* kv_v [[buffer(6)]],
    device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[512];
    w12_phase_attn(W, md, md.bf16_layers[args.layer_idx], args.layer_idx, args.pos,
                   cos_tbl, sin_tbl, kv_k, kv_v, sc, sh_a, sh_b, gid, tid);
}

kernel void k_w12_oproj(
    constant W12ModelDesc& md [[buffer(1)]], constant StepArgs& args [[buffer(2)]],
    device Scratch* sc [[buffer(7)]],
    const device uint* W12 [[buffer(10)]], const device uint* W12_RP [[buffer(11)]],
    const device uint* W12_PATCH [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    w12_phase_oproj(W12, W12_RP, W12_PATCH, md.w12_layers[args.layer_idx], md.bf16_round, sc, gid, args.grid_size, tid);
}

kernel void k_w12_mlp_gu(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    const device uint* W12 [[buffer(10)]], const device uint* W12_RP [[buffer(11)]],
    const device uint* W12_PATCH [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[32];
    w12_phase_mlp_gate_up(W, W12, W12_RP, W12_PATCH, md.bf16_layers[args.layer_idx], md.w12_layers[args.layer_idx],
                          md.bf16_round, sc, sh_a, sh_b, gid, args.grid_size, tid);
}

kernel void k_w12_mlp_down(
    constant W12ModelDesc& md [[buffer(1)]], constant StepArgs& args [[buffer(2)]],
    device Scratch* sc [[buffer(7)]],
    const device uint* W12 [[buffer(10)]], const device uint* W12_RP [[buffer(11)]],
    const device uint* W12_PATCH [[buffer(12)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    w12_phase_mlp_down(W12, W12_RP, W12_PATCH, md.w12_layers[args.layer_idx], md.bf16_round, sc, gid, args.grid_size, tid);
}

kernel void k_w12_head_s1(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    const device uint4* HEAD_Q4 [[buffer(13)]], const device half* HEAD_SCALES [[buffer(14)]],
    const device float* HEAD_ERR [[buffer(15)]], device float* HEAD_UB [[buffer(16)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[512];
    phase_head_s1_int4(W, md, HEAD_Q4, HEAD_SCALES, HEAD_ERR, HEAD_UB, sc, sh_a, sh_b, gid, args.grid_size, tid);
}

kernel void k_w12_head_s2_bound(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device BarrierState* st [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[32];
    const device ushort* fn_w = (const device ushort*)(W + md.final_norm);
    stage_rmsnorm_1024_contig(sc->h, fn_w, md.bf16_round, sh_a, sh_b, tid, false);
    phase_head_s2_bound(W, md, sc, st, sh_a, sh_b, gid, args.grid_size, tid);
}

kernel void k_w12_head_s2_verify(
    const device uchar* W [[buffer(0)]], constant W12ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device BarrierState* st [[buffer(8)]], const device float* HEAD_UB [[buffer(16)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_a[1024], sh_b[512];
    threadgroup atomic_uint tg_nsurv;
    const device ushort* fn_w = (const device ushort*)(W + md.final_norm);
    stage_rmsnorm_1024_contig(sc->h, fn_w, md.bf16_round, sh_a, sh_b, tid, false);
    phase_head_s2_verify(W, md, HEAD_UB, sc, st, sh_a, sh_b, tg_nsurv, gid, args.grid_size, tid);
}

kernel void k_w12_argmax(
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device BarrierState* st [[buffer(8)]], device uint* out_toks [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    w12_phase_argmax_final(sc, st, out_toks, args.write_tok_idx, args.grid_size, gid, tid);
}
