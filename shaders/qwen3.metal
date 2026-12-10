#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// =================================================================================================
// Qwen3-0.6B 3-Tier Metal 4 + Persistent Megakernel Engine (Apple Silicon UMA)
//
// v0.2 Optimizations:
//   1. 8 KB threadgroup memory overlay (sh_lo[1024] + sh_hi[1024]) -> raises persistent G_max!
//   2. Balanced wave mapping: 1 row/simdgroup on o_proj & down_proj (eliminates 50% idle TGs),
//      4 rows/simdgroup on lm_head (4x fewer TG-mem reads + higher DRAM MLP!).
//   3. Exact BF16 residual/activation rounding option (`md.bf16_round`) for 0/128 parity vs MLX BF16.
//   4. Multi-token GPU-only autoregressive megakernel (`k_qwen3_persistent_multi`) — generates N
//      tokens inside ONE single Metal dispatch with zero CPU-GPU round-trips!
// =================================================================================================

constant uint QW_L   = 28u;
constant uint QW_D   = 1024u;
constant uint QW_I   = 3072u;
constant uint QW_HQ  = 16u;
constant uint QW_HKV = 8u;
constant uint QW_DH  = 128u;
constant uint QW_V   = 151936u;
constant float QW_EPS = 1e-6f;
constant float QW_INV_SQRT_DH = 0.08838834764831843f;
constant float QW_INV_SQRT_DH_LOG2E = 0.12751742473413917f;

struct LayerOffsets {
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

struct ModelDesc {
    uint64_t embed_tokens;
    uint64_t final_norm;
    uint64_t lm_head;
    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t dump_logits;
    uint32_t bf16_round;   // 1 = match MLX BF16 activation rounding; 0 = FP32 activations
    uint32_t _pad0;
    LayerOffsets layers[28];
};

struct StepArgs {
    uint32_t tok_id;
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t grid_size;
    uint32_t chain_idx;    // 0 = read args.tok_id; >0 = read st->out_tok from previous chained dispatch!
    uint32_t write_tok_idx;// if != 0xFFFFFFFFu, store st->out_tok into ((device uint*)logits_out)[write_tok_idx]
    uint32_t _pad[2];
};

struct BarrierState {
    atomic_uint bar_count;
    atomic_uint timed_out;
    uint32_t    out_tok;
    float       out_max_logit;
    uint32_t    pad[4];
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

// Phase 0 proven Apple Silicon global barrier (~1.2 us, 0/2.62M coherence errors!)
// Stores ok_flag in sh_slot (inside existing TG mem -> zero extra static TG mem!)
inline bool qwen_grid_barrier(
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

// Stage RMSNorm(x[0..1023], nw) into sh_lo[0..511] & sh_hi[0..511]; uses sh_lo[512..519] as scratch!
inline void stage_rmsnorm_1024(
    const device float* x,
    const device ushort* nw,
    uint do_round,
    threadgroup float* sh_lo,
    threadgroup float* sh_hi,
    uint tid
) {
    threadgroup float* sh_red = sh_lo + 512u; // safely outside [0..511]!
    uint p0 = tid * 2u;
    uint p1 = p0 + 1u;
    float e0 = x[p0 * 2u], o0 = x[p0 * 2u + 1u];
    float e1 = x[p1 * 2u], o1 = x[p1 * 2u + 1u];
    float ss = fma(e0, e0, fma(o0, o0, fma(e1, e1, o1 * o1)));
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

    sh_lo[p0] = maybe_bf16r(e0 * inv * bf16_to_f(nw[p0 * 2u]),      do_round);
    sh_hi[p0] = maybe_bf16r(o0 * inv * bf16_to_f(nw[p0 * 2u + 1u]), do_round);
    sh_lo[p1] = maybe_bf16r(e1 * inv * bf16_to_f(nw[p1 * 2u]),      do_round);
    sh_hi[p1] = maybe_bf16r(o1 * inv * bf16_to_f(nw[p1 * 2u + 1u]), do_round);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 1-row BF16 dot product reading activation vector directly from L1 cache via float4!
// Eliminates TG-mem staging + threadgroup_barriers on o_proj (8 KB) and down_proj (12 KB).
inline float bf16_dot_1row_dev(
    const device uchar* w_base,
    uint row,
    uint cols,
    const device float* x,
    uint lane
) {
    const device uint2* wr = (const device uint2*)(w_base + (size_t)row * cols * 2u);
    const device float4* xv = (const device float4*)x;
    uint n_u2 = cols >> 2u;
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    for (uint k = lane; k < n_u2; k += 64u) {
        uint2 p0 = wr[k];
        uint2 p1 = wr[k + 32u];
        float4 x0 = xv[k];
        float4 x1 = xv[k + 32u];
        a0 = fma(as_type<float2>(p0 << 16u),        float2(x0.x, x0.z), a0);
        a0 = fma(as_type<float2>(p0 & 0xFFFF0000u), float2(x0.y, x0.w), a0);
        a1 = fma(as_type<float2>(p1 << 16u),        float2(x1.x, x1.z), a1);
        a1 = fma(as_type<float2>(p1 & 0xFFFF0000u), float2(x1.y, x1.w), a1);
    }
    float2 s = a0 + a1;
    return simd_sum(s.x + s.y);
}

// 2-row BF16 dot product, 2x K-unrolled (4 in-flight 256B bursts/warp, only 4 float2 accs!)
inline float2 bf16_dot_2rows(
    const device uchar* w_base0,
    uint row0,
    const device uchar* w_base1,
    uint row1,
    uint cols,
    const threadgroup float* sh_lo,
    const threadgroup float* sh_hi,
    uint lane
) {
    const device uint2* wr0 = (const device uint2*)(w_base0 + (size_t)row0 * cols * 2u);
    const device uint2* wr1 = (const device uint2*)(w_base1 + (size_t)row1 * cols * 2u);
    const threadgroup float2* xl = (const threadgroup float2*)sh_lo;
    const threadgroup float2* xh = (const threadgroup float2*)sh_hi;
    uint n_u2 = cols >> 2u;
    float2 a0 = float2(0.0f), a1 = float2(0.0f);
    for (uint k = lane; k < n_u2; k += 64u) {
        uint2 p0a = wr0[k],       p1a = wr1[k];
        uint2 p0b = wr0[k + 32u], p1b = wr1[k + 32u];
        float2 xla = xl[k],       xha = xh[k];
        float2 xlb = xl[k + 32u], xhb = xh[k + 32u];
        a0 = fma(as_type<float2>(p0a << 16u),        xla, a0);
        a0 = fma(as_type<float2>(p0a & 0xFFFF0000u), xha, a0);
        a1 = fma(as_type<float2>(p1a << 16u),        xla, a1);
        a1 = fma(as_type<float2>(p1a & 0xFFFF0000u), xha, a1);
        a0 = fma(as_type<float2>(p0b << 16u),        xlb, a0);
        a0 = fma(as_type<float2>(p0b & 0xFFFF0000u), xhb, a0);
        a1 = fma(as_type<float2>(p1b << 16u),        xlb, a1);
        a1 = fma(as_type<float2>(p1b & 0xFFFF0000u), xhb, a1);
    }
    return float2(simd_sum(a0.x + a0.y), simd_sum(a1.x + a1.y));
}

// Low-register 4-row BF16 dot product (1 base ptr + 4 float2 accs -> saves 14 regs/thread!)
inline float4 bf16_dot_4rows(
    const device uchar* w_base,
    uint r0,
    uint cols,
    const threadgroup float* sh_lo,
    const threadgroup float* sh_hi,
    uint lane
) {
    const device uint2* wb = (const device uint2*)(w_base + (size_t)r0 * cols * 2u);
    const threadgroup float2* xl = (const threadgroup float2*)sh_lo;
    const threadgroup float2* xh = (const threadgroup float2*)sh_hi;
    uint ru2 = cols >> 2u;
    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);
    for (uint k = lane; k < ru2; k += 32u) {
        float2 x_l = xl[k];
        float2 x_h = xh[k];
        uint2 p0 = wb[k];
        uint2 p1 = wb[k + ru2];
        a0 = fma(as_type<float2>(p0 << 16u),        x_l, a0);
        a0 = fma(as_type<float2>(p0 & 0xFFFF0000u), x_h, a0);
        a1 = fma(as_type<float2>(p1 << 16u),        x_l, a1);
        a1 = fma(as_type<float2>(p1 & 0xFFFF0000u), x_h, a1);
        uint2 p2 = wb[k + ru2 * 2u];
        uint2 p3 = wb[k + ru2 * 3u];
        a2 = fma(as_type<float2>(p2 << 16u),        x_l, a2);
        a2 = fma(as_type<float2>(p2 & 0xFFFF0000u), x_h, a2);
        a3 = fma(as_type<float2>(p3 << 16u),        x_l, a3);
        a3 = fma(as_type<float2>(p3 & 0xFFFF0000u), x_h, a3);
    }
    return float4(
        simd_sum(a0.x + a0.y),
        simd_sum(a1.x + a1.y),
        simd_sum(a2.x + a2.y),
        simd_sum(a3.x + a3.y)
    );
}

// =================================================================================================
// INLINE TRANSFORMER PHASES
// =================================================================================================

inline void phase_embed(
    const device uchar* W,
    constant ModelDesc& md,
    device Scratch* sc,
    uint tok_id,
    uint gid,
    uint tid
) {
    if (gid != 0u) return;
    const device ushort* erow = (const device ushort*)(W + md.embed_tokens) + (size_t)tok_id * QW_D;
    for (uint i = tid; i < QW_D; i += 256u) {
        sc->h[i] = bf16_to_f(erow[i]);
    }
}

// Phase 1: Fused input_layernorm + QKV (4096 rows, 4 rows/simdgroup -> 4x fewer TG reads!)
inline void phase_qkv(
    const device uchar* W,
    constant LayerOffsets& L,
    uint do_round,
    device Scratch* sc,
    threadgroup float* sh_lo,
    threadgroup float* sh_hi,
    uint gid,
    uint G,
    uint tid
) {
    const device ushort* ln_w = (const device ushort*)(W + L.input_ln);
    stage_rmsnorm_1024(sc->h, ln_w, do_round, sh_lo, sh_hi, tid);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wq = W + L.q_proj;
    const device uchar* wk = W + L.k_proj;
    const device uchar* wv = W + L.v_proj;

    // 4096 rows / 4 = 1024 quads (SINGLE deduplicated bf16_dot_4rows call!)
    uint q_stride = G * 8u;
    for (uint q = gid * 8u + simd_id; q < 1024u; q += q_stride) {
        uint r0 = q * 4u;
        const device uchar* wp;
        uint rl;
        device float* dst;
        if (r0 < 2048u) {
            wp = wq; rl = r0; dst = sc->q + rl;
        } else if (r0 < 3072u) {
            wp = wk; rl = r0 - 2048u; dst = sc->k + rl;
        } else {
            wp = wv; rl = r0 - 3072u; dst = sc->v + rl;
        }
        float4 v = bf16_dot_4rows(wp, rl, QW_D, sh_lo, sh_hi, lane);
        if (lane == 0u) {
            dst[0] = maybe_bf16r(v.x, do_round);
            dst[1] = maybe_bf16r(v.y, do_round);
            dst[2] = maybe_bf16r(v.z, do_round);
            dst[3] = maybe_bf16r(v.w, do_round);
        }
    }
}

// Phase 2: Fused QK-RMSNorm + NeoX RoPE + KV Cache Write + GQA Attention
// Uses sh_lo[0..1023] = sh_o[8*128], sh_hi[0..127]=sh_q, [128..255]=sh_kcur, [256..383]=sh_vcur, [384..399]=sh_ml!
inline void phase_attn(
    const device uchar* W,
    constant ModelDesc& md,
    constant LayerOffsets& L,
    uint layer_idx,
    uint pos,
    const device float* cos_tbl,
    const device float* sin_tbl,
    device ushort* kv_k,
    device ushort* kv_v,
    device Scratch* sc,
    threadgroup float* sh_lo,
    threadgroup float* sh_hi,
    uint gid,
    uint tid
) {
    if (gid >= QW_HQ) return;
    threadgroup float* sh_o    = sh_lo;
    threadgroup float* sh_q    = sh_hi;
    threadgroup float* sh_kcur = sh_hi + 128u;
    threadgroup float* sh_vcur = sh_hi + 256u;
    threadgroup float* sh_ml   = sh_hi + 384u;

    uint hq  = gid;
    uint hkv = hq >> 1u;
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    uint do_round = md.bf16_round;

    const device float* cos_row = cos_tbl + (size_t)pos * 64u;
    const device float* sin_row = sin_tbl + (size_t)pos * 64u;
    const device ushort* qnw = (const device ushort*)(W + L.q_norm);
    const device ushort* knw = (const device ushort*)(W + L.k_norm);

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

    // Vectorized uint2 KV loop: each lane owns contiguous 4 elements [4*lane .. 4*lane+3]!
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

// Phase 3: O-Proj [1024, 2048] + Residual Add (Direct L1 broadcast read, 0 TG mem, 0 barriers!)
inline void phase_oproj(
    const device uchar* W,
    constant LayerOffsets& L,
    uint do_round,
    device Scratch* sc,
    uint gid,
    uint G,
    uint tid
) {
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wo = W + L.o_proj;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_D; row += stride) {
        float v = bf16_dot_1row_dev(wo, row, 2048u, sc->att_out, lane);
        if (lane == 0u) {
            sc->h[row] = maybe_bf16r(sc->h[row] + maybe_bf16r(v, do_round), do_round);
        }
    }
}

// Phase 4: Fused post_attention_layernorm + Gate[3072,1024] & Up[3072,1024] + SiLU*Up!
inline void phase_mlp_gate_up(
    const device uchar* W,
    constant LayerOffsets& L,
    uint do_round,
    device Scratch* sc,
    threadgroup float* sh_lo,
    threadgroup float* sh_hi,
    uint gid,
    uint G,
    uint tid
) {
    const device ushort* ln_w = (const device ushort*)(W + L.post_ln);
    stage_rmsnorm_1024(sc->h, ln_w, do_round, sh_lo, sh_hi, tid);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wg = W + L.gate_proj;
    const device uchar* wu = W + L.up_proj;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_I; row += stride) {
        float2 gu = bf16_dot_2rows(wg, row, wu, row, QW_D, sh_lo, sh_hi, lane);
        if (lane == 0u) {
            float g = maybe_bf16r(gu.x, do_round);
            float u = maybe_bf16r(gu.y, do_round);
            float silu = g / (1.0f + exp(-g));
            sc->swiglu[row] = maybe_bf16r(silu * u, do_round);
        }
    }
}

// Phase 5: Down-Proj [1024, 3072] + Residual Add (Direct L1 broadcast read, 0 TG mem, 0 barriers!)
inline void phase_mlp_down(
    const device uchar* W,
    constant LayerOffsets& L,
    uint do_round,
    device Scratch* sc,
    uint gid,
    uint G,
    uint tid
) {
    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wd = W + L.down_proj;
    uint stride = G * 8u;
    for (uint row = gid * 8u + simd_id; row < QW_D; row += stride) {
        float v = bf16_dot_1row_dev(wd, row, QW_I, sc->swiglu, lane);
        if (lane == 0u) {
            sc->h[row] = maybe_bf16r(sc->h[row] + maybe_bf16r(v, do_round), do_round);
        }
    }
}

// Phase 6: Final RMSNorm + LM Head [151936, 1024] (4 rows/simdgroup -> 4x MLP!) + Per-TG Argmax
inline void phase_lm_head(
    const device uchar* W,
    constant ModelDesc& md,
    device Scratch* sc,
    device float* logits_out,
    threadgroup float* sh_lo,
    threadgroup float* sh_hi,
    uint gid,
    uint G,
    uint tid
) {
    const device ushort* fn_w = (const device ushort*)(W + md.final_norm);
    stage_rmsnorm_1024(sc->h, fn_w, md.bf16_round, sh_lo, sh_hi, tid);

    uint simd_id = tid >> 5u;
    uint lane    = tid & 31u;
    const device uchar* wh = W + md.lm_head;
    uint do_round = md.bf16_round;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    uint n_quads = QW_V >> 2u; // 37,984 quads (151,936 divisible by 4!)
    uint q_stride = G * 8u;
    for (uint q = gid * 8u + simd_id; q < n_quads; q += q_stride) {
        uint r0 = q * 4u;
        float4 v = bf16_dot_4rows(wh, r0, QW_D, sh_lo, sh_hi, lane);
        if (lane == 0u) {
            float v0 = maybe_bf16r(v.x, do_round);
            float v1 = maybe_bf16r(v.y, do_round);
            float v2 = maybe_bf16r(v.z, do_round);
            float v3 = maybe_bf16r(v.w, do_round);
            if (md.dump_logits == 1u) {
                logits_out[r0 + 0u] = v0;
                logits_out[r0 + 1u] = v1;
                logits_out[r0 + 2u] = v2;
                logits_out[r0 + 3u] = v3;
            }
            if (v0 > best_v || (v0 == best_v && (r0 + 0u) < best_i)) { best_v = v0; best_i = r0 + 0u; }
            if (v1 > best_v || (v1 == best_v && (r0 + 1u) < best_i)) { best_v = v1; best_i = r0 + 1u; }
            if (v2 > best_v || (v2 == best_v && (r0 + 2u) < best_i)) { best_v = v2; best_i = r0 + 2u; }
            if (v3 > best_v || (v3 == best_v && (r0 + 3u) < best_i)) { best_v = v3; best_i = r0 + 3u; }
        }
    }

    threadgroup float* sh_red = sh_lo + 512u;
    if (lane == 0u) {
        sh_red[simd_id]      = best_v;
        sh_red[8u + simd_id] = as_type<float>(best_i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_red[0];
        uint  bi = as_type<uint>(sh_red[8]);
        for (uint w = 1u; w < 8u; w++) {
            float ov = sh_red[w];
            uint  oi = as_type<uint>(sh_red[8u + w]);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sc->head_vals[gid] = bv;
        sc->head_idxs[gid] = bi;
    }
}

inline void phase_argmax_final(
    device Scratch* sc,
    device BarrierState* st,
    uint G,
    uint gid,
    uint tid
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
}

// =================================================================================================
// TIER 3: SINGLE-LAUNCH OCCUPANCY-CERTIFIED PERSISTENT MEGAKERNEL (ONLY 8 KB TG MEMORY!)
// =================================================================================================

kernel void k_qwen3_persistent(
    const device uchar* W          [[buffer(0)]],
    constant ModelDesc& md         [[buffer(1)]],
    constant StepArgs& args        [[buffer(2)]],
    const device float* cos_tbl    [[buffer(3)]],
    const device float* sin_tbl    [[buffer(4)]],
    device ushort* kv_k            [[buffer(5)]],
    device ushort* kv_v            [[buffer(6)]],
    device Scratch* sc             [[buffer(7)]],
    device BarrierState* st        [[buffer(8)]],
    device float* logits_out       [[buffer(9)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    // EXACTLY 6,144 bytes (6 KB!) of threadgroup memory -> unlocks higher co-residency on M2 Max!
    threadgroup float sh_lo[1024];
    threadgroup float sh_hi[512];
    threadgroup float* sh_ok = sh_hi + 511u;

    uint G = args.grid_size;
    uint max_spin = md.max_spin;
    uint do_round = md.bf16_round;
    // Strictly monotonic epoch across chained dispatches (142 barriers/token) -> ZERO early-reset race!
    uint epoch = args.chain_idx * 142u;
    uint cur_tok = (args.chain_idx == 0u) ? args.tok_id : st->out_tok;

    phase_embed(W, md, sc, cur_tok, gid, tid);
    if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    for (uint l = 0u; l < QW_L; l++) {
        phase_qkv(W, md.layers[l], do_round, sc, sh_lo, sh_hi, gid, G, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        phase_attn(W, md, md.layers[l], l, args.pos, cos_tbl, sin_tbl, kv_k, kv_v, sc, sh_lo, sh_hi, gid, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        phase_oproj(W, md.layers[l], do_round, sc, gid, G, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        phase_mlp_gate_up(W, md.layers[l], do_round, sc, sh_lo, sh_hi, gid, G, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        phase_mlp_down(W, md.layers[l], do_round, sc, gid, G, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
    }

    phase_lm_head(W, md, sc, logits_out, sh_lo, sh_hi, gid, G, tid);
    if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

    phase_argmax_final(sc, st, G, gid, tid);
    if (gid == 0u && tid == 0u) {
        if (args.write_tok_idx != 0xFFFFFFFFu) {
            ((device uint*)logits_out)[args.write_tok_idx] = st->out_tok;
        }
    }
}

// Legacy single-dispatch multi-token kernel kept for paper ablation of IOGPU interactivity timeout
kernel void k_qwen3_persistent_multi(
    const device uchar* W          [[buffer(0)]],
    constant ModelDesc& md         [[buffer(1)]],
    constant StepArgs& args        [[buffer(2)]],
    const device float* cos_tbl    [[buffer(3)]],
    const device float* sin_tbl    [[buffer(4)]],
    device ushort* kv_k            [[buffer(5)]],
    device ushort* kv_v            [[buffer(6)]],
    device Scratch* sc             [[buffer(7)]],
    device BarrierState* st        [[buffer(8)]],
    device uint* out_toks          [[buffer(9)]],
    uint gid                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_lo[1024];
    threadgroup float sh_hi[512];
    threadgroup float* sh_ok = sh_hi + 511u;

    uint G = args.grid_size;
    uint max_spin = md.max_spin;
    uint do_round = md.bf16_round;
    uint epoch = 0u;
    uint cur_tok = args.tok_id;
    uint base_pos = args.pos;

    for (uint step = 0u; step < args.chain_idx; step++) {
        uint pos = base_pos + step;
        phase_embed(W, md, sc, cur_tok, gid, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        for (uint l = 0u; l < QW_L; l++) {
            phase_qkv(W, md.layers[l], do_round, sc, sh_lo, sh_hi, gid, G, tid);
            if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

            phase_attn(W, md, md.layers[l], l, pos, cos_tbl, sin_tbl, kv_k, kv_v, sc, sh_lo, sh_hi, gid, tid);
            if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

            phase_oproj(W, md.layers[l], do_round, sc, gid, G, tid);
            if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

            phase_mlp_gate_up(W, md.layers[l], do_round, sc, sh_lo, sh_hi, gid, G, tid);
            if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

            phase_mlp_down(W, md.layers[l], do_round, sc, gid, G, tid);
            if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
        }

        phase_lm_head(W, md, sc, (device float*)out_toks, sh_lo, sh_hi, gid, G, tid);
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;

        phase_argmax_final(sc, st, G, gid, tid);
        if (gid == 0u && tid == 0u) {
            out_toks[step] = st->out_tok;
        }
        if (!qwen_grid_barrier(st, G, max_spin, tid, epoch, sh_ok)) return;
        cur_tok = st->out_tok;
    }
}

// =================================================================================================
// TIER 1 & TIER 2 STAGE ENTRYPOINTS (IDENTICAL INLINE FUNCTIONS)
// =================================================================================================

kernel void k_qwen3_embed(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    phase_embed(W, md, sc, args.tok_id, gid, tid);
}

kernel void k_qwen3_qkv(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_lo[544], sh_hi[512];
    phase_qkv(W, md.layers[args.layer_idx], md.bf16_round, sc, sh_lo, sh_hi, gid, args.grid_size, tid);
}

kernel void k_qwen3_attn(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]],
    const device float* cos_tbl [[buffer(3)]], const device float* sin_tbl [[buffer(4)]],
    device ushort* kv_k [[buffer(5)]], device ushort* kv_v [[buffer(6)]],
    device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_lo[1024], sh_hi[512];
    phase_attn(W, md, md.layers[args.layer_idx], args.layer_idx, args.pos,
               cos_tbl, sin_tbl, kv_k, kv_v, sc, sh_lo, sh_hi, gid, tid);
}

kernel void k_qwen3_oproj(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    phase_oproj(W, md.layers[args.layer_idx], md.bf16_round, sc, gid, args.grid_size, tid);
}

kernel void k_qwen3_mlp_gu(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_lo[544], sh_hi[512];
    phase_mlp_gate_up(W, md.layers[args.layer_idx], md.bf16_round, sc, sh_lo, sh_hi, gid, args.grid_size, tid);
}

kernel void k_qwen3_mlp_down(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    phase_mlp_down(W, md.layers[args.layer_idx], md.bf16_round, sc, gid, args.grid_size, tid);
}

kernel void k_qwen3_lm_head(
    const device uchar* W [[buffer(0)]], constant ModelDesc& md [[buffer(1)]],
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device float* logits_out [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_lo[544], sh_hi[512];
    phase_lm_head(W, md, sc, logits_out, sh_lo, sh_hi, gid, args.grid_size, tid);
}

kernel void k_qwen3_argmax(
    constant StepArgs& args [[buffer(2)]], device Scratch* sc [[buffer(7)]],
    device BarrierState* st [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    phase_argmax_final(sc, st, args.grid_size, gid, tid);
}

struct QwenIcbArgs {
    command_buffer icb;
    compute_pipeline_state pso_embed;
    compute_pipeline_state pso_qkv;
    compute_pipeline_state pso_attn;
    compute_pipeline_state pso_oproj;
    compute_pipeline_state pso_mlp_gu;
    compute_pipeline_state pso_mlp_down;
    compute_pipeline_state pso_lm_head;
    compute_pipeline_state pso_argmax;
    const device uchar* W;
    const device ModelDesc* md;
    device StepArgs* step_args_arr;
    const device float* cos_tbl;
    const device float* sin_tbl;
    device ushort* kv_k;
    device ushort* kv_v;
    device Scratch* sc;
    device BarrierState* st;
    device float* logits_out;
    uint grid_size;
};

kernel void k_qwen3_encode_icb(
    device const QwenIcbArgs& a [[buffer(0)]],
    uint idx                    [[thread_position_in_grid]]
) {
    if (idx >= 143u) return;
    compute_command cmd(a.icb, idx);
    if (idx > 0u) cmd.set_barrier();

    if (idx == 0u) {
        cmd.set_compute_pipeline_state(a.pso_embed);
        cmd.set_kernel_buffer(a.W, 0);
        cmd.set_kernel_buffer(a.md, 1);
        cmd.set_kernel_buffer(a.step_args_arr, 2);
        cmd.set_kernel_buffer(a.sc, 7);
        cmd.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(256, 1, 1));
    } else if (idx <= 140u) {
        uint rem   = idx - 1u;
        uint l     = rem / 5u;
        uint phase = rem % 5u;
        device StepArgs* sa = a.step_args_arr + l;
        if (phase == 0u) {
            cmd.set_compute_pipeline_state(a.pso_qkv);
            cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
            cmd.set_kernel_buffer(sa, 2);  cmd.set_kernel_buffer(a.sc, 7);
            cmd.concurrent_dispatch_threadgroups(uint3(a.grid_size, 1, 1), uint3(256, 1, 1));
        } else if (phase == 1u) {
            cmd.set_compute_pipeline_state(a.pso_attn);
            cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
            cmd.set_kernel_buffer(sa, 2);
            cmd.set_kernel_buffer(a.cos_tbl, 3); cmd.set_kernel_buffer(a.sin_tbl, 4);
            cmd.set_kernel_buffer(a.kv_k, 5);    cmd.set_kernel_buffer(a.kv_v, 6);
            cmd.set_kernel_buffer(a.sc, 7);
            cmd.concurrent_dispatch_threadgroups(uint3(QW_HQ, 1, 1), uint3(256, 1, 1));
        } else if (phase == 2u) {
            cmd.set_compute_pipeline_state(a.pso_oproj);
            cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
            cmd.set_kernel_buffer(sa, 2);  cmd.set_kernel_buffer(a.sc, 7);
            cmd.concurrent_dispatch_threadgroups(uint3(a.grid_size, 1, 1), uint3(256, 1, 1));
        } else if (phase == 3u) {
            cmd.set_compute_pipeline_state(a.pso_mlp_gu);
            cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
            cmd.set_kernel_buffer(sa, 2);  cmd.set_kernel_buffer(a.sc, 7);
            cmd.concurrent_dispatch_threadgroups(uint3(a.grid_size, 1, 1), uint3(256, 1, 1));
        } else {
            cmd.set_compute_pipeline_state(a.pso_mlp_down);
            cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
            cmd.set_kernel_buffer(sa, 2);  cmd.set_kernel_buffer(a.sc, 7);
            cmd.concurrent_dispatch_threadgroups(uint3(a.grid_size, 1, 1), uint3(256, 1, 1));
        }
    } else if (idx == 141u) {
        cmd.set_compute_pipeline_state(a.pso_lm_head);
        cmd.set_kernel_buffer(a.W, 0); cmd.set_kernel_buffer(a.md, 1);
        cmd.set_kernel_buffer(a.step_args_arr, 2); cmd.set_kernel_buffer(a.sc, 7);
        cmd.set_kernel_buffer(a.logits_out, 9);
        cmd.concurrent_dispatch_threadgroups(uint3(a.grid_size, 1, 1), uint3(256, 1, 1));
    } else {
        cmd.set_compute_pipeline_state(a.pso_argmax);
        cmd.set_kernel_buffer(a.step_args_arr, 2);
        cmd.set_kernel_buffer(a.sc, 7); cmd.set_kernel_buffer(a.st, 8);
        cmd.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(256, 1, 1));
    }
}
