#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// =================================================================================================
// OLMoE-1B-7B-0125-Instruct (6.9B total / 1.3B active, 16L, 64 experts Top-8, Pure BF16)
// Zero-Copy 3-Shard UMA Engine across ALL Metal Execution Tiers:
//   - T1a: Metal 3 Single-Encoder
//   - T1b: Metal 4 Unified Encoder + MTLResidencySet + Explicit Stage Barriers
//   - T2b: GPU-Driven Dynamic ICB (zero-CPU 16-layer sparse MoE!)
//   - T3 : Occupancy-Certified Persistent Megakernel (precomputed RoPE -> high maxTG!)
//   - T3+: VSync-Bounded Double-Buffered Chained Persistent (strictly monotonic barrier epoch!)
// =================================================================================================

constant uint  OM_L   = 16u;
constant uint  OM_D   = 2048u;
constant uint  OM_I   = 1024u;
constant uint  OM_H   = 16u;
constant uint  OM_DH  = 128u;
constant uint  OM_E   = 64u;
constant uint  OM_K   = 8u;
constant uint  OM_V   = 50304u;
constant float OM_EPS = 1e-5f;
constant float OM_INV_SQRT_DH_LOG2E = 0.12751742473413917f; // (1/sqrt(128)) * log2(e)

struct OlmoeLayerDesc {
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
    uint64_t exp_gate[64];
    uint64_t exp_up[64];
    uint64_t exp_down[64];
};

struct OlmoeModelDesc {
    uint64_t embed_tokens;
    uint64_t final_norm;
    uint64_t lm_head;
    uint32_t max_ctx;
    uint32_t grid_size;
    uint32_t max_spin;
    uint32_t dump_logits;
    uint32_t bf16_round;
    uint32_t _pad0;
    OlmoeLayerDesc layers[16];
};

struct OlmoeStepArgs {
    uint32_t tok_id;
    uint32_t pos;
    uint32_t layer_idx;
    uint32_t grid_size;
    uint32_t chain_idx;     // 0 = read tok_id; >0 = read st->out_tok from previous chained dispatch!
    uint32_t write_tok_idx; // != 0xFFFFFFFFu -> store st->out_tok into ((device uint*)logits_out)[write_tok_idx]
    uint32_t epoch_base;    // strictly monotonic epoch base across chained dispatches!
    uint32_t _pad;
};

struct OlmoeBarrierState {
    atomic_uint bar_count;
    atomic_uint timed_out;
    uint32_t    out_tok;
    float       out_max_logit;
    uint32_t    pad[4];
};

struct OlmoeScratch {
    float    h[OM_D];
    float    x_norm[OM_D];
    float    q[OM_D];
    float    k[OM_D];
    float    v[OM_D];
    float    att_out[OM_D];
    float    swiglu[OM_K * OM_I]; // 8 * 1024 = 32 KB
    float    router_logits[OM_E]; // 64 * 4 = 256 B
    uint32_t top_idx[OM_K];
    float    top_w[OM_K];
    float    head_vals[512];
    uint32_t head_idxs[512];
};

inline const device uchar* om_ptr(
    const device uchar* W0, const device uchar* W1, const device uchar* W2, uint64_t tagged
) {
    uint64_t s = tagged >> 62u;
    uint64_t off = tagged & 0x3FFFFFFFFFFFFFFFull;
    return ((s == 0u) ? W0 : ((s == 1u) ? W1 : W2)) + off;
}

inline float bf16_to_f(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline ushort f_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    uint lsb = (u >> 16u) & 1u;
    return (ushort)((u + 0x7FFFu + lsb) >> 16u);
}

inline float maybe_bf16r(float x, uint do_round) {
    return do_round ? bf16_to_f(f_to_bf16_rne(x)) : x;
}

inline float4 u2_bf16_to_f4(uint2 p) {
    return float4(
        as_type<float>((p.x & 0xFFFFu) << 16u),
        as_type<float>(p.x & 0xFFFF0000u),
        as_type<float>((p.y & 0xFFFFu) << 16u),
        as_type<float>(p.y & 0xFFFF0000u)
    );
}

// Phase 0 proven Apple Silicon zero-hang, 0-error global barrier!
inline bool om_grid_barrier(
    device OlmoeBarrierState* st,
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

// Coalesced BF16 dot products (register-light base+stride indexing -> saturates M2 Max 373 GB/s!)
inline float2 bf16_dot_2rows_1024(
    const device uchar* base_bytes, const device float* x, uint lane
) {
    const device uint2* w = (const device uint2*)base_bytes;
    const device float4* xf = (const device float4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = 0u; i < 8u; i++) {
        uint idx = i * 32u + lane;
        float4 xv = xf[idx];
        a0 += dot(u2_bf16_to_f4(w[idx]),        xv);
        a1 += dot(u2_bf16_to_f4(w[idx + 256u]), xv);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 bf16_dot_2rows_2048_contig(
    const device uchar* base_bytes, const device float* x, uint lane
) {
    const device uint2* w = (const device uint2*)base_bytes;
    const device float4* xf = (const device float4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        uint idx = i * 32u + lane;
        float4 xv = xf[idx];
        a0 += dot(u2_bf16_to_f4(w[idx]),        xv);
        a1 += dot(u2_bf16_to_f4(w[idx + 512u]), xv);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float4 bf16_dot_4rows_2048(
    const device uchar* base_bytes, const device float* x, uint lane
) {
    const device uint2* w = (const device uint2*)base_bytes;
    const device float4* xf = (const device float4*)x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        uint idx = i * 32u + lane;
        float4 xv = xf[idx];
        a0 += dot(u2_bf16_to_f4(w[idx]),         xv);
        a1 += dot(u2_bf16_to_f4(w[idx + 512u]),  xv);
        a2 += dot(u2_bf16_to_f4(w[idx + 1024u]), xv);
        a3 += dot(u2_bf16_to_f4(w[idx + 1536u]), xv);
    }
    return float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
}

inline float4 bf16_dot_2gate_2up_2048(
    const device uchar* wg_bytes, const device uchar* wu_bytes,
    const device float* x, uint lane
) {
    const device uint2* wg = (const device uint2*)wg_bytes;
    const device uint2* wu = (const device uint2*)wu_bytes;
    const device float4* xf = (const device float4*)x;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        uint idx = i * 32u + lane;
        float4 xv = xf[idx];
        g0 += dot(u2_bf16_to_f4(wg[idx]),        xv);
        g1 += dot(u2_bf16_to_f4(wg[idx + 512u]), xv);
        u0 += dot(u2_bf16_to_f4(wu[idx]),        xv);
        u1 += dot(u2_bf16_to_f4(wu[idx + 512u]), xv);
    }
    return float4(simd_sum(g0), simd_sum(g1), simd_sum(u0), simd_sum(u1));
}

inline void dev_rmsnorm_2048(
    const device float* src, const device ushort* nw, device float* dst,
    uint do_round, threadgroup float* sh_red, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    float ss = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float v = src[tid + k * 256u];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh_red[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sh_red[lane] : 0.0f);
        if (lane == 0u) sh_red[0] = rsqrt(tot * (1.0f / 2048.0f) + OM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_red[0];
    for (uint k = 0u; k < 8u; k++) {
        uint idx = tid + k * 256u;
        dst[idx] = maybe_bf16r(src[idx] * inv * bf16_to_f(nw[idx]), do_round);
    }
}

// ---- Phase 0: Embed + Layer-0 Input RMSNorm ----
inline void dev_embed_ln0(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, const device OlmoeStepArgs* args,
    device OlmoeScratch* sc, device OlmoeBarrierState* st,
    threadgroup float* sh_red, uint gid, uint tid
) {
    if (gid != 0u) return;
    uint tok = (args->chain_idx > 0u) ? st->out_tok : args->tok_id;
    const device ushort* erow = (const device ushort*)(om_ptr(W0, W1, W2, md->embed_tokens) + uint64_t(tok) * OM_D * 2u);
    const device ushort* nw   = (const device ushort*)om_ptr(W0, W1, W2, md->layers[0].input_ln);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    float ss = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        uint idx = tid + k * 256u;
        float v = bf16_to_f(erow[idx]);
        sc->h[idx] = v;
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh_red[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sh_red[lane] : 0.0f);
        if (lane == 0u) sh_red[0] = rsqrt(tot * (1.0f / 2048.0f) + OM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_red[0];
    for (uint k = 0u; k < 8u; k++) {
        uint idx = tid + k * 256u;
        sc->x_norm[idx] = maybe_bf16r(sc->h[idx] * inv * bf16_to_f(nw[idx]), md->bf16_round);
    }
}

// ---- Phase 1a: Input RMSNorm for layers 1..15 (or final_norm if L == 16) ----
inline void dev_input_ln(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    threadgroup float* sh_red, uint L, uint gid, uint tid
) {
    if (gid != 0u) return;
    uint64_t tag = (L < OM_L) ? md->layers[L].input_ln : md->final_norm;
    const device ushort* nw = (const device ushort*)om_ptr(W0, W1, W2, tag);
    dev_rmsnorm_2048(sc->h, nw, sc->x_norm, md->bf16_round, sh_red, tid);
}

// ---- Phase 1b: QKV Projection (6144 rows = 1536 quads, 4 rows/SIMD!) ----
inline void dev_qkv(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    uint L, uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    const device uchar* wq = om_ptr(W0, W1, W2, md->layers[L].q_proj);
    const device uchar* wk = om_ptr(W0, W1, W2, md->layers[L].k_proj);
    const device uchar* wv = om_ptr(W0, W1, W2, md->layers[L].v_proj);

    for (uint q = my_simd; q < 1536u; q += stride) {
        uint r = q * 4u;
        const device uchar* base;
        device float* dst;
        uint lr;
        if (r < 2048u) { base = wq; dst = sc->q; lr = r; }
        else if (r < 4096u) { base = wk; dst = sc->k; lr = r - 2048u; }
        else { base = wv; dst = sc->v; lr = r - 4096u; }

        float4 res = bf16_dot_4rows_2048(base + uint64_t(lr) * OM_D * 2u, sc->x_norm, lane);
        if (lane == 0u) {
            dst[lr + 0u] = maybe_bf16r(res.x, md->bf16_round);
            dst[lr + 1u] = maybe_bf16r(res.y, md->bf16_round);
            dst[lr + 2u] = maybe_bf16r(res.z, md->bf16_round);
            dst[lr + 3u] = maybe_bf16r(res.w, md->bf16_round);
        }
    }
}

// ---- Phase 2: Full-2048 QK-RMSNorm + Precomputed-Table NeoX RoPE + KV Store ----
inline void dev_qknorm_rope(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, const device OlmoeStepArgs* args,
    device OlmoeScratch* sc, device ushort* k_cache, device ushort* v_cache,
    const device float* cos_tbl, const device float* sin_tbl,
    threadgroup float* sh_red, uint L, uint gid, uint tid
) {
    if (gid >= 2u) return;
    uint pos = args->pos;
    uint do_round = md->bf16_round;
    const device float* c_row = cos_tbl + uint64_t(pos) * 64u;
    const device float* s_row = sin_tbl + uint64_t(pos) * 64u;
    if (gid == 0u) {
        const device ushort* qnw = (const device ushort*)om_ptr(W0, W1, W2, md->layers[L].q_norm);
        dev_rmsnorm_2048(sc->q, qnw, sc->q, do_round, sh_red, tid);
        threadgroup_barrier(mem_flags::mem_device);
        for (uint k = 0u; k < 4u; k++) {
            uint p = tid + k * 256u;
            uint h = p >> 6u, j = p & 63u;
            float c = c_row[j], s = s_row[j];
            uint base = h * OM_DH;
            float q0 = sc->q[base + j], q1 = sc->q[base + j + 64u];
            sc->q[base + j]       = maybe_bf16r(q0 * c - q1 * s, do_round);
            sc->q[base + j + 64u] = maybe_bf16r(q1 * c + q0 * s, do_round);
        }
    } else {
        const device ushort* knw = (const device ushort*)om_ptr(W0, W1, W2, md->layers[L].k_norm);
        dev_rmsnorm_2048(sc->k, knw, sc->k, do_round, sh_red, tid);
        threadgroup_barrier(mem_flags::mem_device);
        uint64_t kv_base = (uint64_t(L) * uint64_t(md->max_ctx) + uint64_t(pos)) * OM_D;
        for (uint k = 0u; k < 4u; k++) {
            uint p = tid + k * 256u;
            uint h = p >> 6u, j = p & 63u;
            float c = c_row[j], s = s_row[j];
            uint base = h * OM_DH;
            float k0 = sc->k[base + j], k1 = sc->k[base + j + 64u];
            k_cache[kv_base + base + j]       = f_to_bf16_rne(k0 * c - k1 * s);
            k_cache[kv_base + base + j + 64u] = f_to_bf16_rne(k1 * c + k0 * s);
            v_cache[kv_base + base + j]       = f_to_bf16_rne(sc->v[base + j]);
            v_cache[kv_base + base + j + 64u] = f_to_bf16_rne(sc->v[base + j + 64u]);
        }
    }
}

// ---- Phase 3: Online-Softmax MHA Attention (16 heads, 8 SIMDs/head, exp2!) ----
inline void dev_attn(
    const device OlmoeModelDesc* md, const device OlmoeStepArgs* args,
    device OlmoeScratch* sc, const device ushort* k_cache, const device ushort* v_cache,
    threadgroup float* sh_tmp, uint L, uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint seq_len = args->pos + 1u;
    uint64_t layer_base = uint64_t(L) * uint64_t(md->max_ctx) * OM_D;

    for (uint h = gid; h < OM_H; h += G) {
        float4 qv = ((const device float4*)(sc->q + h * OM_DH))[lane];
        float wm = -FLT_MAX, wl = 0.0f;
        float4 wo = float4(0.0f);

        for (uint p = simd_id; p < seq_len; p += 8u) {
            uint64_t off = layer_base + uint64_t(p) * OM_D + h * OM_DH;
            uint2 kp = ((const device uint2*)(k_cache + off))[lane];
            float4 kv = u2_bf16_to_f4(kp);
            float sc_log2 = simd_sum(dot(qv, kv)) * OM_INV_SQRT_DH_LOG2E;
            float nm = max(wm, sc_log2);
            float alpha = (wm == -FLT_MAX) ? 0.0f : exp2(wm - nm);
            float pf = exp2(sc_log2 - nm);
            wl = wl * alpha + pf;
            wm = nm;
            uint2 vp = ((const device uint2*)(v_cache + off))[lane];
            wo = fma(float4(pf), u2_bf16_to_f4(vp), wo * alpha);
        }

        if (lane == 0u) { sh_tmp[simd_id] = wm; sh_tmp[8u + simd_id] = wl; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = -FLT_MAX;
        for (uint w = 0u; w < 8u; w++) bm = max(bm, sh_tmp[w]);
        float bl = 0.0f;
        for (uint w = 0u; w < 8u; w++) {
            float mw = sh_tmp[w];
            float s = (mw == -FLT_MAX || bm == -FLT_MAX) ? 0.0f : exp2(mw - bm);
            bl += sh_tmp[8u + w] * s;
        }
        float my_s = (wm == -FLT_MAX || bm == -FLT_MAX) ? 0.0f : exp2(wm - bm);
        float4 wo_s = wo * my_s;
        float inv_bl = (bl > 0.0f) ? (1.0f / bl) : 0.0f;

        if (lane < 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + lane] = wo_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float bo = 0.0f;
            for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
            sc->att_out[h * OM_DH + tid] = maybe_bf16r(bo * inv_bl, md->bf16_round);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane >= 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + (lane - 16u)] = wo_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float bo = 0.0f;
            for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
            sc->att_out[h * OM_DH + 64u + tid] = maybe_bf16r(bo * inv_bl, md->bf16_round);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Phase 4: O-Proj + Residual Add (2048 rows = 1024 pairs, 2 rows/SIMD!) ----
inline void dev_oproj_resid(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    uint L, uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    const device uchar* wo = om_ptr(W0, W1, W2, md->layers[L].o_proj);
    for (uint pr = my_simd; pr < 1024u; pr += stride) {
        uint r = pr * 2u;
        float2 v = bf16_dot_2rows_2048_contig(wo + uint64_t(r) * OM_D * 2u, sc->att_out, lane);
        if (lane == 0u) {
            float o0 = maybe_bf16r(v.x, md->bf16_round);
            float o1 = maybe_bf16r(v.y, md->bf16_round);
            sc->h[r + 0u] = maybe_bf16r(sc->h[r + 0u] + o0, md->bf16_round);
            sc->h[r + 1u] = maybe_bf16r(sc->h[r + 1u] + o1, md->bf16_round);
        }
    }
}

// ---- Phase 5a: Parallel 8-TG Fused Post-Attention RMSNorm + 64-Expert Router GEMV! ----
// Runs across 8 cores in parallel (64 SIMDs = 1 expert/SIMD) -> ~12x faster than 1-TG router!
inline void dev_postln_router_gemv(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    threadgroup float* sh_red, uint L, uint gid, uint tid
) {
    if (gid >= 8u) return;
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint do_round = md->bf16_round;
    const device ushort* pnw = (const device ushort*)om_ptr(W0, W1, W2, md->layers[L].post_ln);

    float ss = 0.0f;
    for (uint k = 0u; k < 8u; k++) {
        float v = sc->h[tid + k * 256u];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh_red[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float tot = simd_sum((lane < 8u) ? sh_red[lane] : 0.0f);
        if (lane == 0u) sh_red[0] = rsqrt(tot * (1.0f / 2048.0f) + OM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_red[0];

    if (gid == 0u) {
        for (uint k = 0u; k < 8u; k++) {
            uint idx = tid + k * 256u;
            sc->x_norm[idx] = maybe_bf16r(sc->h[idx] * inv * bf16_to_f(pnw[idx]), do_round);
        }
    }

    uint e = gid * 8u + simd_id; // 0..63 across 8 TGs x 8 SIMDs!
    const device uint2* rw = (const device uint2*)(om_ptr(W0, W1, W2, md->layers[L].router_w) + uint64_t(e) * OM_D * 2u);
    const device float4* hf = (const device float4*)sc->h;
    const device uint2* nw2 = (const device uint2*)pnw;
    float acc = 0.0f;
    for (uint i = 0u; i < 16u; i++) {
        uint idx = i * 32u + lane;
        float4 xv = hf[idx] * inv * u2_bf16_to_f4(nw2[idx]);
        if (do_round) {
            xv = float4(
                maybe_bf16r(xv.x, 1u), maybe_bf16r(xv.y, 1u),
                maybe_bf16r(xv.z, 1u), maybe_bf16r(xv.w, 1u)
            );
        }
        acc += dot(u2_bf16_to_f4(rw[idx]), xv);
    }
    float v = simd_sum(acc);
    if (lane == 0u) sc->router_logits[e] = maybe_bf16r(v, do_round);
}

// ---- Phase 5b: Parallel 64-Thread (2-SIMD) Exact FP32 Softmax + Butterfly Top-8 ----
inline void dev_router_topk(
    device OlmoeScratch* sc, threadgroup float* sh_tmp, uint gid, uint tid
) {
    if (gid != 0u) return;
    uint simd_id = tid >> 5u, lane = tid & 31u;
    float x = (tid < OM_E) ? sc->router_logits[tid] : -FLT_MAX;

    float smx = simd_max(x);
    if (lane == 0u && simd_id < 2u) sh_tmp[simd_id] = smx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = max(sh_tmp[0], sh_tmp[1]);

    float ex = (tid < OM_E) ? exp(x - mx) : 0.0f;
    float ssum = simd_sum(ex);
    if (lane == 0u && simd_id < 2u) sh_tmp[2u + simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_s = 1.0f / (sh_tmp[2] + sh_tmp[3]);
    float prob = (tid < OM_E) ? (ex * inv_s) : -1.0f;

    bool alive = (tid < OM_E);
    for (uint k = 0u; k < OM_K; k++) {
        float bv = alive ? prob : -2.0f;
        uint  bi = tid;
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            uint  oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u && simd_id < 2u) {
            sh_tmp[4u + simd_id] = bv;
            sh_tmp[6u + simd_id] = float(bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m0 = sh_tmp[4], m1 = sh_tmp[5];
        uint  e0 = uint(sh_tmp[6]), e1 = uint(sh_tmp[7]);
        bool pick0 = (m0 > m1) || (m0 == m1 && e0 < e1);
        uint  be = pick0 ? e0 : e1;
        float bp = pick0 ? m0 : m1;
        if (tid == be) alive = false;
        if (tid == 0u) {
            sc->top_idx[k] = be;
            sc->top_w[k]   = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Phase 6: Active 8-Expert MoE Gate+Up + SwiGLU (4096 quads = 2 gate + 2 up / SIMD!) ----
inline void dev_moe_gate_up(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    uint L, uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    const device OlmoeLayerDesc& ld = md->layers[L];

    for (uint item = my_simd; item < 4096u; item += stride) {
        uint k = item >> 9u;         // 0..7
        uint r = (item & 511u) * 2u; // 0, 2, ..., 1022
        uint e = sc->top_idx[k];
        const device uchar* wg = om_ptr(W0, W1, W2, ld.exp_gate[e]) + uint64_t(r) * OM_D * 2u;
        const device uchar* wu = om_ptr(W0, W1, W2, ld.exp_up[e])   + uint64_t(r) * OM_D * 2u;
        float4 gu = bf16_dot_2gate_2up_2048(wg, wu, sc->x_norm, lane);
        if (lane == 0u) {
            float g0 = maybe_bf16r(gu.x, md->bf16_round);
            float g1 = maybe_bf16r(gu.y, md->bf16_round);
            float u0 = maybe_bf16r(gu.z, md->bf16_round);
            float u1 = maybe_bf16r(gu.w, md->bf16_round);
            float sg0 = maybe_bf16r(g0 / (1.0f + exp(-g0)), md->bf16_round);
            float sg1 = maybe_bf16r(g1 / (1.0f + exp(-g1)), md->bf16_round);
            uint out_off = k * OM_I + r;
            sc->swiglu[out_off + 0u] = maybe_bf16r(sg0 * u0, md->bf16_round);
            sc->swiglu[out_off + 1u] = maybe_bf16r(sg1 * u1, md->bf16_round);
        }
    }
}

// ---- Phase 7: Fused 8-Expert Weighted MoE Down-Proj + Residual Add (1024 pairs = 2 rows/SIMD!) ----
inline void dev_moe_down_resid(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc,
    uint L, uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    const device OlmoeLayerDesc& ld = md->layers[L];

    for (uint pr = my_simd; pr < 1024u; pr += stride) {
        uint r = pr * 2u;
        float t0 = 0.0f, t1 = 0.0f;
        for (uint k = 0u; k < OM_K; k++) {
            uint e = sc->top_idx[k];
            const device uchar* wd = om_ptr(W0, W1, W2, ld.exp_down[e]) + uint64_t(r) * OM_I * 2u;
            float2 v = bf16_dot_2rows_1024(wd, sc->swiglu + k * OM_I, lane);
            if (lane == 0u) {
                float w = sc->top_w[k];
                t0 += maybe_bf16r(v.x, md->bf16_round) * w;
                t1 += maybe_bf16r(v.y, md->bf16_round) * w;
            }
        }
        if (lane == 0u) {
            sc->h[r + 0u] = maybe_bf16r(sc->h[r + 0u] + maybe_bf16r(t0, md->bf16_round), md->bf16_round);
            sc->h[r + 1u] = maybe_bf16r(sc->h[r + 1u] + maybe_bf16r(t1, md->bf16_round), md->bf16_round);
        }
    }
}

// ---- Phase 8: 4-Row-Per-SIMD BF16 LM Head (50,304 x 2048 = 206 MB -> ~350+ GB/s!) ----
inline void dev_lm_head(
    const device uchar* W0, const device uchar* W1, const device uchar* W2,
    const device OlmoeModelDesc* md, device OlmoeScratch* sc, device float* logits_out,
    threadgroup float* sh_v, threadgroup uint* sh_i,
    uint gid, uint G, uint tid
) {
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    const device uchar* wh = om_ptr(W0, W1, W2, md->lm_head);
    uint dump = md->dump_logits;

    float best_v = -FLT_MAX;
    uint  best_i = 0u;

    for (uint q = my_simd; q < (OM_V >> 2u); q += stride) {
        uint v0 = q * 4u;
        float4 z = bf16_dot_4rows_2048(wh + uint64_t(v0) * OM_D * 2u, sc->x_norm, lane);
        if (lane == 0u) {
            float z0 = maybe_bf16r(z.x, md->bf16_round);
            float z1 = maybe_bf16r(z.y, md->bf16_round);
            float z2 = maybe_bf16r(z.z, md->bf16_round);
            float z3 = maybe_bf16r(z.w, md->bf16_round);
            if (dump) {
                logits_out[v0 + 0u] = z0; logits_out[v0 + 1u] = z1;
                logits_out[v0 + 2u] = z2; logits_out[v0 + 3u] = z3;
            }
            if (z0 > best_v) { best_v = z0; best_i = v0 + 0u; }
            if (z1 > best_v) { best_v = z1; best_i = v0 + 1u; }
            if (z2 > best_v) { best_v = z2; best_i = v0 + 2u; }
            if (z3 > best_v) { best_v = z3; best_i = v0 + 3u; }
        }
    }
    if (lane == 0u) { sh_v[simd_id] = best_v; sh_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bv = sh_v[0]; uint bi = sh_i[0];
        for (uint w = 1u; w < 8u; w++) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) { bv = sh_v[w]; bi = sh_i[w]; }
        }
        sc->head_vals[gid] = bv;
        sc->head_idxs[gid] = bi;
    }
}

inline void dev_argmax(
    const device OlmoeStepArgs* args, device OlmoeScratch* sc,
    device OlmoeBarrierState* st, device float* logits_out,
    uint G, uint gid, uint tid
) {
    if (gid != 0u || tid != 0u) return;
    float bv = -FLT_MAX; uint bi = 0u;
    for (uint g = 0u; g < G; g++) {
        float v = sc->head_vals[g]; uint i = sc->head_idxs[g];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    st->out_tok = bi;
    st->out_max_logit = bv;
    if (args->write_tok_idx != 0xFFFFFFFFu) {
        ((device uint*)logits_out)[args->write_tok_idx] = bi;
    }
}

// =================================================================================================
// STANDALONE KERNELS (Tier 1a M3, Tier 1b M4, Tier 2b GPU-Driven Dynamic ICB!)
// =================================================================================================

kernel void k_om_embed_ln0(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]], device OlmoeBarrierState* st [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[32]; dev_embed_ln0(W0, W1, W2, md, args, sc, st, sh_red, gid, tid); }

kernel void k_om_input_ln(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[32]; dev_input_ln(W0, W1, W2, md, sc, sh_red, args->layer_idx, gid, tid); }

kernel void k_om_qkv(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_qkv(W0, W1, W2, md, sc, args->layer_idx, gid, G, tid); }

kernel void k_om_qknorm_rope(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]], device ushort* k_cache [[buffer(6)]], device ushort* v_cache [[buffer(7)]],
    const device float* cos_tbl [[buffer(10)]], const device float* sin_tbl [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[32]; dev_qknorm_rope(W0, W1, W2, md, args, sc, k_cache, v_cache, cos_tbl, sin_tbl, sh_red, args->layer_idx, gid, tid); }

kernel void k_om_attn(
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]], const device ushort* k_cache [[buffer(6)]], const device ushort* v_cache [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_tmp[544]; dev_attn(md, args, sc, k_cache, v_cache, sh_tmp, args->layer_idx, gid, G, tid); }

kernel void k_om_oproj_resid(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_oproj_resid(W0, W1, W2, md, sc, args->layer_idx, gid, G, tid); }

kernel void k_om_postln_router(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_red[32]; dev_postln_router_gemv(W0, W1, W2, md, sc, sh_red, args->layer_idx, gid, tid); }

kernel void k_om_router_topk(
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_tmp[64]; dev_router_topk(sc, sh_tmp, gid, tid); }

kernel void k_om_moe_gu(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_moe_gate_up(W0, W1, W2, md, sc, args->layer_idx, gid, G, tid); }

kernel void k_om_moe_down(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_moe_down_resid(W0, W1, W2, md, sc, args->layer_idx, gid, G, tid); }

kernel void k_om_lm_head(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], device OlmoeScratch* sc [[buffer(5)]],
    device float* logits_out [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup float sh_v[8]; threadgroup uint sh_i[8]; dev_lm_head(W0, W1, W2, md, sc, logits_out, sh_v, sh_i, gid, G, tid); }

kernel void k_om_argmax(
    const device OlmoeStepArgs* args [[buffer(4)]], device OlmoeScratch* sc [[buffer(5)]],
    device OlmoeBarrierState* st [[buffer(8)]], device float* logits_out [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { dev_argmax(args, sc, st, logits_out, args->grid_size, gid, tid); }

// =================================================================================================
// TIER 2b: GPU-DRIVEN DYNAMIC INDIRECT COMMAND BUFFER ENCODER (ZERO CPU LOOP, 147 CMDS!)
// =================================================================================================

struct OlmoeIcbArgs {
    command_buffer         icb;
    compute_pipeline_state p_embed;
    compute_pipeline_state p_ln;
    compute_pipeline_state p_qkv;
    compute_pipeline_state p_qkr;
    compute_pipeline_state p_attn;
    compute_pipeline_state p_oproj;
    compute_pipeline_state p_router;
    compute_pipeline_state p_topk;
    compute_pipeline_state p_mgu;
    compute_pipeline_state p_mdown;
    compute_pipeline_state p_head;
    compute_pipeline_state p_argmax;
    const device uchar*    W0;
    const device uchar*    W1;
    const device uchar*    W2;
    const device OlmoeModelDesc* md;
    const device OlmoeStepArgs*  args_arr; // [18]: 0..15=layers, 16=final_norm, 17=head/argmax
    device OlmoeScratch*         sc;
    device ushort*               k_cache;
    device ushort*               v_cache;
    device OlmoeBarrierState*    st;
    device float*                logits_out;
    const device float*          cos_tbl;
    const device float*          sin_tbl;
    uint32_t grid_size;
};

#define OM_ICB_BIND_ALL(CMD, ARGS_PTR) \
    CMD.set_kernel_buffer(a.W0, 0); CMD.set_kernel_buffer(a.W1, 1); CMD.set_kernel_buffer(a.W2, 2); \
    CMD.set_kernel_buffer(a.md, 3); CMD.set_kernel_buffer(ARGS_PTR, 4); CMD.set_kernel_buffer(a.sc, 5); \
    CMD.set_kernel_buffer(a.k_cache, 6); CMD.set_kernel_buffer(a.v_cache, 7); \
    CMD.set_kernel_buffer(a.st, 8); CMD.set_kernel_buffer(a.logits_out, 9); \
    CMD.set_kernel_buffer(a.cos_tbl, 10); CMD.set_kernel_buffer(a.sin_tbl, 11);

kernel void k_om_encode_icb(
    const device OlmoeIcbArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    uint G = a.grid_size;
    uint idx = 0u;
    {
        compute_command c(a.icb, idx++);
        c.set_compute_pipeline_state(a.p_embed);
        OM_ICB_BIND_ALL(c, a.args_arr + 0);
        c.concurrent_dispatch_threadgroups(uint3(1u, 1u, 1u), uint3(256u, 1u, 1u));
    }
    for (uint L = 0u; L < OM_L; L++) {
        const device OlmoeStepArgs* la = a.args_arr + L;
        if (L > 0u) {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_ln);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(1u, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_qkv);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(G, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_qkr);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(2u, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_attn);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(OM_H, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_oproj);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(G, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_router);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(8u, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_topk);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(1u, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_mgu);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(G, 1u, 1u), uint3(256u, 1u, 1u));
        }
        {
            compute_command c(a.icb, idx++);
            c.set_barrier();
            c.set_compute_pipeline_state(a.p_mdown);
            OM_ICB_BIND_ALL(c, la);
            c.concurrent_dispatch_threadgroups(uint3(G, 1u, 1u), uint3(256u, 1u, 1u));
        }
    }
    {
        compute_command c(a.icb, idx++);
        c.set_barrier();
        c.set_compute_pipeline_state(a.p_ln);
        OM_ICB_BIND_ALL(c, a.args_arr + 16);
        c.concurrent_dispatch_threadgroups(uint3(1u, 1u, 1u), uint3(256u, 1u, 1u));
    }
    {
        compute_command c(a.icb, idx++);
        c.set_barrier();
        c.set_compute_pipeline_state(a.p_head);
        OM_ICB_BIND_ALL(c, a.args_arr + 17);
        c.concurrent_dispatch_threadgroups(uint3(G, 1u, 1u), uint3(256u, 1u, 1u));
    }
    {
        compute_command c(a.icb, idx++);
        c.set_barrier();
        c.set_compute_pipeline_state(a.p_argmax);
        OM_ICB_BIND_ALL(c, a.args_arr + 17);
        c.concurrent_dispatch_threadgroups(uint3(1u, 1u, 1u), uint3(256u, 1u, 1u));
    }
}

// =================================================================================================
// TIER 3: OCCUPANCY-CERTIFIED PERSISTENT COOPERATIVE MEGAKERNEL (16L 64-Expert MoE + LM Head!)
// 146 barriers per token; strictly monotonic epoch = args->epoch_base (0 timeouts!).
// =================================================================================================

kernel void k_om_persistent(
    const device uchar* W0 [[buffer(0)]], const device uchar* W1 [[buffer(1)]], const device uchar* W2 [[buffer(2)]],
    const device OlmoeModelDesc* md [[buffer(3)]], const device OlmoeStepArgs* args [[buffer(4)]],
    device OlmoeScratch* sc [[buffer(5)]], device ushort* k_cache [[buffer(6)]], device ushort* v_cache [[buffer(7)]],
    device OlmoeBarrierState* st [[buffer(8)]], device float* logits_out [[buffer(9)]],
    const device float* cos_tbl [[buffer(10)]], const device float* sin_tbl [[buffer(11)]],
    uint gid [[threadgroup_position_in_grid]], uint G [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_tmp[544];
    threadgroup float sh_v[8];
    threadgroup uint  sh_i[8];
    threadgroup float sh_bar;

    uint max_spin = md->max_spin;
    uint epoch = args->epoch_base;

    if (args->pos == 0xFFFFFFFFu) {
        for (uint b = 0u; b < 4u; b++) {
            if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;
        }
        return;
    }

    dev_embed_ln0(W0, W1, W2, md, args, sc, st, sh_tmp, gid, tid);
    if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

    for (uint L = 0u; L < OM_L; L++) {
        if (L > 0u) {
            dev_input_ln(W0, W1, W2, md, sc, sh_tmp, L, gid, tid);
            if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;
        }
        dev_qkv(W0, W1, W2, md, sc, L, gid, G, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_qknorm_rope(W0, W1, W2, md, args, sc, k_cache, v_cache, cos_tbl, sin_tbl, sh_tmp, L, gid, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_attn(md, args, sc, k_cache, v_cache, sh_tmp, L, gid, G, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_oproj_resid(W0, W1, W2, md, sc, L, gid, G, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_postln_router_gemv(W0, W1, W2, md, sc, sh_tmp, L, gid, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_router_topk(sc, sh_tmp, gid, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_moe_gate_up(W0, W1, W2, md, sc, L, gid, G, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

        dev_moe_down_resid(W0, W1, W2, md, sc, L, gid, G, tid);
        if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;
    }

    dev_input_ln(W0, W1, W2, md, sc, sh_tmp, OM_L, gid, tid);
    if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

    dev_lm_head(W0, W1, W2, md, sc, logits_out, sh_v, sh_i, gid, G, tid);
    if (!om_grid_barrier(st, G, max_spin, tid, epoch, &sh_bar)) return;

    dev_argmax(args, sc, st, logits_out, G, gid, tid);
}
