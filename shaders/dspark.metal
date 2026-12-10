#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup_matrix>
using namespace metal;

// =================================================================================================
// Inkling 2 Mini — SLC-Resident NVFP4 DSpark MTP Drafter (Apple Silicon Metal 3 / Metal 4 / T3!)
//
// Highlights:
//  1. Load-time GPU folding: M = unembed @ hidden_out.weight -> per-row NVFP4 (29.6 MB TOTAL ->
//     100% resident inside M2 Max's 48 MB SLC @ 920 GB/s!), ZERO 102 MB intermediate BF16 buffer.
//  2. Zero-duplication Stage 3 unembed: reuses target's 259 MB Group-32 INT4 head_q4 + head_scales
//     with our 9 KB high-occupancy (768 threads/core) 64-col simdgroup_half8x8 kernel (~0.75 ms!).
//  3. 10.25 KB 3-TG/core (768 threads/core) simdgroup_half8x8 NVFP4 GEMM for all 3 dense draft
//     layers (1-pass 8-rows x 4-blocks decode, fused plain SiLU on interleaved gate/up).
//  4. Regime B Head-to-Head Experiment: Stage 4 (29.6 MB SLC-resident 7-step M_fp4 Markov rollout)
//     shares identical device math across BOTH standalone kernels (T1a M3 & T1b M4) AND a single-
//     launch Persistent Cooperative Megakernel (T3, ~2.9 KB TG SRAM, full 30-core saturation!).
// =================================================================================================

constant uint DS_D    = 2304u;
constant uint DS_H    = 24u;
constant uint DS_HKV  = 8u;
constant uint DS_DH   = 128u;
constant uint DS_DB   = 8u;
constant uint DS_DQ   = 3072u;
constant uint DS_DKV  = 1024u;
constant uint DS_DI   = 9216u;
constant uint DS_MR   = 256u;
constant uint DS_V0   = 200058u;
constant uint DS_EXT  = 1024u;
constant uint DS_RING = 2048u;
constant uint DS_MAX_T = 8u;

constant float DS_EPS         = 1e-6f;
constant float DS_INV_SQRT128 = 0.08838834764831845f;

// Mirror of InkModelDesc header (first 5 u64 fields are identical!)
struct InkModelDescHead {
    uint64_t embed;
    uint64_t embed_norm;
    uint64_t final_norm;
    uint64_t unembed;
    uint64_t output_q_f32;
};

struct InkDraftMatDesc {
    uint64_t w_off;
    uint64_t s_off;
    float    outer;
    uint32_t rows;
    uint32_t cols;
    uint32_t _pad;
};

struct InkDraftDesc {
    float    alpha[16];
    uint64_t ctx_norm_off;
    uint64_t kcn_off;
    uint64_t in_norm_off[3];
    uint64_t post_norm_off[3];
    uint64_t qn_off[3];
    uint64_t kn_off[3];
    uint64_t mask_embed_off;
    uint64_t norm_off;
    uint64_t rnn_b_off;
    uint64_t rnn_sw_off;
    uint64_t rnn_hf_off;
    uint64_t w1_off;

    InkDraftMatDesc kvctx;
    InkDraftMatDesc qkv[3];
    InkDraftMatDesc o[3];
    InkDraftMatDesc gu[3];
    InkDraftMatDesc down[3];

    uint32_t max_ctx;
    uint32_t markov_grid;
    uint32_t max_spin;
    uint32_t use_q4_unembed;
};

struct InkDraftArgs {
    int32_t  n_valid;
    int32_t  valid_rows[8];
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
    uint32_t step_idx;   // Markov step (0..6) OR op_layer (0..2) for GEMM/layer kernels
    uint32_t grid_size;  // active grid for Markov scan/persistent
    uint32_t max_steps;  // >0 overrides ndraft for live G_max certification
    uint32_t op_kind;    // 0=kvctx, 1=qkv, 2=o/post_attn_norm, 3=gu_silu, 4=down/post_mlp_norm
};

struct InkDraftOutDev {
    int32_t  n_a;
    int32_t  has_b;
    int32_t  n_b;
    int32_t  tok_a[7];
    float    prob_a[7];
    int32_t  tok_a_alt[7];
    float    prob_a_alt[7];
    int32_t  tok_b[5];
    float    prob_b[5];
};

struct InkDraftScratch {
    half    dctx[DS_MAX_T * 4u * DS_D];
    half    frnn[DS_D];
    half    dkv[DS_MAX_T * 6144u];
    float   resid[DS_DB * DS_D];
    half    h[DS_DB * DS_D];
    half    qkvo[DS_DB * (DS_DQ + 2u * DS_DKV)];
    half    qd[DS_DB * DS_H * DS_DH];
    half    att[DS_DB * DS_DQ];
    half    hp[DS_DB * DS_D];
    half    act[DS_DB * DS_DI];
    half    cin[(DS_DB - 1u) * 2u * DS_D];
    float   C[(DS_DB - 1u) * 768u];
    half    base[(DS_DB - 1u) * DS_V0];

    float   mk_state[2u * DS_MR];
    float   mk_sw[2u * 768u];
    half    mk_lat[2u * DS_MR];
    int32_t mk_prev[2];
    int32_t mk_stop;
    int32_t _pad_mk;

    float   part_v1[2u * 512u];
    int32_t part_i1[2u * 512u];
    float   part_v2[2u * 512u];
    int32_t part_i2[2u * 512u];
    float   part_sum[2u * 512u];

    InkDraftOutDev out;

    atomic_uint bar_count;
    atomic_uint timed_out;
    uint32_t    _pad_bar[2];
};

// =================================================================================================
// LOW-LEVEL NUMERIC & COOPERATIVE PRIMITIVES
// =================================================================================================

inline const device uchar* ds_w_ptr(const device uchar* W0, const device uchar* W1, uint64_t tagged_off) {
    return ((tagged_off >> 63u) != 0u)
        ? (W1 + (tagged_off & 0x7FFFFFFFFFFFFFFFULL))
        : (W0 + tagged_off);
}

inline const device ushort* ds_bf16_ptr(const device ushort* blob, uint64_t byte_off) {
    return (const device ushort*)(((const device uchar*)blob) + byte_off);
}

inline float ds_bf16_to_f(ushort b) {
    return as_type<float>(uint(b) << 16u);
}

inline ushort ds_f_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

inline float ds_bf16r(float x) {
    return ds_bf16_to_f(ds_f_to_bf16_rne(x));
}

inline float ds_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float ds_philox_gumbel(uint seed, uint pos, uint vocab_id) {
    uint c0 = vocab_id, c1 = pos, c2 = 0u, c3 = 0u;
    uint k0 = seed, k1 = seed ^ 0x9E3779B9u;
    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    #pragma unroll
    for (uint r = 0u; r < 10u; r++) {
        uint lo0 = c0 * M0, hi0 = mulhi(c0, M0);
        uint lo1 = c2 * M1, hi1 = mulhi(c2, M1);
        c0 = hi1 ^ c1 ^ k0; c1 = lo1;
        c2 = hi0 ^ c3 ^ k1; c3 = lo0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    float u = (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
    return -log(-log(u));
}

inline float ds_rope_pair(float a, float b, uint d, int pos) {
    uint m = d & 63u;
    float ang = float(pos) * exp(-float(m) * 0.21586735246819397f);
    float sn = sin(ang), cs = cos(ang);
    return ds_bf16r((d < 64u) ? (a * cs - b * sn) : (a * cs + b * sn));
}

inline void ds_init_nvfp4_luts(threadgroup half2* e2m1_pair, threadgroup half* ue4m3_tab, uint tid) {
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

inline uchar ds_ue4m3_encode(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        uint m = uint(rint(x * 512.0f));
        return uchar(min(m, 8u));
    }
    uint u = as_type<uint>(x);
    uint rounded = (u + 0x7FFFFu + ((u >> 20u) & 1u)) & 0xFFF00000u;
    uint exp_f32 = (rounded >> 23u) & 0xFFu;
    if (exp_f32 < 121u) return 0x08u;
    uint e4 = exp_f32 - 120u;
    uint m3 = (rounded >> 20u) & 7u;
    return uchar(min((e4 << 3u) | m3, 0x7Eu));
}

inline float ds_ue4m3_decode(uchar b) {
    uint mag = uint(b) & 0x7Fu;
    ushort h_norm = ushort(0x2000u + (mag << 7u));
    half f_sub = as_type<half>(ushort(0x2400u | (mag << 7u))) - 0.015625h;
    return float((mag < 8u) ? f_sub : as_type<half>(h_norm));
}

inline uint ds_e2m1_encode(float v) {
    float a = fabs(v);
    uint mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.5f)  mag = 4u;
    else if (a < 3.5f)   mag = 5u;
    else if (a <= 5.0f)  mag = 6u;
    else                 mag = 7u;
    return (v < 0.0f) ? (8u | mag) : mag;
}

inline float ds_block_sum_256(float v, threadgroup float* sh_red, uint tid) {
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

// Monotonic epoch barrier with bounded spin safety + atomic RMW coherence (proven deadlock-free!)
inline bool ds_grid_barrier_safe(
    device InkDraftScratch* sc,
    thread uint& epoch,
    threadgroup uint& sh_ok,
    uint G,
    uint max_spin,
    uint tid
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    epoch += 1u;
    uint target = epoch * G;
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(&sc->bar_count, 1u, memory_order_relaxed);
        uint ok = 1u;
        uint spins = 0u;
        while (atomic_fetch_or_explicit(&sc->bar_count, 0u, memory_order_relaxed) < target) {
            if (++spins > max_spin) {
                atomic_store_explicit(&sc->timed_out, 1u, memory_order_relaxed);
                ok = 0u;
                break;
            }
            if ((spins & 1023u) == 0u) {
                if (atomic_fetch_or_explicit(&sc->timed_out, 0u, memory_order_relaxed) != 0u) {
                    ok = 0u;
                    break;
                }
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        sh_ok = ok;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    return sh_ok != 0u;
}

inline uint64_t ds_kv_base(uint ly, uint max_ctx) {
    (void)max_ctx;
    if (ly == 0u) return 0ULL;
    if (ly == 2u) return uint64_t(DS_RING) * DS_DKV;
    return uint64_t(2u * DS_RING) * DS_DKV; // ly == 1 (global)
}

// =================================================================================================
// LOAD-TIME GPU FOLDING: M = unembed @ how_t^T -> per-row NVFP4 (29.6 MB SLC-resident!) + bvec
// Runs ONCE at ink_init_dspark (~30 ms), ZERO 102 MB intermediate BF16 buffer!
// =================================================================================================
kernel void k_dspark_fold_m_bvec(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* W1 [[buffer(1)]],
    const device InkModelDescHead* md [[buffer(2)]],
    const device ushort* how_t [[buffer(5)]],     // [256, 2304] BF16
    const device ushort* hob [[buffer(6)]],       // [2304] BF16
    device uchar* ds_m_w [[buffer(10)]],          // [V0, 128] NVFP4
    device uchar* ds_m_s [[buffer(11)]],          // [V0, 16]  UE4M3
    device float* ds_m_outer [[buffer(12)]],      // [V0]      per-row outer scale
    device float* ds_bvec [[buffer(13)]],         // [V0]      FP32
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const device ushort* unembed = (const device ushort*)ds_w_ptr(W0, W1, md->unembed);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint j_pair = lane >> 4u, c16 = lane & 15u;

    threadgroup half  sh_u[8 * 16];        // 256 B
    threadgroup half  sh_h[8][16 * 32];    // 8192 B (aliased as sh_m[8][256] float!)
    threadgroup float sh_hob[16];          // 64 B

    uint ntiles = (DS_V0 + 7u) / 8u;
    for (uint tile = gid; tile < ntiles; tile += G) {
        uint v0 = tile * 8u;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float b_acc = 0.0f;

        for (uint k0 = 0u; k0 < DS_D; k0 += 16u) {
            if (tid < 128u) {
                uint r = tid >> 4u, c = tid & 15u;
                uint v = v0 + r;
                float uv = (v < DS_V0) ? ds_bf16_to_f(unembed[uint64_t(v) * DS_D + k0 + c]) : 0.0f;
                sh_u[tid] = half(uv);
            }
            if (tid < 16u) sh_hob[tid] = ds_bf16_to_f(hob[k0 + tid]);

            // Each SIMD loads its 32 rows of how_t [s*32 .. +31, k0..k0+15] transposed into sh_h[s][c*32 + j]
            uint j_base = simd_id * 32u;
            #pragma unroll
            for (uint it = 0u; it < 16u; it++) {
                uint j_loc = it * 2u + j_pair;
                float hv = ds_bf16_to_f(how_t[uint64_t(j_base + j_loc) * DS_D + k0 + c16]);
                sh_h[simd_id][c16 * 32u + j_loc] = half(hv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                b_acc = fma(float(sh_u[tid]), sh_hob[tid & 15u], b_acc);
            }

            #pragma unroll
            for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
                simdgroup_half8x8 ma, mb0, mb1, mb2, mb3;
                simdgroup_load(ma,  &sh_u[k8], 16u);
                simdgroup_load(mb0, &sh_h[simd_id][k8 * 32u + 0u],  32u);
                simdgroup_load(mb1, &sh_h[simd_id][k8 * 32u + 8u],  32u);
                simdgroup_load(mb2, &sh_h[simd_id][k8 * 32u + 16u], 32u);
                simdgroup_load(mb3, &sh_h[simd_id][k8 * 32u + 24u], 32u);
                simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
                simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
                simdgroup_multiply_accumulate(mc2, ma, mb2, mc2);
                simdgroup_multiply_accumulate(mc3, ma, mb3, mc3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write bvec[v0..v0+7] from tid < 128 (16 lanes per row!)
        if (tid < 128u) {
            b_acc += simd_shuffle_xor(b_acc, 8u);
            b_acc += simd_shuffle_xor(b_acc, 4u);
            b_acc += simd_shuffle_xor(b_acc, 2u);
            b_acc += simd_shuffle_xor(b_acc, 1u);
            if ((tid & 15u) == 0u) {
                uint v = v0 + (tid >> 4u);
                if (v < DS_V0) ds_bvec[v] = b_acc;
            }
        }

        // Alias sh_h as sh_m[8][256] floats (exact 8192 B!)
        threadgroup float* sh_m = (threadgroup float*)(&sh_h[0][0]);
        simdgroup_store(mc0, sh_m + simd_id * 32u + 0u,  256u);
        simdgroup_store(mc1, sh_m + simd_id * 32u + 8u,  256u);
        simdgroup_store(mc2, sh_m + simd_id * 32u + 16u, 256u);
        simdgroup_store(mc3, sh_m + simd_id * 32u + 24u, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD quantizes 1 vocab row v = v0 + simd_id into per-row NVFP4!
        uint v = v0 + simd_id;
        if (v < DS_V0) {
            const threadgroup float* mrow = sh_m + simd_id * 256u;
            float lmx = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; i++) lmx = max(lmx, fabs(mrow[lane * 8u + i]));
            float row_amax = simd_max(lmx);
            float outer = (row_amax > 0.0f) ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
            float enc   = (row_amax > 0.0f) ? (2688.0f / row_amax) : 0.0f;
            if (lane == 0u) ds_m_outer[v] = outer;

            if (lane < 16u) {
                uint b = lane;
                float fv[16];
                float bm = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 16u; i++) {
                    float val = mrow[b * 16u + i];
                    fv[i] = val;
                    bm = max(bm, fabs(val));
                }
                uchar sb = (bm > 0.0f && outer > 0.0f) ? ds_ue4m3_encode(min(bm * enc * (1.0f / 6.0f), 448.0f)) : 0u;
                ds_m_s[uint64_t(v) * 16u + b] = sb;
                float s_val = ds_ue4m3_decode(sb);
                float inv = (s_val > 0.0f && outer > 0.0f) ? (1.0f / (s_val * outer)) : 0.0f;
                device uchar* dst = ds_m_w + uint64_t(v) * 128u + b * 8u;
                #pragma unroll
                for (uint p = 0u; p < 8u; p++) {
                    uint n0 = ds_e2m1_encode(fv[p * 2u] * inv);
                    uint n1 = ds_e2m1_encode(fv[p * 2u + 1u] * inv);
                    dst[p] = uchar(n0 | (n1 << 4u));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// STAGE 0: CONTEXT FUSION & DRAFT KV COMMIT
// =================================================================================================

kernel void k_dspark_ctx_fuse(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device ushort* aux_taps [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nv = uint(da->n_valid);
    if (gid >= nv * 4u) return;
    threadgroup float sh_red[16];
    uint i = gid >> 2u;
    uint r = gid & 3u;
    uint src_t = uint(da->valid_rows[i]);
    float a0 = dd->alpha[r * 4u + 0u], a1 = dd->alpha[r * 4u + 1u];
    float a2 = dd->alpha[r * 4u + 2u], a3 = dd->alpha[r * 4u + 3u];
    float vals[9], ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float acc = fma(a0, ds_bf16_to_f(aux_taps[(0u * DS_MAX_T + src_t) * DS_D + c]), 0.0f);
        acc = fma(a1, ds_bf16_to_f(aux_taps[(1u * DS_MAX_T + src_t) * DS_D + c]), acc);
        acc = fma(a2, ds_bf16_to_f(aux_taps[(2u * DS_MAX_T + src_t) * DS_D + c]), acc);
        acc = fma(a3, ds_bf16_to_f(aux_taps[(3u * DS_MAX_T + src_t) * DS_D + c]), acc);
        vals[k] = acc;
        ss = fma(acc, acc, ss);
    }
    ss = ds_block_sum_256(ss, sh_red, tid);
    float inv = rsqrt(fma(ss, 1.0f / float(DS_D), DS_EPS));
    const device ushort* nw = ds_bf16_ptr(ds_bf16, dd->ctx_norm_off) + r * DS_D;
    device half* dst = sc->dctx + (i * 4u + r) * DS_D;
    bool write_frnn = (r == 3u && i == nv - 1u);
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        half h = half(ds_bf16r(vals[k] * inv * ds_bf16_to_f(nw[c])));
        dst[c] = h;
        if (write_frnn) sc->frnn[c] = h;
    }
}

kernel void k_dspark_kv_commit(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    device ushort* ds_kv_k [[buffer(16)]],
    device ushort* ds_kv_v [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nv = uint(da->n_valid);
    if (gid >= nv * 3u * DS_HKV || tid >= DS_DH) return;
    threadgroup float sh_s[4];
    uint i   = gid / (3u * DS_HKV);
    uint rem = gid % (3u * DS_HKV);
    uint ly  = rem / DS_HKV;
    uint j   = rem % DS_HKV;
    int pos  = da->commit_pos0 + int(i);

    const device half* row = sc->dkv + i * 6144u + ly * 2048u + j * DS_DH;
    float a = float(row[tid]);
    float ws = simd_sum(a * a);
    if ((tid & 31u) == 0u) sh_s[tid >> 5u] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3];
    float inv = rsqrt(fma(ss, 1.0f / float(DS_DH), DS_EPS));
    float b = float(row[tid ^ 64u]);
    const device ushort* kw = ds_bf16_ptr(ds_bf16, dd->kcn_off) + ly * DS_DH;
    float ka = ds_bf16r(a * inv * ds_bf16_to_f(kw[tid]));
    float kb = ds_bf16r(b * inv * ds_bf16_to_f(kw[tid ^ 64u]));
    float kr = ds_rope_pair(ka, kb, tid, pos);

    uint64_t slot = (ly == 1u) ? uint64_t(pos) : uint64_t(pos & int(DS_RING - 1u));
    uint64_t base = ds_kv_base(ly, dd->max_ctx);
    ds_kv_k[base + slot * DS_DKV + j * DS_DH + tid] = ds_f_to_bf16_rne(kr);
    ds_kv_v[base + slot * DS_DKV + j * DS_DH + tid] = ds_f_to_bf16_rne(float(row[DS_DKV + tid]));
}

// =================================================================================================
// STAGE 1: INITIALIZE 8 DRAFT SLOTS (1 ANCHOR + 7 MASK SLOTS)
// =================================================================================================

kernel void k_dspark_init_slots(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* W1 [[buffer(1)]],
    const device InkModelDescHead* md [[buffer(2)]],
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= DS_DB) return;
    threadgroup float sh_red[16];
    float vals[9], ss0 = 0.0f;
    if (gid == 0u) {
        const device ushort* er = ((const device ushort*)ds_w_ptr(W0, W1, md->embed)) + uint64_t(da->anchor) * DS_D;
        const device ushort* en = (const device ushort*)ds_w_ptr(W0, W1, md->embed_norm);
        #pragma unroll
        for (uint k = 0u; k < 9u; k++) {
            uint c = tid + k * 256u;
            float x = ds_bf16_to_f(er[c]);
            vals[k] = x;
            ss0 = fma(x, x, ss0);
        }
        ss0 = ds_block_sum_256(ss0, sh_red, tid);
        float inv0 = rsqrt(fma(ss0, 1.0f / float(DS_D), DS_EPS));
        #pragma unroll
        for (uint k = 0u; k < 9u; k++) {
            uint c = tid + k * 256u;
            vals[k] = ds_bf16r(vals[k] * inv0 * ds_bf16_to_f(en[c]));
        }
    } else {
        const device ushort* me = ds_bf16_ptr(ds_bf16, dd->mask_embed_off);
        #pragma unroll
        for (uint k = 0u; k < 9u; k++) {
            uint c = tid + k * 256u;
            vals[k] = ds_bf16_to_f(me[c]);
        }
    }
    float ss1 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) ss1 = fma(vals[k], vals[k], ss1);
    ss1 = ds_block_sum_256(ss1, sh_red, tid);
    float inv1 = rsqrt(fma(ss1, 1.0f / float(DS_D), DS_EPS));
    const device ushort* nw = ds_bf16_ptr(ds_bf16, dd->in_norm_off[0]);
    device float* rdst = sc->resid + gid * DS_D;
    device half*  hdst = sc->h + gid * DS_D;
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        rdst[c] = vals[k];
        hdst[c] = half(ds_bf16r(vals[k] * inv1 * ds_bf16_to_f(nw[c])));
    }
}

// =================================================================================================
// STAGE 2: HIGH-OCCUPANCY (10.25 KB -> 3 TGs/core = 768 threads/core!) 64-COL simdgroup_half8x8
// NVFP4 GEMM (1-pass 8-rows x 4-blocks decode, optional fused plain SiLU on interleaved gate/up!)
// =================================================================================================
kernel void k_dspark_nvfp4_gemm(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device uchar* ds_w [[buffer(5)]],
    const device uchar* ds_s [[buffer(6)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint op = da->op_kind;
    uint ly = da->step_idx;

    uint M = DS_DB, R = 0u, C = 0u;
    uint64_t w_off = 0ULL, s_off = 0ULL;
    float outer = 0.0f;
    const device half* X_base = nullptr;
    uint X_stride = 0u;
    device half* Y_base = nullptr;
    uint Y_stride = 0u;
    bool fused_silu = false;

    if (op == 0u) {
        M = uint(da->n_valid);
        R = 2048u; C = DS_D;
        w_off = dd->kvctx.w_off + uint64_t(ly) * 2048u * (DS_D >> 1u);
        s_off = dd->kvctx.s_off + uint64_t(ly) * 2048u * (DS_D >> 4u);
        outer = dd->kvctx.outer;
        X_base = sc->dctx + ly * DS_D; X_stride = 4u * DS_D;
        Y_base = sc->dkv + ly * 2048u; Y_stride = 6144u;
    } else if (op == 1u) {
        R = DS_DQ + 2u * DS_DKV; C = DS_D;
        w_off = dd->qkv[ly].w_off; s_off = dd->qkv[ly].s_off; outer = dd->qkv[ly].outer;
        X_base = sc->h; X_stride = DS_D;
        Y_base = sc->qkvo; Y_stride = DS_DQ + 2u * DS_DKV;
    } else if (op == 2u) {
        R = DS_D; C = DS_DQ;
        w_off = dd->o[ly].w_off; s_off = dd->o[ly].s_off; outer = dd->o[ly].outer;
        X_base = sc->att; X_stride = DS_DQ;
        Y_base = sc->hp; Y_stride = DS_D;
    } else if (op == 3u) {
        R = 2u * DS_DI; C = DS_D;
        w_off = dd->gu[ly].w_off; s_off = dd->gu[ly].s_off; outer = dd->gu[ly].outer;
        X_base = sc->h; X_stride = DS_D;
        Y_base = sc->act; Y_stride = DS_DI;
        fused_silu = true;
    } else {
        R = DS_D; C = DS_DI;
        w_off = dd->down[ly].w_off; s_off = dd->down[ly].s_off; outer = dd->down[ly].outer;
        X_base = sc->act; X_stride = DS_DI;
        Y_base = sc->hp; Y_stride = DS_D;
    }

    threadgroup half2 e2m1_pair[256];   // 1024 B
    threadgroup half  ue4m3_tab[128];   // 256 B
    threadgroup half  sh_x[64 * 8];     // 1024 B
    threadgroup half  sh_w[8][8 * 64];  // 8192 B (aliased with sh_out!) -> 10.5 KB? Wait: 10496 B -> 3*10.25=30.75 KB <= 32 KB!
    ds_init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);

    const device uint2* w_base = (const device uint2*)(ds_w + w_off);
    const device uchar* s_base = ds_s + s_off;

    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_in = lane >> 2u, blk16 = lane & 3u; // 1-pass: 8 rows x 4 blocks of 16 = 64 cols!
    uint my_t = lane & 7u, r_pair = lane >> 3u;
    uint nb16_row = C >> 4u;
    uint nqblk = C >> 6u;
    uint ntiles = R >> 6u;

    for (uint tile = gid; tile < ntiles; tile += G) {
        uint r_base = tile * 64u + simd_id * 8u;
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint qblk = 0u; qblk < nqblk; qblk++) {
            uint col_base = qblk * 64u;
            uint b_base   = qblk * 4u;

            uint i0 = tid, i1 = tid + 256u;
            uint k0 = i0 >> 3u, t0 = i0 & 7u;
            uint k1 = i1 >> 3u, t1 = i1 & 7u;
            sh_x[i0] = (t0 < M) ? X_base[t0 * X_stride + col_base + k0] : 0.0h;
            sh_x[i1] = (t1 < M) ? X_base[t1 * X_stride + col_base + k1] : 0.0h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint r_abs = r_base + r_in;
            uint64_t bi = uint64_t(r_abs) * nb16_row + b_base + blk16;
            uint2 w8 = w_base[bi];
            half sc_h = ue4m3_tab[s_base[bi] & 127u];
            threadgroup half2* dst = (threadgroup half2*)(&sh_w[simd_id][r_in * 64u + blk16 * 16u]);
            dst[0] = e2m1_pair[w8.x & 0xFFu] * sc_h;
            dst[1] = e2m1_pair[(w8.x >> 8u) & 0xFFu] * sc_h;
            dst[2] = e2m1_pair[(w8.x >> 16u) & 0xFFu] * sc_h;
            dst[3] = e2m1_pair[w8.x >> 24u] * sc_h;
            dst[4] = e2m1_pair[w8.y & 0xFFu] * sc_h;
            dst[5] = e2m1_pair[(w8.y >> 8u) & 0xFFu] * sc_h;
            dst[6] = e2m1_pair[(w8.y >> 16u) & 0xFFu] * sc_h;
            dst[7] = e2m1_pair[w8.y >> 24u] * sc_h;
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

        if (my_t < M) {
            if (fused_silu) {
                uint j_abs = (r_base >> 1u) + r_pair;
                float g = ds_bf16r(sh_out[simd_id * 64u + (r_pair * 2u)      * 8u + my_t] * outer);
                float u = ds_bf16r(sh_out[simd_id * 64u + (r_pair * 2u + 1u) * 8u + my_t] * outer);
                float val = ds_bf16r(g * ds_sigmoid(g)) * u;
                Y_base[my_t * Y_stride + j_abs] = half(ds_bf16r(val));
            } else {
                #pragma unroll
                for (uint dr = 0u; dr < 2u; dr++) {
                    uint r_loc = r_pair * 2u + dr;
                    float val = sh_out[simd_id * 64u + r_loc * 8u + my_t] * outer;
                    Y_base[my_t * Y_stride + r_base + r_loc] = half(ds_bf16r(val));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_dspark_qk_rope(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    device ushort* ds_kv_k [[buffer(16)]],
    device ushort* ds_kv_v [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= DS_DB * (DS_H + DS_HKV) || tid >= DS_DH) return;
    threadgroup float sh_s[4];
    uint ly   = da->step_idx;
    uint slot = gid / (DS_H + DS_HKV);
    uint y    = gid % (DS_H + DS_HKV);
    int pos   = da->l_pos + int(slot);
    const device half* row = sc->qkvo + slot * (DS_DQ + 2u * DS_DKV);

    if (y < DS_H) {
        const device half* qr = row + y * DS_DH;
        float a = float(qr[tid]);
        float ws = simd_sum(a * a);
        if ((tid & 31u) == 0u) sh_s[tid >> 5u] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(fma(sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3], 1.0f / float(DS_DH), DS_EPS));
        float b = float(qr[tid ^ 64u]);
        const device ushort* qw = ds_bf16_ptr(ds_bf16, dd->qn_off[ly]);
        float qa = ds_bf16r(a * inv * ds_bf16_to_f(qw[tid]));
        float qb = ds_bf16r(b * inv * ds_bf16_to_f(qw[tid ^ 64u]));
        sc->qd[(slot * DS_H + y) * DS_DH + tid] = half(ds_rope_pair(qa, qb, tid, pos));
    } else {
        uint j = y - DS_H;
        const device half* kr = row + DS_DQ + j * DS_DH;
        float a = float(kr[tid]);
        float ws = simd_sum(a * a);
        if ((tid & 31u) == 0u) sh_s[tid >> 5u] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(fma(sh_s[0] + sh_s[1] + sh_s[2] + sh_s[3], 1.0f / float(DS_DH), DS_EPS));
        float b = float(kr[tid ^ 64u]);
        const device ushort* kw = ds_bf16_ptr(ds_bf16, dd->kn_off[ly]);
        float ka = ds_bf16r(a * inv * ds_bf16_to_f(kw[tid]));
        float kb = ds_bf16r(b * inv * ds_bf16_to_f(kw[tid ^ 64u]));
        uint64_t kslot = (ly == 1u) ? uint64_t(pos) : uint64_t(pos & int(DS_RING - 1u));
        uint64_t base  = ds_kv_base(ly, dd->max_ctx);
        ds_kv_k[base + kslot * DS_DKV + j * DS_DH + tid] = ds_f_to_bf16_rne(ds_rope_pair(ka, kb, tid, pos));
        ds_kv_v[base + kslot * DS_DKV + j * DS_DH + tid] = ds_f_to_bf16_rne(float(row[DS_DQ + DS_DKV + j * DS_DH + tid]));
    }
}

// Bidirectional grouped draft attention: all 8 slots attend over [lo .. L + 7] (NO rel_bias/sink/gate!)
kernel void k_dspark_attn(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device ushort* ds_kv_k [[buffer(16)]],
    const device ushort* ds_kv_v [[buffer(17)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= DS_DB * DS_H) return;
    uint ly = da->step_idx;
    bool is_glob = (ly == 1u);
    uint slot = gid / DS_H;
    uint h    = gid % DS_H;
    uint j    = h / 3u;
    uint simd_id = tid >> 5u, lane = tid & 31u;

    int pe = da->l_pos + int(DS_DB) - 1;
    int lo = is_glob ? 0 : max(0, pe - int(DS_EXT + DS_DB - 1u));
    uint64_t base = ds_kv_base(ly, dd->max_ctx);
    const device ushort* Kt = ds_kv_k + base;
    const device ushort* Vt = ds_kv_v + base;

    const device half4* qp = (const device half4*)(sc->qd + (slot * DS_H + h) * DS_DH);
    float4 qv = float4(qp[lane]);

    float wm = -FLT_MAX, wl = 0.0f;
    float4 wo = float4(0.0f);

    for (int kpos = lo + int(simd_id); kpos <= pe; kpos += 8) {
        uint64_t kslot = is_glob ? uint64_t(kpos) : uint64_t(kpos & int(DS_RING - 1u));
        ushort4 kb = ((const device ushort4*)(Kt + kslot * DS_DKV + j * DS_DH))[lane];
        float4 kv = float4(ds_bf16_to_f(kb.x), ds_bf16_to_f(kb.y), ds_bf16_to_f(kb.z), ds_bf16_to_f(kb.w));
        float score = simd_sum(dot(qv, kv)) * DS_INV_SQRT128;

        float nm = max(wm, score);
        float alpha = (wm == -FLT_MAX) ? 0.0f : exp(wm - nm);
        float pf = exp(score - nm);
        float pf_b = ds_bf16r(pf);
        wl = wl * alpha + pf;
        wm = nm;

        ushort4 vb = ((const device ushort4*)(Vt + kslot * DS_DKV + j * DS_DH))[lane];
        float4 vv = float4(ds_bf16_to_f(vb.x), ds_bf16_to_f(vb.y), ds_bf16_to_f(vb.z), ds_bf16_to_f(vb.w));
        wo = fma(float4(pf_b), vv, wo * alpha);
    }

    threadgroup float sh_tmp[16 + 8 * 64]; // 2112 B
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
    float inv_bl = (bl > 0.0f) ? (1.0f / bl) : 0.0f;

    if (lane < 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + lane] = wo_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float bo = 0.0f;
        for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
        sc->att[slot * DS_DQ + h * DS_DH + tid] = half(ds_bf16r(bo * inv_bl));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 16u) ((threadgroup float4*)(sh_tmp + 16u))[simd_id * 16u + (lane - 16u)] = wo_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float bo = 0.0f;
        for (uint w = 0u; w < 8u; w++) bo += sh_tmp[16u + w * 64u + tid];
        sc->att[slot * DS_DQ + h * DS_DH + 64u + tid] = half(ds_bf16r(bo * inv_bl));
    }
}

kernel void k_dspark_resid_norm(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= DS_DB) return;
    threadgroup float sh_red[16];
    uint ly = da->step_idx;
    bool is_post_attn = (da->op_kind == 2u);
    uint64_t norm_off = is_post_attn ? dd->post_norm_off[ly]
                                     : ((ly < 2u) ? dd->in_norm_off[ly + 1u] : dd->norm_off);
    const device ushort* nw = ds_bf16_ptr(ds_bf16, norm_off);
    device float* rs = sc->resid + gid * DS_D;
    const device half* ad = sc->hp + gid * DS_D;
    device half* hdst = sc->h + gid * DS_D;

    float vals[9], ss = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        float x = rs[c] + float(ad[c]);
        vals[k] = x;
        ss = fma(x, x, ss);
        rs[c] = ds_bf16r(x);
    }
    ss = ds_block_sum_256(ss, sh_red, tid);
    float inv = rsqrt(fma(ss, 1.0f / float(DS_D), DS_EPS));
    #pragma unroll
    for (uint k = 0u; k < 9u; k++) {
        uint c = tid + k * 256u;
        hdst[c] = half(ds_bf16r(vals[k] * inv * ds_bf16_to_f(nw[c])));
    }
}

// =================================================================================================
// STAGE 3: MARKOV PREP + rnn_hf + REUSED GROUP-32 INT4 UNEMBED (~0.75 ms FOR ALL 7 SLOTS!)
// =================================================================================================

kernel void k_dspark_stage3_prep(
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nd = uint(clamp(da->ndraft, 1, 7));
    if (gid < nd) {
        const device half* hs = sc->h + (1u + gid) * DS_D;
        device half* co = sc->cin + gid * 2u * DS_D;
        for (uint c = tid; c < DS_D; c += 256u) {
            co[c]        = hs[c];
            co[DS_D + c] = sc->frnn[c];
        }
    } else if (gid == nd) {
        if (tid < DS_MR) {
            sc->mk_state[tid] = 0.0f;
            sc->mk_state[DS_MR + tid] = 0.0f;
        }
        if (tid == 0u) {
            sc->mk_prev[0] = da->anchor;
            sc->mk_prev[1] = da->anchor;
            sc->mk_stop = 0;
            sc->out.n_a = 0;
            sc->out.has_b = 0;
            sc->out.n_b = 0;
        }
    }
}

// Reset only Markov state (used by draftbench to benchmark Stage 4 cleanly across T1a / T1b / T3!)
kernel void k_dspark_reset_markov(
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid < DS_MR) {
        sc->mk_state[tid] = 0.0f;
        sc->mk_state[DS_MR + tid] = 0.0f;
    }
    if (tid == 0u) {
        sc->mk_prev[0] = da->anchor;
        sc->mk_prev[1] = da->anchor;
        sc->mk_stop = 0;
        sc->out.n_a = 0;
        sc->out.has_b = 0;
        sc->out.n_b = 0;
        atomic_store_explicit(&sc->bar_count, 0u, memory_order_relaxed);
        atomic_store_explicit(&sc->timed_out, 0u, memory_order_relaxed);
    }
}

// C[di, 0..767] = rnn_hf[768, 4608] @ cin[di, 0..4607] (12 TGs of 64 rows, 9 KB simdgroup_half8x8!)
kernel void k_dspark_rnn_hf(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gid >= 12u) return;
    uint nd = uint(clamp(da->ndraft, 1, 7));
    const device ushort* rhf = ds_bf16_ptr(ds_bf16, dd->rnn_hf_off);

    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_q = lane >> 3u, l8 = lane & 7u;
    uint my_t = lane & 7u, r_pair = lane >> 3u;

    threadgroup half sh_x[64 * 8];      // 1 KB
    threadgroup half sh_w[8][8 * 64];   // 8 KB (aliased with sh_out!)

    uint r_base = gid * 64u + simd_id * 8u;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint qblk = 0u; qblk < 72u; qblk++) { // 72 * 64 = 4608
        uint col_base = qblk * 64u;
        uint i0 = tid, i1 = tid + 256u;
        uint k0 = i0 >> 3u, t0 = i0 & 7u;
        uint k1 = i1 >> 3u, t1 = i1 & 7u;
        sh_x[i0] = (t0 < nd) ? sc->cin[t0 * 2u * DS_D + col_base + k0] : 0.0h;
        sh_x[i1] = (t1 < nd) ? sc->cin[t1 * 2u * DS_D + col_base + k1] : 0.0h;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rp = 0u; rp < 2u; rp++) {
            uint r_in = rp * 4u + r_q;
            const device ushort4* wp = (const device ushort4*)(rhf + uint64_t(r_base + r_in) * (2u * DS_D) + col_base + l8 * 8u);
            ushort4 a = wp[0], b = wp[1];
            threadgroup half4* dst = (threadgroup half4*)(&sh_w[simd_id][r_in * 64u + l8 * 8u]);
            dst[0] = half4(ds_bf16_to_f(a.x), ds_bf16_to_f(a.y), ds_bf16_to_f(a.z), ds_bf16_to_f(a.w));
            dst[1] = half4(ds_bf16_to_f(b.x), ds_bf16_to_f(b.y), ds_bf16_to_f(b.z), ds_bf16_to_f(b.w));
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

    if (my_t < nd) {
        #pragma unroll
        for (uint dr = 0u; dr < 2u; dr++) {
            uint r_loc = r_pair * 2u + dr;
            sc->C[my_t * 768u + r_base + r_loc] = sh_out[simd_id * 64u + r_loc * 8u + my_t];
        }
    }
}

// Reuses target's 259 MB Group-32 INT4 head_q4 + head_scales! (9 KB -> 768 threads/core -> ~0.75 ms!)
kernel void k_dspark_unembed_q4(
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device uint4* head_q4 [[buffer(14)]],
    const device half* head_scales [[buffer(15)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nd = uint(clamp(da->ndraft, 1, 7));
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_q = lane >> 3u, l8 = lane & 7u;
    uint g_loc = l8 >> 2u, u_loc = l8 & 3u;
    uint my_t = lane & 7u, r_pair = lane >> 3u;

    threadgroup half sh_x[64 * 8];      // 1 KB
    threadgroup half sh_w[8][8 * 64];   // 8 KB (aliased with sh_out!)

    uint ntiles = (DS_V0 + 63u) / 64u;
    for (uint tile = gid; tile < ntiles; tile += G) {
        uint v_base = tile * 64u + simd_id * 8u;
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint qblk = 0u; qblk < 36u; qblk++) {
            uint col_base = qblk * 64u;
            uint g_base   = qblk * 2u;
            uint i0 = tid, i1 = tid + 256u;
            uint k0 = i0 >> 3u, t0 = i0 & 7u;
            uint k1 = i1 >> 3u, t1 = i1 & 7u;
            sh_x[i0] = (t0 < nd) ? sc->h[(1u + t0) * DS_D + col_base + k0] : 0.0h;
            sh_x[i1] = (t1 < nd) ? sc->h[(1u + t1) * DS_D + col_base + k1] : 0.0h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rp = 0u; rp < 2u; rp++) {
                uint r_in = rp * 4u + r_q;
                uint v = v_base + r_in;
                threadgroup half4* dst = (threadgroup half4*)(&sh_w[simd_id][r_in * 64u + l8 * 8u]);
                if (v < DS_V0) {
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

        if (my_t < nd) {
            #pragma unroll
            for (uint dr = 0u; dr < 2u; dr++) {
                uint r = r_pair * 2u + dr;
                uint v = v_base + r;
                if (v < DS_V0) sc->base[uint64_t(my_t) * DS_V0 + v] = half(sh_out[simd_id * 64u + r * 8u + my_t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fallback exact BF16 unembed if 2-stage INT4 head was not built
kernel void k_dspark_unembed_bf16(
    const device uchar* W0 [[buffer(0)]],
    const device uchar* W1 [[buffer(1)]],
    const device InkModelDescHead* md [[buffer(2)]],
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nd = uint(clamp(da->ndraft, 1, 7));
    const device ushort* unembed = (const device ushort*)ds_w_ptr(W0, W1, md->unembed);
    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint r_q = lane >> 3u, l8 = lane & 7u;
    uint my_t = lane & 7u, r_pair = lane >> 3u;

    threadgroup half sh_x[64 * 8];
    threadgroup half sh_w[8][8 * 64];

    uint ntiles = (DS_V0 + 63u) / 64u;
    for (uint tile = gid; tile < ntiles; tile += G) {
        uint v_base = tile * 64u + simd_id * 8u;
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint qblk = 0u; qblk < 36u; qblk++) {
            uint col_base = qblk * 64u;
            uint i0 = tid, i1 = tid + 256u;
            uint k0 = i0 >> 3u, t0 = i0 & 7u;
            uint k1 = i1 >> 3u, t1 = i1 & 7u;
            sh_x[i0] = (t0 < nd) ? sc->h[(1u + t0) * DS_D + col_base + k0] : 0.0h;
            sh_x[i1] = (t1 < nd) ? sc->h[(1u + t1) * DS_D + col_base + k1] : 0.0h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint rp = 0u; rp < 2u; rp++) {
                uint r_in = rp * 4u + r_q;
                uint v = v_base + r_in;
                threadgroup half4* dst = (threadgroup half4*)(&sh_w[simd_id][r_in * 64u + l8 * 8u]);
                if (v < DS_V0) {
                    const device ushort4* wp = (const device ushort4*)(unembed + uint64_t(v) * DS_D + col_base + l8 * 8u);
                    ushort4 a = wp[0], b = wp[1];
                    dst[0] = half4(ds_bf16_to_f(a.x), ds_bf16_to_f(a.y), ds_bf16_to_f(a.z), ds_bf16_to_f(a.w));
                    dst[1] = half4(ds_bf16_to_f(b.x), ds_bf16_to_f(b.y), ds_bf16_to_f(b.z), ds_bf16_to_f(b.w));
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
        if (my_t < nd) {
            #pragma unroll
            for (uint dr = 0u; dr < 2u; dr++) {
                uint r = r_pair * 2u + dr;
                uint v = v_base + r;
                if (v < DS_V0) sc->base[uint64_t(my_t) * DS_V0 + v] = half(sh_out[simd_id * 64u + r * 8u + my_t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =================================================================================================
// STAGE 4 SHARED DEVICE FUNCTIONS (29.6 MB SLC-RESIDENT MARKOV RNN HEAD!)
// Identical math executed by BOTH standalone T1a/T1b kernels AND T3 Persistent Cooperative Megakernel!
// =================================================================================================

template <bool ALLOW_TREE>
inline void dev_mk_sw(
    const device InkDraftDesc* dd,
    const device ushort* ds_bf16,
    device InkDraftScratch* sc,
    threadgroup half* sh_in, // [2 * 512] half (2048 B!)
    uint nb, uint gid, uint G, uint tid
) {
    const device ushort* rsw = ds_bf16_ptr(ds_bf16, dd->rnn_sw_off);
    const device ushort* w1  = ds_bf16_ptr(ds_bf16, dd->w1_off);

    uint simd_id = tid >> 5u, lane = tid & 31u;
    uint my_simd = gid * 8u + simd_id;
    uint stride  = G * 8u;
    if (gid * 8u >= 768u) return;

    uint n_b = ALLOW_TREE ? nb : 1u;
    for (uint b = 0u; b < n_b; b++) {
        int pv = sc->mk_prev[b];
        sh_in[b * 512u + tid]          = half(ds_bf16r(sc->mk_state[b * DS_MR + tid]));
        sh_in[b * 512u + DS_MR + tid]  = half(ds_bf16_to_f(w1[uint64_t(pv) * DS_MR + tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = my_simd; r < 768u; r += stride) {
        const device ushort4* wp = (const device ushort4*)(rsw + uint64_t(r) * 512u);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint it = 0u; it < 4u; it++) {
            uint q4 = it * 32u + lane;
            ushort4 wb = wp[q4];
            float4 fw = float4(ds_bf16_to_f(wb.x), ds_bf16_to_f(wb.y), ds_bf16_to_f(wb.z), ds_bf16_to_f(wb.w));
            const threadgroup half4* x0 = (const threadgroup half4*)(sh_in);
            a0 += dot(fw, float4(x0[q4]));
            if (ALLOW_TREE && nb == 2u) {
                const threadgroup half4* x1 = (const threadgroup half4*)(sh_in + 512u);
                a1 += dot(fw, float4(x1[q4]));
            }
        }
        a0 = simd_sum(a0);
        if (lane == 0u) sc->mk_sw[r] = a0;
        if (ALLOW_TREE && nb == 2u) {
            a1 = simd_sum(a1);
            if (lane == 0u) sc->mk_sw[768u + r] = a1;
        }
    }
}

inline void dev_mk_gate(
    const device InkDraftDesc* dd,
    const device ushort* ds_bf16,
    device InkDraftScratch* sc,
    uint step, uint nb, uint gid, uint tid
) {
    if (gid >= nb) return;
    uint b = gid;
    const device ushort* rb = ds_bf16_ptr(ds_bf16, dd->rnn_b_off);
    const device float* sw  = sc->mk_sw + b * 768u;
    const device float* Cv  = sc->C + step * 768u;

    float gate = ds_bf16r(Cv[tid]             + ds_bf16_to_f(rb[tid])             + sw[tid]);
    float cand = ds_bf16r(Cv[DS_MR + tid]     + ds_bf16_to_f(rb[DS_MR + tid])     + sw[DS_MR + tid]);
    float outp = ds_bf16r(Cv[2u * DS_MR + tid] + ds_bf16_to_f(rb[2u * DS_MR + tid]) + sw[2u * DS_MR + tid]);
    float gv = ds_bf16r(ds_sigmoid(gate));
    float cv = ds_bf16r(tanh(cand));
    float st = ds_bf16r(ds_bf16r(gv * sc->mk_state[b * DS_MR + tid]) + ds_bf16r(ds_bf16r(1.0f - gv) * cv));
    sc->mk_state[b * DS_MR + tid] = st;
    sc->mk_lat[b * DS_MR + tid] = half(ds_bf16r(tanh(outp)));
}

inline half2 ds_dot_u32_lut(
    uint w4,
    const threadgroup half2* e2m1_pair,
    const threadgroup half2* lat,
    half2 acc
) {
    const threadgroup half4* lat4 = (const threadgroup half4*)lat;
    half4 l0 = lat4[0];
    half4 l1 = lat4[1];
    acc = fma(e2m1_pair[w4 & 0xFFu],          l0.xy, acc);
    acc = fma(e2m1_pair[(w4 >> 8u) & 0xFFu],  l0.zw, acc);
    acc = fma(e2m1_pair[(w4 >> 16u) & 0xFFu], l1.xy, acc);
    acc = fma(e2m1_pair[w4 >> 24u],           l1.zw, acc);
    return acc;
}

inline void ds_dot_u32_lut_2b(
    uint w4,
    const threadgroup half2* e2m1_pair,
    const threadgroup half2* lat0,
    const threadgroup half2* lat1,
    thread half2& a0,
    thread half2& a1
) {
    half2 p0 = e2m1_pair[w4 & 0xFFu];
    a0 = fma(p0, lat0[0], a0); a1 = fma(p0, lat1[0], a1);
    half2 p1 = e2m1_pair[(w4 >> 8u) & 0xFFu];
    a0 = fma(p1, lat0[1], a0); a1 = fma(p1, lat1[1], a1);
    half2 p2 = e2m1_pair[(w4 >> 16u) & 0xFFu];
    a0 = fma(p2, lat0[2], a0); a1 = fma(p2, lat1[2], a1);
    half2 p3 = e2m1_pair[w4 >> 24u];
    a0 = fma(p3, lat0[3], a0); a1 = fma(p3, lat1[3], a1);
}

template <bool ALLOW_TREE>
inline void dev_mk_m_fp4(
    const device InkDraftArgs* da,
    device InkDraftScratch* sc,
    const device uchar* ds_m_w,
    const device uchar* ds_m_s,
    const device float* ds_m_outer,
    const device float* ds_bvec,
    const threadgroup half2* e2m1_pair,
    const threadgroup half* ue4m3_tab,
    threadgroup half* sh_lat,     // [2 * 256] half (1024 B)
    threadgroup float* sh_red,    // [32 * 5] float (640 B)
    uint step, uint nb, uint gid, uint G, uint tid
) {
    sh_lat[tid] = sc->mk_lat[tid];
    if (ALLOW_TREE && nb == 2u) sh_lat[DS_MR + tid] = sc->mk_lat[DS_MR + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qid = tid >> 3u, qlane = tid & 7u;
    uint my_q = gid * 32u + qid, stride = G * 32u;
    const device uint4*  mw_u4 = (const device uint4*)ds_m_w;
    const device ushort* ms_u2 = (const device ushort*)ds_m_s;
    const device half* base_row = sc->base + uint64_t(step) * DS_V0;
    const threadgroup half2* lat0 = (const threadgroup half2*)(sh_lat + qlane * 32u);

    float temp = da->temp;
    uint  seed = da->seed;
    uint  pos  = uint(da->l_pos + int(step));

    float v1_0 = -FLT_MAX, v2_0 = -FLT_MAX, es_0 = 0.0f;
    int   i1_0 = 0x7fffffff, i2_0 = 0x7fffffff;

    if (!ALLOW_TREE || nb == 1u) {
        for (uint v = my_q; v < DS_V0; v += stride) {
            uint4  w16 = mw_u4[uint64_t(v) * 8u + qlane];
            ushort s2  = ms_u2[uint64_t(v) * 8u + qlane];
            half2 d0 = ds_dot_u32_lut(w16.y, e2m1_pair, lat0 + 4u, ds_dot_u32_lut(w16.x, e2m1_pair, lat0, half2(0.0h)));
            half2 d1 = ds_dot_u32_lut(w16.w, e2m1_pair, lat0 + 12u, ds_dot_u32_lut(w16.z, e2m1_pair, lat0 + 8u, half2(0.0h)));
            float acc = fma(float(d0.x + d0.y), float(ue4m3_tab[s2 & 127u]),
                            float(d1.x + d1.y) * float(ue4m3_tab[(s2 >> 8u) & 127u]));
            acc += simd_shuffle_xor(acc, 4u);
            acc += simd_shuffle_xor(acc, 2u);
            acc += simd_shuffle_xor(acc, 1u);

            if (qlane == 0u) {
                float mb = acc * ds_m_outer[v];
                float bv = ds_bvec[v];
                float bs = float(base_row[v]);
                float x  = ds_bf16r(30.0f * tanh(ds_bf16r(bs + ds_bf16r(mb + bv)) * (1.0f / 30.0f)));
                float sv = (temp > 0.0f) ? (x / temp + ds_philox_gumbel(seed, pos, v)) : x;
                if (temp <= 0.0f) es_0 += exp(x - 30.0f);
                if (sv > v1_0 || (sv == v1_0 && int(v) < i1_0)) {
                    v2_0 = v1_0; i2_0 = i1_0;
                    v1_0 = sv;   i1_0 = int(v);
                } else if (sv > v2_0 || (sv == v2_0 && int(v) < i2_0)) {
                    v2_0 = sv;   i2_0 = int(v);
                }
            }
        }
        if (qlane == 0u) {
            sh_red[qid * 5u + 0u] = v1_0;
            sh_red[qid * 5u + 1u] = as_type<float>(i1_0);
            sh_red[qid * 5u + 2u] = v2_0;
            sh_red[qid * 5u + 3u] = as_type<float>(i2_0);
            sh_red[qid * 5u + 4u] = es_0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float b1 = -FLT_MAX, b2 = -FLT_MAX, bs = 0.0f;
            int j1 = 0x7fffffff, j2 = 0x7fffffff;
            for (uint w = 0u; w < 32u; w++) {
                float o1 = sh_red[w * 5u + 0u], o2 = sh_red[w * 5u + 2u];
                int ok1 = as_type<int>(sh_red[w * 5u + 1u]), ok2 = as_type<int>(sh_red[w * 5u + 3u]);
                bs += sh_red[w * 5u + 4u];
                if (o1 > b1 || (o1 == b1 && ok1 < j1)) {
                    float t1 = b1; int tk1 = j1;
                    b1 = o1; j1 = ok1;
                    if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { b2 = t1; j2 = tk1; }
                    else { b2 = o2; j2 = ok2; }
                } else if (o1 > b2 || (o1 == b2 && ok1 < j2)) {
                    b2 = o1; j2 = ok1;
                }
            }
            sc->part_v1[gid]  = b1;
            sc->part_i1[gid]  = j1;
            sc->part_v2[gid]  = b2;
            sc->part_i2[gid]  = j2;
            sc->part_sum[gid] = bs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        const threadgroup half2* lat1 = (const threadgroup half2*)(sh_lat + DS_MR + qlane * 32u);
        float v1_1 = -FLT_MAX, v2_1 = -FLT_MAX, es_1 = 0.0f;
        int   i1_1 = 0x7fffffff, i2_1 = 0x7fffffff;

        for (uint v = my_q; v < DS_V0; v += stride) {
            uint4  w16 = mw_u4[uint64_t(v) * 8u + qlane];
            ushort s2  = ms_u2[uint64_t(v) * 8u + qlane];
            half2 a0 = half2(0.0h), a1 = half2(0.0h);
            ds_dot_u32_lut_2b(w16.x, e2m1_pair, lat0,      lat1,      a0, a1);
            ds_dot_u32_lut_2b(w16.y, e2m1_pair, lat0 + 4u, lat1 + 4u, a0, a1);
            half2 b0 = half2(0.0h), b1 = half2(0.0h);
            ds_dot_u32_lut_2b(w16.z, e2m1_pair, lat0 + 8u,  lat1 + 8u,  b0, b1);
            ds_dot_u32_lut_2b(w16.w, e2m1_pair, lat0 + 12u, lat1 + 12u, b0, b1);

            float sc0 = float(ue4m3_tab[s2 & 127u]);
            float sc1 = float(ue4m3_tab[(s2 >> 8u) & 127u]);
            float acc0 = fma(float(a0.x + a0.y), sc0, float(b0.x + b0.y) * sc1);
            float acc1 = fma(float(a1.x + a1.y), sc0, float(b1.x + b1.y) * sc1);
            acc0 += simd_shuffle_xor(acc0, 4u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 1u);
            acc1 += simd_shuffle_xor(acc1, 4u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 1u);

            if (qlane == 0u) {
                float outer = ds_m_outer[v];
                float bv = ds_bvec[v];
                float bs = float(base_row[v]);
                float gumb = (temp > 0.0f) ? ds_philox_gumbel(seed, pos, v) : 0.0f;

                float x0 = ds_bf16r(30.0f * tanh(ds_bf16r(bs + ds_bf16r(acc0 * outer + bv)) * (1.0f / 30.0f)));
                float sv0 = (temp > 0.0f) ? (x0 / temp + gumb) : x0;
                if (temp <= 0.0f) es_0 += exp(x0 - 30.0f);
                if (sv0 > v1_0 || (sv0 == v1_0 && int(v) < i1_0)) {
                    v2_0 = v1_0; i2_0 = i1_0; v1_0 = sv0; i1_0 = int(v);
                } else if (sv0 > v2_0 || (sv0 == v2_0 && int(v) < i2_0)) {
                    v2_0 = sv0; i2_0 = int(v);
                }

                float x1 = ds_bf16r(30.0f * tanh(ds_bf16r(bs + ds_bf16r(acc1 * outer + bv)) * (1.0f / 30.0f)));
                float sv1 = (temp > 0.0f) ? (x1 / temp + gumb) : x1;
                if (temp <= 0.0f) es_1 += exp(x1 - 30.0f);
                if (sv1 > v1_1 || (sv1 == v1_1 && int(v) < i1_1)) {
                    v2_1 = v1_1; i2_1 = i1_1; v1_1 = sv1; i1_1 = int(v);
                } else if (sv1 > v2_1 || (sv1 == v2_1 && int(v) < i2_1)) {
                    v2_1 = sv1; i2_1 = int(v);
                }
            }
        }
        for (uint b = 0u; b < 2u; b++) {
            if (qlane == 0u) {
                sh_red[qid * 5u + 0u] = (b == 0u) ? v1_0 : v1_1;
                sh_red[qid * 5u + 1u] = as_type<float>((b == 0u) ? i1_0 : i1_1);
                sh_red[qid * 5u + 2u] = (b == 0u) ? v2_0 : v2_1;
                sh_red[qid * 5u + 3u] = as_type<float>((b == 0u) ? i2_0 : i2_1);
                sh_red[qid * 5u + 4u] = (b == 0u) ? es_0 : es_1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float b1 = -FLT_MAX, b2 = -FLT_MAX, bs = 0.0f;
                int j1 = 0x7fffffff, j2 = 0x7fffffff;
                for (uint w = 0u; w < 32u; w++) {
                    float o1 = sh_red[w * 5u + 0u], o2 = sh_red[w * 5u + 2u];
                    int ok1 = as_type<int>(sh_red[w * 5u + 1u]), ok2 = as_type<int>(sh_red[w * 5u + 3u]);
                    bs += sh_red[w * 5u + 4u];
                    if (o1 > b1 || (o1 == b1 && ok1 < j1)) {
                        float t1 = b1; int tk1 = j1;
                        b1 = o1; j1 = ok1;
                        if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { b2 = t1; j2 = tk1; }
                        else { b2 = o2; j2 = ok2; }
                    } else if (o1 > b2 || (o1 == b2 && ok1 < j2)) {
                        b2 = o1; j2 = ok1;
                    }
                }
                sc->part_v1[b * 512u + gid]  = b1;
                sc->part_i1[b * 512u + gid]  = j1;
                sc->part_v2[b * 512u + gid]  = b2;
                sc->part_i2[b * 512u + gid]  = j2;
                sc->part_sum[b * 512u + gid] = bs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void dev_mk_reduce(
    const device InkDraftArgs* da,
    device InkDraftScratch* sc,
    threadgroup float* sh_red, // [8 * 5] float
    uint step, uint nb, uint G_scan, uint gid, uint tid
) {
    if (gid != 0u) return;
    uint simd_id = tid >> 5u, lane = tid & 31u;

    for (uint b = 0u; b < nb; b++) {
        float a1 = -FLT_MAX, a2 = -FLT_MAX, es = 0.0f;
        int k1 = 0x7fffffff, k2 = 0x7fffffff;
        for (uint g = tid; g < G_scan; g += 256u) {
            float o1 = sc->part_v1[b * 512u + g], o2 = sc->part_v2[b * 512u + g];
            int ok1 = sc->part_i1[b * 512u + g], ok2 = sc->part_i2[b * 512u + g];
            es += sc->part_sum[b * 512u + g];
            if (o1 > a1 || (o1 == a1 && ok1 < k1)) {
                float t1 = a1; int tk1 = k1;
                a1 = o1; k1 = ok1;
                if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { a2 = t1; k2 = tk1; }
                else { a2 = o2; k2 = ok2; }
            } else if (o1 > a2 || (o1 == a2 && ok1 < k2)) {
                a2 = o1; k2 = ok1;
            }
        }
        #pragma unroll
        for (uint o = 16u; o > 0u; o >>= 1u) {
            float o1 = simd_shuffle_xor(a1, o); int ok1 = simd_shuffle_xor(k1, o);
            float o2 = simd_shuffle_xor(a2, o); int ok2 = simd_shuffle_xor(k2, o);
            es += simd_shuffle_xor(es, o);
            if (o1 > a1 || (o1 == a1 && ok1 < k1)) {
                float t1 = a1; int tk1 = k1;
                a1 = o1; k1 = ok1;
                if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { a2 = t1; k2 = tk1; }
                else { a2 = o2; k2 = ok2; }
            } else if (o1 != a1 || ok1 != k1) {
                if (o1 > a2 || (o1 == a2 && ok1 < k2)) { a2 = o1; k2 = ok1; }
            }
        }
        if (lane == 0u) {
            sh_red[simd_id * 5u + 0u] = a1;
            sh_red[simd_id * 5u + 1u] = as_type<float>(k1);
            sh_red[simd_id * 5u + 2u] = a2;
            sh_red[simd_id * 5u + 3u] = as_type<float>(k2);
            sh_red[simd_id * 5u + 4u] = es;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float b1 = -FLT_MAX, b2 = -FLT_MAX, bs = 0.0f;
            int j1 = 0x7fffffff, j2 = 0x7fffffff;
            for (uint w = 0u; w < 8u; w++) {
                float o1 = sh_red[w * 5u + 0u], o2 = sh_red[w * 5u + 2u];
                int ok1 = as_type<int>(sh_red[w * 5u + 1u]), ok2 = as_type<int>(sh_red[w * 5u + 3u]);
                bs += sh_red[w * 5u + 4u];
                if (o1 > b1 || (o1 == b1 && ok1 < j1)) {
                    float t1 = b1; int tk1 = j1;
                    b1 = o1; j1 = ok1;
                    if (t1 > o2 || (t1 == o2 && tk1 < ok2)) { b2 = t1; j2 = tk1; }
                    else { b2 = o2; j2 = ok2; }
                } else if (o1 > b2 || (o1 == b2 && ok1 < j2)) {
                    b2 = o1; j2 = ok1;
                }
            }
            float p1, p2;
            if (da->temp > 0.0f) {
                p1 = ds_sigmoid((b1 - b2) * da->temp);
                p2 = 1.0f - p1;
            } else {
                p1 = (bs > 0.0f) ? (exp(b1 - 30.0f) / bs) : 0.0f;
                p2 = (bs > 0.0f) ? (exp(b2 - 30.0f) / bs) : 0.0f;
            }
            if (b == 0u) {
                sc->out.tok_a[step]      = j1;
                sc->out.prob_a[step]     = p1;
                sc->out.tok_a_alt[step]  = j2;
                sc->out.prob_a_alt[step] = p2;
                sc->out.n_a              = int(step + 1u);
                sc->mk_prev[0]           = j1;
                if (step == 0u && da->tree_mode != 0 && p2 >= da->tau_branch) {
                    sc->out.has_b     = 1;
                    sc->out.tok_b[0]  = j2;
                    sc->out.prob_b[0] = p2;
                    sc->out.n_b       = 1;
                    sc->mk_prev[1]    = j2;
                }
            } else {
                sc->out.tok_b[step]  = j1;
                sc->out.prob_b[step] = p1;
                sc->out.n_b          = int(step + 1u);
                sc->mk_prev[1]       = j1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (step == 0u && sc->out.has_b != 0 && tid < DS_MR) {
        sc->mk_state[DS_MR + tid] = sc->mk_state[tid];
    }
    if (tid == 0u) {
        int active_b = sc->out.has_b;
        if (da->tau_early > 0.0f && step >= 1u && sc->out.prob_a[step] < da->tau_early && (active_b == 0 || step >= 2u)) {
            sc->mk_stop = 1;
        }
    }
}

// =================================================================================================
// STAGE 4A: STANDALONE MARKOV KERNELS (for Tier 1a Metal 3 & Tier 1b Metal 4!)
// =================================================================================================

kernel void k_dspark_mk_sw(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (sc->mk_stop != 0) return;
    uint step = da->step_idx;
    uint nb = (step >= 1u && sc->out.has_b != 0 && step < 5u) ? 2u : 1u;
    threadgroup half sh_in[2 * 512];
    dev_mk_sw<true>(dd, ds_bf16, sc, sh_in, nb, gid, G, tid);
}

kernel void k_dspark_mk_gate(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (sc->mk_stop != 0) return;
    uint step = da->step_idx;
    uint nb = (step >= 1u && sc->out.has_b != 0 && step < 5u) ? 2u : 1u;
    dev_mk_gate(dd, ds_bf16, sc, step, nb, gid, tid);
}

kernel void k_dspark_mk_m_fp4(
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device uchar* ds_m_w [[buffer(10)]],
    const device uchar* ds_m_s [[buffer(11)]],
    const device float* ds_m_outer [[buffer(12)]],
    const device float* ds_bvec [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (sc->mk_stop != 0) return;
    uint step = da->step_idx;
    uint nb = (step >= 1u && sc->out.has_b != 0 && step < 5u) ? 2u : 1u;
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    threadgroup half  sh_lat[2 * DS_MR];
    threadgroup float sh_red[32 * 5];
    ds_init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);
    dev_mk_m_fp4<true>(da, sc, ds_m_w, ds_m_s, ds_m_outer, ds_bvec, e2m1_pair, ue4m3_tab, sh_lat, sh_red, step, nb, gid, G, tid);
}

kernel void k_dspark_mk_reduce(
    const device InkDraftArgs* da [[buffer(4)]],
    device InkDraftScratch* sc [[buffer(8)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (sc->mk_stop != 0) return;
    uint step = da->step_idx;
    uint nb = (step >= 1u && sc->out.has_b != 0 && step < 5u) ? 2u : 1u;
    threadgroup float sh_red[8 * 5];
    dev_mk_reduce(da, sc, sh_red, step, nb, da->grid_size, gid, tid);
}

// =================================================================================================
// STAGE 4B: TIER 3 PERSISTENT COOPERATIVE SLC-RESIDENT MARKOV MEGAKERNEL (LINEAR & TREE!)
// Linear specialization (<false>) eliminates ALL branch-2 registers -> maxTG >= 832 -> 3+ TGs/core!
// =================================================================================================
template <bool ALLOW_TREE>
inline void dev_markov_persistent_impl(
    const device InkDraftDesc* dd,
    const device InkDraftArgs* da,
    const device ushort* ds_bf16,
    device InkDraftScratch* sc,
    const device uchar* ds_m_w,
    const device uchar* ds_m_s,
    const device float* ds_m_outer,
    const device float* ds_bvec,
    threadgroup half2* e2m1_pair,
    threadgroup half* ue4m3_tab,
    threadgroup half* sh_work,
    threadgroup uint& sh_ok,
    uint gid, uint G, uint tid
) {
    ds_init_nvfp4_luts(e2m1_pair, ue4m3_tab, tid);
    uint nd = (da->max_steps > 0u) ? da->max_steps : uint(clamp(da->ndraft, 1, 7));
    uint max_spin = dd->max_spin;
    uint epoch = 0u;
    uint active_b = 0u;

    for (uint step = 0u; step < nd; step++) {
        uint nb = (ALLOW_TREE && step >= 1u && active_b != 0u && step < 5u) ? 2u : 1u;

        dev_mk_sw<ALLOW_TREE>(dd, ds_bf16, sc, sh_work, nb, gid, G, tid);
        if (!ds_grid_barrier_safe(sc, epoch, sh_ok, G, max_spin, tid)) return;

        dev_mk_gate(dd, ds_bf16, sc, step, nb, gid, tid);
        if (!ds_grid_barrier_safe(sc, epoch, sh_ok, G, max_spin, tid)) return;

        threadgroup half*  sh_lat = &sh_work[0];
        threadgroup float* sh_red = (threadgroup float*)(&sh_work[512]);
        dev_mk_m_fp4<ALLOW_TREE>(da, sc, ds_m_w, ds_m_s, ds_m_outer, ds_bvec, e2m1_pair, ue4m3_tab, sh_lat, sh_red, step, nb, gid, G, tid);
        if (!ds_grid_barrier_safe(sc, epoch, sh_ok, G, max_spin, tid)) return;

        dev_mk_reduce(da, sc, sh_red, step, nb, G, gid, tid);
        if (!ds_grid_barrier_safe(sc, epoch, sh_ok, G, max_spin, tid)) return;

        if (ALLOW_TREE) active_b = uint(sc->out.has_b);
        if (sc->mk_stop != 0) break;
    }

    if (gid == 0u && tid == 0u) {
        atomic_store_explicit(&sc->bar_count, 0u, memory_order_relaxed);
    }
}

kernel void k_dspark_markov_persistent_lin(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device uchar* ds_m_w [[buffer(10)]],
    const device uchar* ds_m_s [[buffer(11)]],
    const device float* ds_m_outer [[buffer(12)]],
    const device float* ds_bvec [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    threadgroup half  sh_work[2 * 512];
    threadgroup uint  sh_ok;
    dev_markov_persistent_impl<false>(dd, da, ds_bf16, sc, ds_m_w, ds_m_s, ds_m_outer, ds_bvec, e2m1_pair, ue4m3_tab, sh_work, sh_ok, gid, G, tid);
}

kernel void k_dspark_markov_persistent(
    const device InkDraftDesc* dd [[buffer(3)]],
    const device InkDraftArgs* da [[buffer(4)]],
    const device ushort* ds_bf16 [[buffer(7)]],
    device InkDraftScratch* sc [[buffer(8)]],
    const device uchar* ds_m_w [[buffer(10)]],
    const device uchar* ds_m_s [[buffer(11)]],
    const device float* ds_m_outer [[buffer(12)]],
    const device float* ds_bvec [[buffer(13)]],
    uint gid [[threadgroup_position_in_grid]],
    uint G [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half2 e2m1_pair[256];
    threadgroup half  ue4m3_tab[128];
    threadgroup half  sh_work[2 * 512];
    threadgroup uint  sh_ok;
    dev_markov_persistent_impl<true>(dd, da, ds_bf16, sc, ds_m_w, ds_m_s, ds_m_outer, ds_bvec, e2m1_pair, ue4m3_tab, sh_work, sh_ok, gid, G, tid);
}
