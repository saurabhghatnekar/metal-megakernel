#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

// =================================================================================================
// PROBE A: Bounded-Timeout Forward-Progress, Co-Residency Cliff (G_max), and Coherence Probes
//
// NOTE ON METAL MEMORY MODEL (MSL 3.2 / 4.0):
//   1. MSL atomic_*_explicit ONLY supports `memory_order_relaxed`.
//   2. Cross-threadgroup visibility requires `coherent(device)` buffers +
//      `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)`.
//   3. Every spin loop has a strict upper bound `max_spin` so an unscheduled threadgroup can NEVER
//      deadlock macOS or trigger the GPU watchdog.
// =================================================================================================

struct ProgressParams {
    uint grid_size;      // number of threadgroups G
    uint num_barriers;   // consecutive sense-reversing barriers K to execute after initial rendezvous
    uint max_spin;       // safety timeout iterations per barrier
    uint work_iters;     // extra ALU work between barriers
    uint reg_mode;       // 0 = low regs / no fence, 1 = with device fence, 2 = high regs
};

struct ProgressOut {
    atomic_uint arrived_init;    // how many TGs reached barrier 0 before timeout
    atomic_uint max_concurrent;  // max simultaneous active TGs observed at rendezvous
    atomic_uint active_now;      // live counter of currently executing TGs
    atomic_uint bar_count;       // sense-reversing barrier arrival counter
    atomic_uint bar_sense;       // sense-reversing barrier epoch
    atomic_uint timed_out;       // non-zero if ANY TG hit max_spin
    atomic_uint completed_tgs;   // TGs that completed all K barriers cleanly
    atomic_uint coherence_errs;  // cross-TG ping-pong checksum mismatches
    atomic_uint total_spins;     // accumulated spin count (diagnostic)
    uint        pad[7];
};

// Safe bounded global barrier across G threadgroups using monotonic arrival counter (zero reset race!).
// `poll_mode`:
//   0 = atomic_load_explicit (plain)
//   1 = atomic_load_explicit + device fence in spin loop
//   2 = atomic_fetch_or_explicit(..., 0u) (forces L2/SLC global atomic unit!)
inline bool safe_grid_barrier_ex(
    device coherent(device) ProgressOut* st,
    uint G,
    uint max_spin,
    uint tid,
    thread uint& local_epoch,
    threadgroup uint& ok_flag,
    bool use_device_fence,
    uint poll_mode
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (use_device_fence) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    uint target = (local_epoch + 1u) * G;
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->bar_count, 1u, memory_order_relaxed) + 1u;
        if (cur >= target) {
            if (use_device_fence) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
            atomic_store_explicit(&st->bar_sense, local_epoch + 1u, memory_order_relaxed);
            ok_flag = 1u;
        } else {
            uint spins = 0u;
            uint ok = 0u;
            while (spins < max_spin) {
                uint val = 0u;
                if (poll_mode == 0u) {
                    val = atomic_load_explicit(&st->bar_count, memory_order_relaxed);
                } else if (poll_mode == 1u) {
                    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    val = atomic_load_explicit(&st->bar_count, memory_order_relaxed);
                } else {
                    val = atomic_fetch_or_explicit(&st->bar_count, 0u, memory_order_relaxed);
                }
                if (val >= target) {
                    ok = 1u;
                    break;
                }
                if (atomic_load_explicit(&st->timed_out, memory_order_relaxed) != 0u) {
                    ok = 0u;
                    break;
                }
                spins++;
            }
            if (!ok) {
                atomic_store_explicit(&st->timed_out, 1u, memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&st->total_spins, spins, memory_order_relaxed);
            ok_flag = ok;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local_epoch += 1u;
    if (use_device_fence) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    return ok_flag != 0u;
}

inline bool safe_grid_barrier(
    device coherent(device) ProgressOut* st,
    uint G,
    uint max_spin,
    uint tid,
    thread uint& local_sense,
    threadgroup uint& ok_flag,
    bool use_device_fence
) {
    return safe_grid_barrier_ex(st, G, max_spin, tid, local_sense, ok_flag, use_device_fence, 2u);
}

// Probe A1: Co-residency & progress test (low register pressure, dynamic threadgroup memory)
kernel void k_probe_progress_low(
    device coherent(device) ProgressOut* st                  [[buffer(0)]],
    device coherent(device) uint* pingpong  [[buffer(1)]],
    constant ProgressParams& p              [[buffer(2)]],
    threadgroup uchar* dyn_tg               [[threadgroup(0)]],
    uint gid                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    if (tid == 0u) dyn_tg[0] = (uchar)(gid & 0xFFu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->active_now, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&st->max_concurrent, cur, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->arrived_init, 1u, memory_order_relaxed);
    }

    uint local_sense = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        if (tid == 0u) {
            uint token = ((b + 1u) * 2654435761u) ^ (gid * 2246822519u) ^ (uint)dyn_tg[0];
            pingpong[(b & 1u) * p.grid_size + gid] = token;
        }
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, true)) {
            all_ok = false;
            break;
        }
        if (tid == 0u) {
            uint nbr = (gid + 1u) % p.grid_size;
            uint expected = ((b + 1u) * 2654435761u) ^ (nbr * 2246822519u) ^ (nbr & 0xFFu);
            uint got = pingpong[(b & 1u) * p.grid_size + nbr];
            if (got != expected) {
                atomic_fetch_add_explicit(&st->coherence_errs, 1u, memory_order_relaxed);
            }
        }
        float acc = (float)(tid + gid);
        for (uint w = 0u; w < p.work_iters; w++) {
            acc = fma(acc, 0.99991f, 0.00013f);
        }
        if (acc == -123456.0f && tid == 0u) {
            pingpong[0] = as_type<uint>(acc);
        }
    }

    if (tid == 0u) {
        if (all_ok) {
            atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
        }
        atomic_fetch_sub_explicit(&st->active_now, 1u, memory_order_relaxed);
    }
}

// Probe A2: High-register-pressure variant (holds 64 live FP32 registers across barriers!)
kernel void k_probe_progress_highreg(
    device coherent(device) ProgressOut* st                  [[buffer(0)]],
    device coherent(device) uint* pingpong  [[buffer(1)]],
    constant ProgressParams& p              [[buffer(2)]],
    threadgroup uchar* dyn_tg               [[threadgroup(0)]],
    uint gid                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    float r[64];
    for (uint i = 0u; i < 64u; i++) {
        r[i] = (float)((tid + i * 7u + gid) & 255u) * 0.00390625f;
    }
    if (tid == 0u) dyn_tg[0] = (uchar)(gid & 0xFFu);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->active_now, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&st->max_concurrent, cur, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->arrived_init, 1u, memory_order_relaxed);
    }

    uint local_sense = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        #pragma unroll
        for (uint i = 0u; i < 64u; i++) {
            r[i] = fma(r[i], 0.9999f, r[(i + 13u) & 63u] * 0.0001f);
        }
        if (tid == 0u) {
            uint token = ((b + 1u) * 2654435761u) ^ (gid * 2246822519u);
            pingpong[(b & 1u) * p.grid_size + gid] = token;
        }
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, true)) {
            all_ok = false;
            break;
        }
        if (tid == 0u) {
            uint nbr = (gid + 1u) % p.grid_size;
            uint expected = ((b + 1u) * 2654435761u) ^ (nbr * 2246822519u);
            if (pingpong[(b & 1u) * p.grid_size + nbr] != expected) {
                atomic_fetch_add_explicit(&st->coherence_errs, 1u, memory_order_relaxed);
            }
        }
    }

    float s = 0.0f;
    for (uint i = 0u; i < 64u; i++) s += r[i];
    if (s == -999999.0f && tid == 0u) pingpong[0] = as_type<uint>(s);

    if (tid == 0u) {
        if (all_ok) atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
        atomic_fetch_sub_explicit(&st->active_now, 1u, memory_order_relaxed);
    }
}

// Probe A3: Coherence ablation — WITHOUT coherent(device) qualifier!
kernel void k_probe_coherence_plain(
    device coherent(device) ProgressOut* st        [[buffer(0)]],
    device uint* pingpong         [[buffer(1)]], // intentionally NON-coherent!
    constant ProgressParams& p    [[buffer(2)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->active_now, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&st->max_concurrent, cur, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->arrived_init, 1u, memory_order_relaxed);
    }

    uint local_sense = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        uint nbr = (gid + 1u) % p.grid_size;
        // Alternate halves by barrier parity: a neighbor that leaves barrier b first
        // writes its b+1 value to the other half, so it cannot overwrite the value
        // checked below before this TG reads it.
        uint half_base = (b & 1u) * p.grid_size * 32u;
        uint pre = pingpong[half_base + nbr * 32u + (tid & 31u)];
        if (pre == 0xDEADBEEFu && tid == 0u) pingpong[0] = pre;
        uint my_val = ((b + 1u) * 2654435761u) ^ (gid * 2246822519u) ^ (tid & 31u);
        if (tid < 32u) {
            pingpong[half_base + gid * 32u + tid] = my_val;
        }
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, p.reg_mode != 0u)) {
            all_ok = false;
            break;
        }
        if (tid < 32u) {
            uint exp_val = ((b + 1u) * 2654435761u) ^ (nbr * 2246822519u) ^ tid;
            if (pingpong[half_base + nbr * 32u + tid] != exp_val) {
                atomic_fetch_add_explicit(&st->coherence_errs, 1u, memory_order_relaxed);
            }
        }
    }

    if (tid == 0u) {
        if (all_ok) atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
        atomic_fetch_sub_explicit(&st->active_now, 1u, memory_order_relaxed);
    }
}

// Same L1-prewarmed 128B stress test WITH `coherent(device)`!
kernel void k_probe_coherence_coherent(
    device coherent(device) ProgressOut* st                  [[buffer(0)]],
    device coherent(device) uint* pingpong  [[buffer(1)]],
    constant ProgressParams& p              [[buffer(2)]],
    uint gid                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    if (tid == 0u) {
        uint cur = atomic_fetch_add_explicit(&st->active_now, 1u, memory_order_relaxed) + 1u;
        atomic_fetch_max_explicit(&st->max_concurrent, cur, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->arrived_init, 1u, memory_order_relaxed);
    }

    uint local_sense = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        uint nbr = (gid + 1u) % p.grid_size;
        // Alternate halves by barrier parity: a neighbor that leaves barrier b first
        // writes its b+1 value to the other half, so it cannot overwrite the value
        // checked below before this TG reads it.
        uint half_base = (b & 1u) * p.grid_size * 32u;
        uint pre = pingpong[half_base + nbr * 32u + (tid & 31u)];
        if (pre == 0xDEADBEEFu && tid == 0u) pingpong[0] = pre;
        uint my_val = ((b + 1u) * 2654435761u) ^ (gid * 2246822519u) ^ (tid & 31u);
        if (tid < 32u) {
            pingpong[half_base + gid * 32u + tid] = my_val;
        }
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, p.reg_mode != 0u)) {
            all_ok = false;
            break;
        }
        if (tid < 32u) {
            uint exp_val = ((b + 1u) * 2654435761u) ^ (nbr * 2246822519u) ^ tid;
            if (pingpong[half_base + nbr * 32u + tid] != exp_val) {
                atomic_fetch_add_explicit(&st->coherence_errs, 1u, memory_order_relaxed);
            }
        }
    }

    if (tid == 0u) {
        if (all_ok) atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
        atomic_fetch_sub_explicit(&st->active_now, 1u, memory_order_relaxed);
    }
}

// Probe A4: Controlled 1-variable ablation of atomic polling & coherent(device) on barrier state!
// p.reg_mode = poll_mode (0 = atomic_load, 1 = fence + atomic_load, 2 = atomic_fetch_or(0))
// Plain (non-coherent) st version vs coherent(device) st version!
kernel void k_probe_poll_plain(
    device ProgressOut* st        [[buffer(0)]], // intentionally NON-coherent st!
    device uint* dummy            [[buffer(1)]],
    constant ProgressParams& p    [[buffer(2)]],
    uint gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    uint local_epoch = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        uint target = (local_epoch + 1u) * p.grid_size;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (tid == 0u) {
            uint cur = atomic_fetch_add_explicit(&st->bar_count, 1u, memory_order_relaxed) + 1u;
            if (cur >= target) {
                ok_flag = 1u;
            } else {
                uint spins = 0u, ok = 0u;
                while (spins < p.max_spin) {
                    uint val = 0u;
                    if (p.reg_mode == 0u) {
                        val = atomic_load_explicit(&st->bar_count, memory_order_relaxed);
                    } else if (p.reg_mode == 1u) {
                        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                        val = atomic_load_explicit(&st->bar_count, memory_order_relaxed);
                    } else {
                        val = atomic_fetch_or_explicit(&st->bar_count, 0u, memory_order_relaxed);
                    }
                    if (val >= target) { ok = 1u; break; }
                    if (atomic_load_explicit(&st->timed_out, memory_order_relaxed) != 0u) { ok = 0u; break; }
                    spins++;
                }
                if (!ok) atomic_store_explicit(&st->timed_out, 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&st->total_spins, spins, memory_order_relaxed);
                ok_flag = ok;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        local_epoch += 1u;
        if (ok_flag == 0u) { all_ok = false; break; }
    }
    if (tid == 0u && all_ok) atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
    (void)dummy;
}

kernel void k_probe_poll_coherent(
    device coherent(device) ProgressOut* st [[buffer(0)]],
    device uint* dummy                      [[buffer(1)]],
    constant ProgressParams& p              [[buffer(2)]],
    uint gid                                [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    threadgroup uint ok_flag;
    uint local_epoch = 0u;
    bool all_ok = true;
    for (uint b = 0u; b < p.num_barriers; b++) {
        if (!safe_grid_barrier_ex(st, p.grid_size, p.max_spin, tid, local_epoch, ok_flag, true, p.reg_mode)) {
            all_ok = false;
            break;
        }
    }
    if (tid == 0u && all_ok) atomic_fetch_add_explicit(&st->completed_tgs, 1u, memory_order_relaxed);
    (void)dummy;
}

// =================================================================================================
// PROBE B: 5-Tier Dispatch & Sync Spectrum (Identical Synthetic Transformer-Stage GEMV Compute!)
// =================================================================================================

struct StageParams {
    uint num_stages;
    uint rows;
    uint cols;
    uint grid_size;
    uint stage_idx;
    uint weight_stride;
    uint weight_stages;
    uint max_spin;
};

inline void run_stage_gemv(
    const device float4* W_stage,
    const device coherent(device) float4* x_in,
    device coherent(device) float4* y_out,
    uint rows,
    uint cols4,
    uint gid,
    uint grid_size,
    uint tid,
    uint tg_size
) {
    if (rows == 0u || cols4 == 0u) return;
    uint simd_lane = tid & 31u;
    uint simd_id   = tid >> 5u;
    uint n_simds   = tg_size >> 5u;
    for (uint r_base = gid * n_simds; r_base < rows; r_base += grid_size * n_simds) {
        uint row = r_base + simd_id;
        if (row < rows) {
            const device float4* wrow = W_stage + (size_t)row * cols4;
            float4 acc = float4(0.0f);
            for (uint k = simd_lane; k < cols4; k += 32u) {
                acc = fma(wrow[k], x_in[k], acc);
            }
            float sum = acc.x + acc.y + acc.z + acc.w;
            sum = simd_sum(sum);
            float out_val = tanh(sum * 0.001f);
            if (simd_lane == 0u) {
                ((device coherent(device) float*)y_out)[row] = out_val;
            }
        }
    }
}

kernel void k_stage_dispatch(
    const device float4* W_all             [[buffer(0)]],
    device coherent(device) float4* act_a  [[buffer(1)]],
    device coherent(device) float4* act_b  [[buffer(2)]],
    constant StageParams& p                [[buffer(3)]],
    uint gid                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    uint s = p.stage_idx;
    const device coherent(device) float4* xin = ((s & 1u) == 0u) ? act_a : act_b;
    device coherent(device) float4* yout      = ((s & 1u) == 0u) ? act_b : act_a;
    const device float4* ws = W_all + (size_t)(s % p.weight_stages) * p.weight_stride;
    run_stage_gemv(ws, xin, yout, p.rows, p.cols >> 2u, gid, p.grid_size, tid, tg_size);
}

// Note: ICB buffer pointers must be plain `device T*` for `compute_command::set_kernel_buffer`.
struct IcbArgBuf {
    command_buffer icb;
    compute_pipeline_state pso;
    const device float4* W_all;
    device float4* act_a;
    device float4* act_b;
    device StageParams* stage_params_arr;
    uint num_stages;
    uint grid_size;
    uint tg_size;
};

kernel void k_encode_icb(
    device const IcbArgBuf& args [[buffer(0)]],
    uint tid                     [[thread_position_in_grid]]
) {
    if (tid >= args.num_stages) return;
    compute_command cmd(args.icb, tid);
    cmd.set_compute_pipeline_state(args.pso);
    cmd.set_kernel_buffer(args.W_all, 0);
    cmd.set_kernel_buffer(args.act_a, 1);
    cmd.set_kernel_buffer(args.act_b, 2);
    cmd.set_kernel_buffer(args.stage_params_arr + tid, 3);
    if (tid > 0u) {
        cmd.set_barrier();
    }
    cmd.concurrent_dispatch_threadgroups(uint3(args.grid_size, 1, 1), uint3(args.tg_size, 1, 1));
}

kernel void k_persistent_gridbar(
    const device float4* W_all             [[buffer(0)]],
    device coherent(device) float4* act_a  [[buffer(1)]],
    device coherent(device) float4* act_b  [[buffer(2)]],
    constant StageParams& p                [[buffer(3)]],
    device coherent(device) ProgressOut* st                 [[buffer(4)]],
    uint gid                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    threadgroup uint ok_flag;
    uint local_sense = 0u;
    uint cols4 = p.cols >> 2u;
    for (uint s = 0u; s < p.num_stages; s++) {
        const device coherent(device) float4* xin = ((s & 1u) == 0u) ? act_a : act_b;
        device coherent(device) float4* yout      = ((s & 1u) == 0u) ? act_b : act_a;
        const device float4* ws = W_all + (size_t)(s % p.weight_stages) * p.weight_stride;
        run_stage_gemv(ws, xin, yout, p.rows, cols4, gid, p.grid_size, tid, tg_size);
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, true)) {
            return;
        }
    }
}

kernel void k_persistent_event_counter(
    const device float4* W_all             [[buffer(0)]],
    device coherent(device) float4* act_a  [[buffer(1)]],
    device coherent(device) float4* act_b  [[buffer(2)]],
    constant StageParams& p                [[buffer(3)]],
    device coherent(device) atomic_uint* events             [[buffer(4)]],
    device coherent(device) atomic_uint* timed_out          [[buffer(5)]],
    uint gid                               [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint tg_size                           [[threads_per_threadgroup]]
) {
    threadgroup uint ok_flag;
    uint cols4 = p.cols >> 2u;
    for (uint s = 0u; s < p.num_stages; s++) {
        const device coherent(device) float4* xin = ((s & 1u) == 0u) ? act_a : act_b;
        device coherent(device) float4* yout      = ((s & 1u) == 0u) ? act_b : act_a;
        const device float4* ws = W_all + (size_t)(s % p.weight_stages) * p.weight_stride;
        run_stage_gemv(ws, xin, yout, p.rows, cols4, gid, p.grid_size, tid, tg_size);

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (tid == 0u) {
            atomic_fetch_add_explicit(&events[s], 1u, memory_order_relaxed);
            uint spins = 0u;
            uint ok = 0u;
            while (spins < p.max_spin) {
                if (atomic_fetch_or_explicit(&events[s], 0u, memory_order_relaxed) >= p.grid_size) {
                    ok = 1u;
                    break;
                }
                if (atomic_fetch_or_explicit(timed_out, 0u, memory_order_relaxed) != 0u) {
                    ok = 0u;
                    break;
                }
                spins++;
            }
            if (!ok) atomic_store_explicit(timed_out, 1u, memory_order_relaxed);
            ok_flag = ok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ok_flag == 0u) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
}

// =================================================================================================
// PROBE C: System Level Cache (SLC, 48 MB on M2 Max) Loop-Residency & Effective Bandwidth
// =================================================================================================

struct SlcParams {
    uint num_float4;
    uint num_loops;
    uint grid_size;
    uint max_spin;
};

kernel void k_slc_pass_single(
    const device float4* data [[buffer(0)]],
    device float* sink        [[buffer(1)]],
    constant SlcParams& p     [[buffer(2)]],
    uint gid                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]]
) {
    uint total_threads = p.grid_size * tg_size;
    uint gtid = gid * tg_size + tid;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    uint n = p.num_float4;
    for (uint i = gtid; i < n; i += total_threads * 2u) {
        acc0 += data[i];
        if (i + total_threads < n) acc1 += data[i + total_threads];
    }
    float v = (acc0.x + acc0.y + acc0.z + acc0.w) + (acc1.x + acc1.y + acc1.z + acc1.w);
    v = simd_sum(v);
    if (tid == 0u) sink[gid] = v;
}

kernel void k_slc_pass_persistent(
    const device float4* data [[buffer(0)]],
    device float* sink        [[buffer(1)]],
    constant SlcParams& p     [[buffer(2)]],
    device coherent(device) ProgressOut* st    [[buffer(3)]],
    uint gid                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]]
) {
    threadgroup uint ok_flag;
    uint total_threads = p.grid_size * tg_size;
    uint gtid = gid * tg_size + tid;
    uint n = p.num_float4;
    uint local_sense = 0u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint lp = 0u; lp < p.num_loops; lp++) {
        for (uint i = gtid; i < n; i += total_threads * 2u) {
            acc0 += data[i];
            if (i + total_threads < n) acc1 += data[i + total_threads];
        }
        if (!safe_grid_barrier(st, p.grid_size, p.max_spin, tid, local_sense, ok_flag, false)) {
            return;
        }
    }
    float v = (acc0.x + acc0.y + acc0.z + acc0.w) + (acc1.x + acc1.y + acc1.z + acc1.w);
    v = simd_sum(v);
    if (tid == 0u) sink[gid] = v;
}

// =================================================================================================
// PROBE D: Background GPU Compositor / Display-Load Simulator
// =================================================================================================

kernel void k_compositor_frame(
    const device float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid < n) {
        float4 a = src[tid];
        float4 b = fma(a, float4(0.95f), float4(0.05f));
        dst[tid] = fma(b, b, a * 0.1f);
    }
}
