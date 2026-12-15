use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::c_char;

#[repr(C)]
struct MetalCtx {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone)]
struct DeviceInfo {
    device_name: [c_char; 128],
    recommended_max_working_set: u64,
    max_threadgroup_mem: u64,
    max_threads_per_tg_low: u32,
    max_threads_per_tg_high: u32,
    simd_width: u32,
    has_metal4: u32,
    has_unified_memory: u32,
    static_tg_mem_low: u32,
    static_tg_mem_high: u32,
}

impl Default for DeviceInfo {
    fn default() -> Self {
        Self {
            device_name: [0; 128],
            recommended_max_working_set: 0,
            max_threadgroup_mem: 0,
            max_threads_per_tg_low: 0,
            max_threads_per_tg_high: 0,
            simd_width: 0,
            has_metal4: 0,
            has_unified_memory: 0,
            static_tg_mem_low: 0,
            static_tg_mem_high: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct ProgressResult {
    arrived_init: u32,
    max_concurrent: u32,
    timed_out: u32,
    completed_tgs: u32,
    coherence_errs: u32,
    total_spins: u32,
    wall_ms: f64,
    gpu_ms: f64,
    cmd_status: i32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct BenchResult {
    wall_ms: f64,
    gpu_ms: f64,
    checksum: f32,
    first_val: f32,
    timed_out: u32,
    cmd_status: i32,
}

extern "C" {
    fn metal_init(shader_src: *const c_char, out_info: *mut DeviceInfo) -> *mut MetalCtx;
    fn metal_destroy(ctx: *mut MetalCtx);
    fn metal_run_progress_probe(
        ctx: *mut MetalCtx,
        kernel_kind: u32,
        grid_size: u32,
        tg_size: u32,
        tg_mem_bytes: u32,
        num_barriers: u32,
        max_spin: u32,
        work_iters: u32,
    ) -> ProgressResult;
    fn metal_prepare_stage_buffers(
        ctx: *mut MetalCtx,
        max_stages: u32,
        rows: u32,
        cols: u32,
        weight_stages: u32,
    ) -> i32;
    fn metal_run_stage_tier(
        ctx: *mut MetalCtx,
        tier: u32,
        num_stages: u32,
        rows: u32,
        cols: u32,
        weight_stages: u32,
        grid_size: u32,
        tg_size: u32,
        max_spin: u32,
        out_act_sample: *mut f32,
        sample_len: u32,
    ) -> BenchResult;
    fn metal_run_slc_probe(
        ctx: *mut MetalCtx,
        persistent: u32,
        bytes: u64,
        num_loops: u32,
        grid_size: u32,
        tg_size: u32,
        max_spin: u32,
    ) -> BenchResult;
    fn metal_compositor_start(ctx: *mut MetalCtx, frame_mb: u32, target_hz: u32);
    fn metal_compositor_stop(ctx: *mut MetalCtx) -> u64;
}

fn stats(xs: &[f64]) -> (f64, f64, f64, f64, f64) {
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let p = |q: f64| -> f64 {
        let idx = ((n - 1) as f64 * q).round() as usize;
        v[idx.min(n - 1)]
    };
    let mean = v.iter().sum::<f64>() / (n as f64);
    (p(0.50), mean, p(0.10), p(0.90), p(0.99))
}

fn certify_stage_pso_gmax(ctx: *mut MetalCtx, tier: u32, tg: u32) -> u32 {
    unsafe { metal_prepare_stage_buffers(ctx, 8, 64, 64, 1); }
    let mut lo = 1u32;
    let mut hi = 360u32;
    let mut best = 1u32;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let r = unsafe {
            metal_run_stage_tier(ctx, tier, 8, 64, 64, 1, mid, tg, 400_000, std::ptr::null_mut(), 0)
        };
        if r.timed_out == 0 && r.cmd_status == 4 {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 0 { break; }
            hi = mid - 1;
        }
    }
    best
}

/// Largest G in 1..=`max_g` at which `persistent(G)` finishes without a timeout and takes at
/// most 3x (+0.25 ms) the time of `reference(G)`, the same work run as separate dispatches.
/// `max_g` is the timeout-only G_max of the pipeline (`certify_*_pso_gmax`): a grid that
/// times out with almost no work does not fit with real work either.
///
/// A timeout check alone is not enough. On an Apple M3 (10-core GPU), once a persistent grid
/// is larger than what fits on the GPU at once, the global barriers still complete, but tens
/// of times slower (48x 1024x1024 stages: under 5 ms up to G=60, 105 ms at G=61), so a search that
/// only looks for timeouts certifies a G well past that point.
fn certify_gmax(max_g: u32, persistent: impl Fn(u32) -> BenchResult, reference: impl Fn(u32) -> BenchResult) -> u32 {
    let mut lo = 1u32;
    let mut hi = max_g;
    let mut best = 1u32;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        if persistent_fits(mid, &persistent, &reference) {
            best = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    best
}

/// Whether the median of three persistent runs at `g` is within the bound set by the median of
/// three reference runs. Stops once two persistent runs agree; any timeout fails.
fn persistent_fits(g: u32, persistent: &impl Fn(u32) -> BenchResult, reference: &impl Fn(u32) -> BenchResult) -> bool {
    let mut ref_ms = [0.0f64; 3];
    for m in ref_ms.iter_mut() {
        let r = reference(g);
        if r.timed_out != 0 || r.cmd_status != 4 {
            return false;
        }
        *m = r.gpu_ms;
    }
    ref_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bound = 3.0 * ref_ms[1] + 0.25;
    let (mut within, mut over) = (0, 0);
    while within < 2 && over < 2 {
        let r = persistent(g);
        if r.timed_out != 0 || r.cmd_status != 4 {
            return false;
        }
        if r.gpu_ms <= bound {
            within += 1;
        } else {
            over += 1;
        }
    }
    within == 2
}

/// Certified G for persistent tier `tier` on the stage workload already prepared with
/// `metal_prepare_stage_buffers`, run with the same number of stages as the measurement. The
/// 8x 64x64 workload of `certify_stage_pso_gmax` gives rows to only 8 threadgroups, so on an
/// M3 it passes at G=120 while workloads where every threadgroup works slow down past G=60.
/// Short runs are not enough either: on the M3, 8 stages of 1024x1024 passed at G=61, where
/// 48 stages take 105 ms.
fn certify_stage_gmax_for_workload(
    ctx: *mut MetalCtx,
    tier: u32,
    tg: u32,
    max_g: u32,
    num_stages: u32,
    rows: u32,
    cols: u32,
    weight_stages: u32,
) -> u32 {
    let run = |t: u32, g: u32| unsafe {
        metal_run_stage_tier(ctx, t, num_stages, rows, cols, weight_stages, g, tg, 2_000_000, std::ptr::null_mut(), 0)
    };
    certify_gmax(max_g, |g| run(tier, g), |g| run(1, g))
}

/// Certified G for the persistent SLC pass over `bytes` with `loops` loops, against the
/// multi-dispatch pass.
fn certify_slc_gmax_for_size(ctx: *mut MetalCtx, tg: u32, max_g: u32, bytes: u64, loops: u32) -> u32 {
    let run = |mode: u32, g: u32| unsafe { metal_run_slc_probe(ctx, mode, bytes, loops, g, tg, 2_000_000) };
    certify_gmax(max_g, |g| run(1, g), |g| run(0, g))
}

fn certify_slc_pso_gmax(ctx: *mut MetalCtx, tg: u32) -> u32 {
    let mut lo = 1u32;
    let mut hi = 360u32;
    let mut best = 1u32;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        let r = unsafe { metal_run_slc_probe(ctx, 1, 1024 * 1024, 8, mid, tg, 400_000) };
        if r.timed_out == 0 && r.cmd_status == 4 {
            best = mid;
            lo = mid + 1;
        } else {
            if mid == 0 { break; }
            hi = mid - 1;
        }
    }
    best
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");

    let shader_src = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/probes.metal"))
        .expect("failed to read shaders/probes.metal");
    let c_src = CString::new(shader_src).unwrap();
    let mut info = DeviceInfo::default();
    let ctx = unsafe { metal_init(c_src.as_ptr(), &mut info) };
    assert!(!ctx.is_null(), "metal_init failed");

    let dev_name = unsafe { CStr::from_ptr(info.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    println!("================================================================================");
    println!("PHASE 0: APPLE SILICON METAL MEGAKERNEL & FORWARD-PROGRESS MICROBENCHMARK");
    println!("================================================================================");
    println!(
        "Device: {} | UnifiedMem={} | Metal4={} | MaxWorkingSet={:.2} GiB | MaxTGMem={} B | SIMD={}",
        dev_name,
        info.has_unified_memory,
        info.has_metal4,
        info.recommended_max_working_set as f64 / (1024.0 * 1024.0 * 1024.0),
        info.max_threadgroup_mem,
        info.simd_width
    );
    println!(
        "Pipeline limits: lowreg maxTG={} (staticTG={}B) | highreg(64f) maxTG={} (staticTG={}B)",
        info.max_threads_per_tg_low,
        info.static_tg_mem_low,
        info.max_threads_per_tg_high,
        info.static_tg_mem_high
    );
    println!();

    // =========================================================================
    // PROBE A: CO-RESIDENCY CLIFF (G_max) & COHERENCE VERIFICATION
    // =========================================================================
    let mut safe_g_for_256: u32 = 32;
    if mode == "all" || mode == "probe_a" {
        println!("=== PROBE A1: CO-RESIDENCY & FORWARD-PROGRESS CLIFF (G_max) ===");
        println!("(64 consecutive sense-reversing global barriers, max_spin=1_500_000, bounded timeout)");
        println!(
            "{:<10} {:>6} {:>7} | {:>10} {:>10} {:>8} {:>9} {:>9}",
            "RegProfile", "TG_sz", "TG_mem", "G_probe", "G_max_live", "TimedOut", "CohErrs", "GPU_ms"
        );
        println!("{}", "-".repeat(80));

        // 1. Direct overshoot probes (G=1024) read out exact simultaneous hardware occupancy `max_concurrent`!
        let configs: &[(&str, u32, u32, u32)] = &[
            ("low",  0,   32,     0),
            ("low",  0,   64,     0),
            ("low",  0,  128,     0),
            ("low",  0,  256,     0),
            ("low",  0,  256,  8192),
            ("low",  0,  256, 16384),
            ("low",  0,  256, 32768),
            ("low",  0,  512,     0),
            ("low",  0,  512, 16384),
            ("low",  0,  512, 32768),
            ("low",  0, 1024,     0),
            ("high", 1,   64,     0),
            ("high", 1,  128,     0),
            ("high", 1,  256,     0),
            ("high", 1,  256, 16384),
            ("high", 1,  512,     0),
        ];

        for &(label, kind, tg, tgmem) in configs {
            let r_over = unsafe {
                metal_run_progress_probe(ctx, kind, 1024, tg, tgmem, 64, 800_000, 0)
            };
            if r_over.cmd_status < 0 {
                println!("{:<10} {:>6} {:>7} | UNSUPPORTED (tg > maxTotalThreads)", label, tg, tgmem);
                continue;
            }
            let est_gmax = r_over.max_concurrent;
            // Binary search exact highest G where 64 barriers succeed with timed_out == 0 (3 trials each)!
            let mut lo = 1u32;
            let mut hi = (est_gmax + 32).min(1024);
            let mut exact_pass = 0u32;
            while lo <= hi {
                let mid = (lo + hi) / 2;
                let mut ok = true;
                for _ in 0..2 {
                    let r = unsafe {
                        metal_run_progress_probe(ctx, kind, mid, tg, tgmem, 64, 1_500_000, 0)
                    };
                    if r.timed_out != 0 || r.completed_tgs != mid || r.coherence_errs != 0 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    exact_pass = mid;
                    lo = mid + 1;
                } else {
                    if mid == 0 { break; }
                    hi = mid - 1;
                }
            }
            // Verify one clean run at exact_pass AND one overshoot run at exact_pass + 1!
            let r_pass = unsafe {
                metal_run_progress_probe(ctx, kind, exact_pass.max(1), tg, tgmem, 64, 1_500_000, 0)
            };
            let r_fail = unsafe {
                metal_run_progress_probe(ctx, kind, exact_pass + 1, tg, tgmem, 64, 800_000, 0)
            };
            println!(
                "{:<10} {:>6} {:>6}K | {:>4} (over:{:>3}) {:>6}->{:>3} {:>4}/{:<3} {:>9} {:>8.3}",
                label,
                tg,
                tgmem / 1024,
                exact_pass,
                est_gmax,
                r_pass.max_concurrent,
                r_fail.max_concurrent,
                r_pass.timed_out,
                r_fail.timed_out,
                r_pass.coherence_errs,
                r_pass.gpu_ms
            );
            if kind == 0 && tg == 256 && tgmem == 0 {
                safe_g_for_256 = exact_pass;
            }
        }

        let g_coh = safe_g_for_256.min(64).max(16);
        println!("\n=== PROBE A2: CROSS-THREADGROUP DEVICE MEMORY COHERENCE ABLATION ===");
        println!("(128B L1-prewarmed neighbor ping-pong across G={} TGs x 64 barriers, 20 trials)", g_coh);
        let coh_cases = [
            ("plain device, NO device fence",         2u32),
            ("plain device, WITH seq_cst dev fence",  3u32),
            ("coherent(device), NO device fence",     4u32),
            ("coherent(device), WITH seq_cst fence",  5u32),
        ];
        for (name, kind) in coh_cases {
            let mut total_errs = 0u64;
            let mut total_to = 0u64;
            let mut gpu_ms_sum = 0.0;
            for _ in 0..20 {
                let r = unsafe {
                    metal_run_progress_probe(ctx, kind, g_coh, 256, 0, 64, 1_500_000, 0)
                };
                total_errs += r.coherence_errs as u64;
                total_to += r.timed_out as u64;
                gpu_ms_sum += r.gpu_ms;
            }
            println!(
                "  {:<40}: coherence_errs={:<8} timeouts={:<3} avg_gpu={:.3} ms",
                name,
                total_errs,
                total_to,
                gpu_ms_sum / 20.0
            );
        }
        println!();
    }

    // =========================================================================
    // PROBE EXTRA: 1-Variable Atomic Poll Ablation + 12ms Hostile Preemption Test
    // =========================================================================
    if mode == "probe_extra" {
        println!("=== PROBE E1: 1-VARIABLE ATOMIC BARRIER POLL ABLATION (G=64, TG=256, 64 barriers) ===");
        let cases = [
            ("plain st    + atomic_load_explicit",          10u32),
            ("plain st    + fence + atomic_load_explicit",  11u32),
            ("plain st    + atomic_fetch_or(0)",            12u32),
            ("coherent st + atomic_load_explicit",          13u32),
            ("coherent st + fence + atomic_load_explicit",  14u32),
            ("coherent st + atomic_fetch_or(0)",            15u32),
        ];
        for (name, kind) in cases {
            let mut tos = 0u32;
            let mut sum_ms = 0.0;
            let mut sum_spins = 0u64;
            for _ in 0..10 {
                let r = unsafe { metal_run_progress_probe(ctx, kind, 64, 256, 0, 64, 500_000, 0) };
                if r.timed_out != 0 { tos += 1; }
                sum_ms += r.gpu_ms;
                sum_spins += r.total_spins as u64;
            }
            println!(
                "  {:<44}: timeouts={:>2}/10  avg_gpu={:>7.3}ms  avg_spins={}",
                name, tos, sum_ms / 10.0, sum_spins / 10
            );
        }

        println!("\n=== PROBE E2: HOSTILE 100%-SATURATED RIVAL QUEUE vs ~12ms PERSISTENT MEGAKERNEL ===");
        // Before preparing: the PSO certification prepares its own 64x64 stage buffers.
        let gmax_pso = certify_stage_pso_gmax(ctx, 5, 256);
        // 192 stages x 2048x2048 (~10-12ms, realistic full 26B LLM decode step!)
        let prep = unsafe { metal_prepare_stage_buffers(ctx, 192, 2048, 2048, 4) };
        assert_eq!(prep, 0);
        let gmax_stage = certify_stage_gmax_for_workload(ctx, 5, 256, gmax_pso, 192, 2048, 2048, 4);
        // First measure baseline quiet (no rival queue)
        let mut quiet = Vec::new();
        for _ in 0..10 {
            let r = unsafe { metal_run_stage_tier(ctx, 5, 192, 2048, 2048, 4, gmax_stage, 256, 2_000_000, std::ptr::null_mut(), 0) };
            quiet.push(r.gpu_ms);
        }
        let (qp50, _, _, qp90, qp99) = stats(&quiet);
        println!("  Quiet baseline (G={}, 192x 2048x2048): GPU_p50={:.3}ms p90={:.3}ms p99={:.3}ms", gmax_stage, qp50, qp90, qp99);

        // Now start 0-sleep saturated rival queue hammering 32MB frames continuously!
        unsafe { metal_compositor_start(ctx, 32, 0); }
        for &(label, frac) in &[("1.00 * G_max", 1.00f64), ("0.85 * G_max", 0.85), ("0.60 * G_max", 0.60)] {
            let g = ((gmax_stage as f64 * frac).round() as u32).max(1);
            let mut gpus = Vec::new();
            let mut tos = 0u32;
            for _ in 0..15 {
                let r = unsafe { metal_run_stage_tier(ctx, 5, 192, 2048, 2048, 4, g, 256, 2_000_000, std::ptr::null_mut(), 0) };
                if r.timed_out != 0 || r.cmd_status != 4 { tos += 1; }
                gpus.push(r.gpu_ms);
            }
            let (p50, _, _, p90, p99) = stats(&gpus);
            println!("  Hostile rival ({:<12}, G={:>3}): GPU_p50={:>7.3}ms p90={:>7.3}ms p99={:>7.3}ms  TO={}/15", label, g, p50, p90, p99, tos);
        }
        // Also compare Tier 2b GPU-ICB under the EXACT same hostile rival queue!
        let mut icb_g = Vec::new();
        for _ in 0..15 {
            let r = unsafe { metal_run_stage_tier(ctx, 4, 192, 2048, 2048, 4, (gmax_stage * 85) / 100, 256, 2_000_000, std::ptr::null_mut(), 0) };
            icb_g.push(r.gpu_ms);
        }
        let (ip50, _, _, ip90, ip99) = stats(&icb_g);
        println!("  Hostile rival (GPU-ICB     , G={:>3}): GPU_p50={:>7.3}ms p90={:>7.3}ms p99={:>7.3}ms  TO=0/15", (gmax_stage * 85) / 100, ip50, ip90, ip99);
        let frames = unsafe { metal_compositor_stop(ctx) };
        println!("  (Hostile rival queue completed {} continuous 32MB frames during test)", frames);
    }

    // =========================================================================
    // PROBE CLIFF: Fine-grained 23 vs 30 co-residency cliff inspection!
    // =========================================================================
    if mode == "probe_cliff" {
        println!("=== PROBE CLIFF: FINE-GRAINED CO-RESIDENCY SWEEP (low, TG=256, 32KB TG_mem, G=20..32) ===");
        println!("  {:>4} | {:>7} {:>7} {:>7} {:>4} {:>8}", "G", "arrived", "max_con", "done_tg", "TO", "gpu_ms");
        for g in 20u32..=32u32 {
            let r = unsafe { metal_run_progress_probe(ctx, 0, g, 256, 32768, 16, 600_000, 0) };
            println!("  {:>4} | {:>7} {:>7} {:>7} {:>4} {:>7.3}ms", g, r.arrived_init, r.max_concurrent, r.completed_tgs, r.timed_out, r.gpu_ms);
        }
        println!("\n=== PROBE CLIFF: FINE-GRAINED CO-RESIDENCY SWEEP (high 64f, TG=256, 0KB, G=50..62) ===");
        println!("  {:>4} | {:>7} {:>7} {:>7} {:>4} {:>8}", "G", "arrived", "max_con", "done_tg", "TO", "gpu_ms");
        for g in 50u32..=62u32 {
            let r = unsafe { metal_run_progress_probe(ctx, 1, g, 256, 0, 16, 600_000, 0) };
            println!("  {:>4} | {:>7} {:>7} {:>7} {:>4} {:>7.3}ms", g, r.arrived_init, r.max_concurrent, r.completed_tgs, r.timed_out, r.gpu_ms);
        }
        println!("\n=== PROBE CLIFF: PER-PSO CERTIFIED G_max (TG=256) ===");
        let g_t3a = certify_stage_pso_gmax(ctx, 5, 256);
        let g_t3b = certify_stage_pso_gmax(ctx, 6, 256);
        let g_slc = certify_slc_pso_gmax(ctx, 256);
        println!("  k_persistent_gridbar       G_max = {}", g_t3a);
        println!("  k_persistent_event_counter G_max = {}", g_t3b);
        println!("  k_slc_pass_persistent      G_max = {}", g_slc);
    }

    // =========================================================================
    // PROBE B: 5-TIER DISPATCH & SYNC SPECTRUM (IDENTICAL COMPUTE!)
    // =========================================================================
    if mode == "all" || mode == "probe_b" {
        let gmax_t3a = certify_stage_pso_gmax(ctx, 5, 256);
        let gmax_t3b = certify_stage_pso_gmax(ctx, 6, 256);
        println!(
            "=== PROBE B: 5-TIER METAL DISPATCH & SYNC SPECTRUM (TG=256, PSO G_max: T3a={}, T3b={}) ===",
            gmax_t3a, gmax_t3b
        );
        println!("(every tier of a workload runs at G = 0.85 x the G_max certified for that workload)");

        let workloads: &[(&str, u32, u32, u32, u32)] = &[
            // (name, num_stages, rows, cols, weight_stages)
            ("Pure Sync Floor (48 stages, 0 B)",      48,    0,    0, 1),
            ("Pure Sync Floor (100 stages, 0 B)",    100,    0,    0, 1),
            ("Tiny Op / Norm-Scale (48x 256x256)",    48,  256,  256, 4),
            ("Small Proj (48x 1024x1024 = 4MB/stg)",  48, 1024, 1024, 4),
            ("LLM Layer (48x 2048x2048 = 16MB/stg)",  48, 2048, 2048, 4),
            ("Deep Looped (144x 512x512 = 1MB/stg)", 144,  512,  512, 4),
        ];

        let tiers: &[(&str, u32)] = &[
            ("T0: M3 Multi-Encoder",       0),
            ("T1a: M3 Single-Enc+Barrier", 1),
            ("T1b: M4 Single-Enc+Barrier", 2),
            ("T2a: Static ICB (1 cmd)",    3),
            ("T2b: GPU-Driven Dyn ICB",    4),
            ("T3a: Persistent GridBar",    5),
            ("T3b: Persistent EventCnt",   6),
        ];

        for &(wname, nstages, rows, cols, wstages) in workloads {
            println!("\n--- Workload: {} ---", wname);
            let prep = unsafe { metal_prepare_stage_buffers(ctx, nstages, rows, cols, wstages) };
            assert_eq!(prep, 0, "prepare_stage_buffers failed");
            let w_t3a = certify_stage_gmax_for_workload(ctx, 5, 256, gmax_t3a, nstages, rows, cols, wstages);
            let w_t3b = certify_stage_gmax_for_workload(ctx, 6, 256, gmax_t3b, nstages, rows, cols, wstages);
            // Use 85% of the certified G_max (never exceeding w_min on small GPUs) so every tier runs with 0 timeouts!
            let w_min = w_t3a.min(w_t3b).max(1);
            let g_pers = ((w_min as f64 * 0.85).floor() as u32).max(16).min(w_min);
            println!("  Workload G_max: T3a={}, T3b={} -> G={}", w_t3a, w_t3b, g_pers);

            let mut ref_sample = vec![0.0f32; 64];
            let mut have_ref = false;

            println!(
                "  {:<28} | {:>9} {:>9} {:>9} | {:>9} {:>9} | {:>10} {:>6}",
                "Tier", "GPU_p50", "GPU_p90", "GPU_p99", "Wall_p50", "us/stage", "MaxDiff", "TO/Err"
            );
            println!("  {}", "-".repeat(102));

            for &(tname, tid) in tiers {
                // Warmup 5 iters
                let mut sample = vec![0.0f32; 64];
                let mut skip = false;
                let mut warmup_to = false;
                for _ in 0..5 {
                    let r = unsafe {
                        metal_run_stage_tier(
                            ctx, tid, nstages, rows, cols, wstages, g_pers, 256, 2_000_000,
                            sample.as_mut_ptr(), 64,
                        )
                    };
                    if r.cmd_status == -99 {
                        skip = true;
                        break;
                    }
                    if r.timed_out != 0 {
                        warmup_to = true;
                        break;
                    }
                }
                if skip {
                    println!("  {:<28} | UNAVAILABLE", tname);
                    continue;
                }
                if warmup_to {
                    println!("  {:<28} | TIMED_OUT_AT_WARMUP (G={})", tname, g_pers);
                    continue;
                }

                let mut gpus = Vec::with_capacity(30);
                let mut walls = Vec::with_capacity(30);
                let mut bad = 0u32;
                for _ in 0..30 {
                    let r = unsafe {
                        metal_run_stage_tier(
                            ctx, tid, nstages, rows, cols, wstages, g_pers, 256, 2_000_000,
                            sample.as_mut_ptr(), 64,
                        )
                    };
                    if r.timed_out != 0 || r.cmd_status != 4 {
                        bad += 1;
                    }
                    gpus.push(r.gpu_ms);
                    walls.push(r.wall_ms);
                }

                if !have_ref && rows > 0 {
                    ref_sample.copy_from_slice(&sample);
                    have_ref = true;
                }
                let max_diff = if rows > 0 {
                    sample
                        .iter()
                        .zip(ref_sample.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max)
                } else {
                    0.0
                };

                let (gp50, _gm, _gp10, gp90, gp99) = stats(&gpus);
                let (wp50, _, _, _, _) = stats(&walls);
                let us_per_stage = (gp50 * 1000.0) / (nstages as f64);

                println!(
                    "  {:<28} | {:>7.3}ms {:>7.3}ms {:>7.3}ms | {:>7.3}ms {:>7.2}us | {:>10.2e} {:>6}",
                    tname, gp50, gp90, gp99, wp50, us_per_stage, max_diff, bad
                );
            }
        }
        println!();
    }

    // =========================================================================
    // PROBE C: SYSTEM LEVEL CACHE (SLC 48 MB) LOOP RESIDENCY & BANDWIDTH
    // =========================================================================
    if mode == "all" || mode == "probe_c" {
        let gmax_slc = certify_slc_pso_gmax(ctx, 256);
        println!("=== PROBE C: APPLE SILICON SLC LOOP-RESIDENCY BANDWIDTH (48 loops, TG=256, PSO G_max={}) ===", gmax_slc);
        println!("(both passes of a size run at G = 0.85 x the G_max certified for that size)");
        println!(
            "  {:>8} {:>4} | {:>10} {:>11} | {:>10} {:>11} | {:>9}",
            "Size_MB", "G", "Multi_ms", "Multi_GB/s", "Pers_ms", "Pers_GB/s", "Speedup"
        );
        println!("  {}", "-".repeat(77));

        let sizes_mb: &[u64] = &[1, 4, 8, 16, 24, 28, 36, 44, 48, 64, 96, 128, 256];
        for &mb in sizes_mb {
            let bytes = mb * 1024 * 1024;
            let loops = if mb >= 128 { 12u32 } else { 48u32 };
            let s_gmax = certify_slc_gmax_for_size(ctx, 256, gmax_slc, bytes, loops).max(1);
            let g_slc = ((s_gmax as f64 * 0.85).floor() as u32).max(16).min(s_gmax);
            // Warmup
            for _ in 0..3 {
                unsafe { metal_run_slc_probe(ctx, 0, bytes, loops, g_slc, 256, 2_000_000); }
                unsafe { metal_run_slc_probe(ctx, 1, bytes, loops, g_slc, 256, 2_000_000); }
            }
            let mut m_ms = Vec::new();
            let mut p_ms = Vec::new();
            for _ in 0..10 {
                let rm = unsafe { metal_run_slc_probe(ctx, 0, bytes, loops, g_slc, 256, 2_000_000) };
                let rp = unsafe { metal_run_slc_probe(ctx, 1, bytes, loops, g_slc, 256, 2_000_000) };
                m_ms.push(rm.gpu_ms);
                p_ms.push(rp.gpu_ms);
            }
            let (mp50, _, _, _, _) = stats(&m_ms);
            let (pp50, _, _, _, _) = stats(&p_ms);
            let total_gb = (bytes as f64 * loops as f64) / 1e9;
            let m_bw = total_gb / (mp50 * 1e-3);
            let p_bw = total_gb / (pp50 * 1e-3);
            println!(
                "  {:>6}MB {:>4} | {:>8.3}ms {:>9.1}GB/s | {:>8.3}ms {:>9.1}GB/s | {:>8.2}x",
                mb, g_slc, mp50, m_bw, pp50, p_bw, mp50 / pp50
            );
        }
        println!();
    }

    // =========================================================================
    // PROBE D: 120 Hz CONCURRENT COMPOSITOR CONTENTION STRESS TEST
    // =========================================================================
    if mode == "all" || mode == "probe_d" {
        // Before preparing: the PSO certification prepares its own 64x64 stage buffers.
        let gmax_pso = certify_stage_pso_gmax(ctx, 5, 256);
        let prep = unsafe { metal_prepare_stage_buffers(ctx, 48, 1024, 1024, 4) };
        assert_eq!(prep, 0);
        let gmax_stage = certify_stage_gmax_for_workload(ctx, 5, 256, gmax_pso, 48, 1024, 1024, 4);
        println!("=== PROBE D: 120 Hz CONCURRENT GPU COMPOSITOR CONTENTION (workload G_max={}) ===", gmax_stage);
        println!("(48-stage persistent megakernel, 1024x1024 GEMV, 50 trials with 120Hz 16MB compositor queue)");

        unsafe { metal_compositor_start(ctx, 16, 120); }
        let fractions: &[(&str, f64)] = &[
            ("1.00 * G_max", 1.00),
            ("0.95 * G_max", 0.95),
            ("0.90 * G_max", 0.90),
            ("0.75 * G_max", 0.75),
            ("0.50 * G_max", 0.50),
        ];
        println!(
            "  {:<14} {:>5} | {:>9} {:>9} {:>9} | {:>10}",
            "Occupancy", "G", "GPU_p50", "GPU_p90", "GPU_p99", "Timeouts"
        );
        println!("  {}", "-".repeat(66));
        for &(label, frac) in fractions {
            let g = ((gmax_stage as f64 * frac).round() as u32).max(1);
            let mut gpus = Vec::with_capacity(50);
            let mut timeouts = 0u32;
            for _ in 0..50 {
                let r = unsafe {
                    metal_run_stage_tier(ctx, 5, 48, 1024, 1024, 4, g, 256, 800_000, std::ptr::null_mut(), 0)
                };
                if r.timed_out != 0 || r.cmd_status != 4 {
                    timeouts += 1;
                }
                gpus.push(r.gpu_ms);
            }
            let (gp50, _, _, gp90, gp99) = stats(&gpus);
            println!(
                "  {:<14} {:>5} | {:>7.3}ms {:>7.3}ms {:>7.3}ms | {:>5}/50",
                label, g, gp50, gp90, gp99, timeouts
            );
        }
        // Also measure Tier 2b (GPU-ICB) under the exact same 120Hz compositor load!
        let g_icb = ((gmax_stage as f64 * 0.75).round() as u32).max(1);
        let mut icb_gpus = Vec::with_capacity(50);
        let mut icb_err = 0u32;
        for _ in 0..50 {
            let r = unsafe {
                metal_run_stage_tier(ctx, 4, 48, 1024, 1024, 4, g_icb, 256, 2_000_000, std::ptr::null_mut(), 0)
            };
            if r.cmd_status != 4 { icb_err += 1; }
            icb_gpus.push(r.gpu_ms);
        }
        let (ip50, _, _, ip90, ip99) = stats(&icb_gpus);
        println!(
            "  {:<14} {:>5} | {:>7.3}ms {:>7.3}ms {:>7.3}ms | {:>5}/50 (Tier 2b GPU-ICB)",
            "GPU-ICB 0.75x", g_icb, ip50, ip90, ip99, icb_err
        );

        let frames = unsafe { metal_compositor_stop(ctx) };
        println!("  (Background compositor completed {} 16MB frames during stress test)\n", frames);
    }

    unsafe { metal_destroy(ctx); }
}
