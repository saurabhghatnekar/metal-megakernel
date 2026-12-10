#[path = "../safetensors.rs"]
mod safetensors;
#[path = "../w12_pack.rs"]
mod w12_pack;

use safetensors::MmapSafetensors;
use w12_pack::{build_w12_and_head, W12LayerOffsets};
use std::ffi::{c_void, CStr, CString};
use std::fs;
use std::os::raw::c_char;
use std::time::Instant;

#[repr(C)]
struct Qwen3Ctx {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Qwen3LayerOffsets {
    input_ln: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    q_norm: u64,
    k_norm: u64,
    o_proj: u64,
    post_ln: u64,
    gate_proj: u64,
    up_proj: u64,
    down_proj: u64,
    _pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen3ModelDesc {
    embed_tokens: u64,
    final_norm: u64,
    lm_head: u64,
    max_ctx: u32,
    grid_size: u32,
    max_spin: u32,
    dump_logits: u32,
    bf16_round: u32,
    _pad0: u32,
    layers: [Qwen3LayerOffsets; 28],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct Qwen3StepOut {
    out_tok: u32,
    out_max_logit: f32,
    timed_out: u32,
    cmd_status: i32,
    wall_ms: f64,
    gpu_ms: f64,
}

#[repr(C)]
#[derive(Clone)]
struct Qwen3Info {
    device_name: [c_char; 128],
    has_metal4: u32,
    pers_max_tg: u32,
    pers_static_tg_mem: u32,
    certified_gmax: u32,
    default_grid: u32,
}

impl Default for Qwen3Info {
    fn default() -> Self {
        Self {
            device_name: [0; 128],
            has_metal4: 0,
            pers_max_tg: 0,
            pers_static_tg_mem: 0,
            certified_gmax: 0,
            default_grid: 0,
        }
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct Qwen3PhaseProfile {
    embed_ms: f64,
    qkv_ms: f64,
    attn_ms: f64,
    oproj_ms: f64,
    mlp_gu_ms: f64,
    mlp_down_ms: f64,
    lm_head_ms: f64,
    argmax_ms: f64,
}

#[repr(C)]
struct Qwen3W12Ctx {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Qwen3W12ModelDesc {
    embed_tokens: u64,
    final_norm: u64,
    lm_head: u64,
    max_ctx: u32,
    grid_size: u32,
    max_spin: u32,
    bf16_round: u32,
    use_2stage_head: u32,
    _pad0: u32,
    bf16_layers: [Qwen3LayerOffsets; 28],
    w12_layers: [W12LayerOffsets; 28],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct Qwen3W12StepOut {
    out_tok: u32,
    out_max_logit: f32,
    timed_out: u32,
    surv_count: u32,
    cmd_status: i32,
    wall_ms: f64,
    gpu_ms: f64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct Qwen3W12PhaseProfile {
    qkv_ms: f64,
    attn_ms: f64,
    oproj_ms: f64,
    mlp_gu_ms: f64,
    mlp_down_ms: f64,
    head_s1_ms: f64,
    head_s2_ms: f64,
}

extern "C" {
    fn qwen3_init(
        shader_src: *const c_char,
        mmap_ptr: *mut c_void,
        mmap_len: usize,
        desc: *const Qwen3ModelDesc,
        max_ctx: u32,
        out_info: *mut Qwen3Info,
    ) -> *mut Qwen3Ctx;
    fn qwen3_destroy(ctx: *mut Qwen3Ctx);
    fn qwen3_step(
        ctx: *mut Qwen3Ctx,
        tier: u32,
        tok_id: u32,
        pos: u32,
        grid_size: u32,
        dump_logits: u32,
    ) -> Qwen3StepOut;
    fn qwen3_persistent_chain(
        ctx: *mut Qwen3Ctx,
        start_tok: u32,
        start_pos: u32,
        n_steps: u32,
        grid_size: u32,
        out_toks: *mut u32,
    ) -> Qwen3StepOut;
    fn qwen3_profile_phases(
        ctx: *mut Qwen3Ctx,
        pos: u32,
        grid_size: u32,
        iters: u32,
        out_prof: *mut Qwen3PhaseProfile,
    );
    fn qwen3_copy_logits(ctx: *mut Qwen3Ctx, dst: *mut f32, n: u32);

    fn qwen3_w12_init(
        shader_src: *const c_char,
        mmap_ptr: *mut c_void, mmap_len: usize,
        desc: *const Qwen3W12ModelDesc,
        w12_data: *const u32, w12_u32_len: usize,
        patch_rp: *const u32, rp_u32_len: usize,
        patch_entries: *const u32, patch_u32_len: usize,
        head_q4: *const u32, head_q4_u32_len: usize,
        head_scales: *const u16, head_scales_u16_len: usize,
        head_err: *const f32, head_err_f32_len: usize,
        max_ctx: u32,
        out_info: *mut Qwen3Info,
    ) -> *mut Qwen3W12Ctx;
    fn qwen3_w12_destroy(ctx: *mut Qwen3W12Ctx);
    fn qwen3_w12_step(
        ctx: *mut Qwen3W12Ctx,
        tier: u32,
        tok_id: u32,
        pos: u32,
        grid_size: u32,
        use_2stage_head: u32,
    ) -> Qwen3W12StepOut;
    fn qwen3_w12_persistent_chain(
        ctx: *mut Qwen3W12Ctx,
        start_tok: u32,
        start_pos: u32,
        n_steps: u32,
        grid_size: u32,
        use_2stage_head: u32,
        out_toks: *mut u32,
    ) -> Qwen3W12StepOut;
    fn qwen3_w12_m3_chain(
        ctx: *mut Qwen3W12Ctx,
        start_tok: u32,
        start_pos: u32,
        n_steps: u32,
        grid_size: u32,
        out_toks: *mut u32,
    ) -> Qwen3W12StepOut;
    fn qwen3_w12_profile_phases(
        ctx: *mut Qwen3W12Ctx,
        pos: u32,
        grid_size: u32,
        iters: u32,
        out_prof: *mut Qwen3W12PhaseProfile,
    );
}

// Parse simple integer arrays from bench/qwen3_06b_golden.json without external JSON crates
fn extract_u32_array(json: &str, key: &str) -> Vec<u32> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat).expect("key not found in golden json");
    let rest = &json[pos + pat.len()..];
    let lb = rest.find('[').unwrap();
    let rb = rest.find(']').unwrap();
    rest[lb + 1..rb]
        .split(',')
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let bf16_round: u32 = if args.iter().any(|a| a == "--fp32-act") { 0 } else { 1 };

    let model_path = concat!(env!("CARGO_MANIFEST_DIR"), "/models/Qwen3-0.6B/model.safetensors");
    let golden_path = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/qwen3_06b_golden.json");
    let shader_path = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/qwen3.metal");

    let t_load0 = Instant::now();
    let st = MmapSafetensors::open(model_path).expect("failed to open Qwen3-0.6B model.safetensors");
    let off = |name: &str| -> u64 { st.get(name).expect(name).data_start as u64 };

    let mut desc = Qwen3ModelDesc {
        embed_tokens: off("model.embed_tokens.weight"),
        final_norm: off("model.norm.weight"),
        lm_head: off("lm_head.weight"),
        max_ctx: 2048,
        grid_size: 0,
        max_spin: 20_000_000,
        dump_logits: 0,
        bf16_round,
        _pad0: 0,
        layers: [Qwen3LayerOffsets::default(); 28],
    };
    for l in 0..28 {
        desc.layers[l] = Qwen3LayerOffsets {
            input_ln:  off(&format!("model.layers.{}.input_layernorm.weight", l)),
            q_proj:    off(&format!("model.layers.{}.self_attn.q_proj.weight", l)),
            k_proj:    off(&format!("model.layers.{}.self_attn.k_proj.weight", l)),
            v_proj:    off(&format!("model.layers.{}.self_attn.v_proj.weight", l)),
            q_norm:    off(&format!("model.layers.{}.self_attn.q_norm.weight", l)),
            k_norm:    off(&format!("model.layers.{}.self_attn.k_norm.weight", l)),
            o_proj:    off(&format!("model.layers.{}.self_attn.o_proj.weight", l)),
            post_ln:   off(&format!("model.layers.{}.post_attention_layernorm.weight", l)),
            gate_proj: off(&format!("model.layers.{}.mlp.gate_proj.weight", l)),
            up_proj:   off(&format!("model.layers.{}.mlp.up_proj.weight", l)),
            down_proj: off(&format!("model.layers.{}.mlp.down_proj.weight", l)),
            _pad: 0,
        };
    }

    let shader_src = fs::read_to_string(shader_path).expect("failed to read shaders/qwen3.metal");
    let c_src = CString::new(shader_src).unwrap();
    let mut info = Qwen3Info::default();
    let ctx = unsafe {
        qwen3_init(
            c_src.as_ptr(),
            st.ptr as *mut c_void,
            st.mapped_len,
            &desc,
            2048,
            &mut info,
        )
    };
    assert!(!ctx.is_null(), "qwen3_init failed");
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let dev_name = unsafe { CStr::from_ptr(info.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    println!("================================================================================");
    println!("PHASE 1: QWEN3-0.6B (BF16 ZERO-COPY UMA) 3-TIER METAL 4 + PERSISTENT ENGINE");
    println!("================================================================================");
    println!(
        "Device: {} | Metal4={} | Zero-copy mmap={:.2} GiB loaded+certified in {:.1} ms",
        dev_name,
        info.has_metal4,
        st.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
        load_ms
    );
    println!(
        "Persistent PSO: maxTG={} | staticTGMem={} B | Certified G_max={} (default G={}, bf16_round={})",
        info.pers_max_tg, info.pers_static_tg_mem, info.certified_gmax, info.default_grid, bf16_round
    );

    let golden_json = fs::read_to_string(golden_path).expect("failed to read golden json");
    let prompt_ids = extract_u32_array(&golden_json, "prompt_ids");
    let golden_128 = extract_u32_array(&golden_json, "greedy_128");
    println!(
        "Loaded MLX golden oracle: prompt={} toks, greedy={} toks\n",
        prompt_ids.len(),
        golden_128.len()
    );

    let tiers: &[(&str, u32)] = &[
        ("T1a: M3 Single-Enc+Barrier", 0),
        ("T1b: M4 Single-Enc+Barrier", 1),
        ("T2a: Static ICB (1 cmd)",    2),
        ("T2b: GPU-Driven Dyn ICB",    3),
        ("T3 : Persistent Megakernel", 4),
    ];

    // 1. EXACTNESS VERIFICATION vs MLX GOLDEN ORACLE + CROSS-TIER BIT-EXACTNESS!
    if mode == "all" || mode == "check" {
        println!("=== 1. EXACTNESS CERTIFICATION (128 GREEDY TOKENS vs MLX BF16 ORACLE) ===");
        let mut ref_logits = vec![0.0f32; 151936];
        let mut have_ref = false;

        let mut ref_gen: Vec<u32> = Vec::new();
        for &(tname, tid) in tiers {
            // Prefill prompt tokens 0..prompt.len()-1
            let mut last = Qwen3StepOut::default();
            for (pos, &tok) in prompt_ids.iter().enumerate() {
                let dump = if pos + 1 == prompt_ids.len() { 1 } else { 0 };
                last = unsafe { qwen3_step(ctx, tid, tok, pos as u32, info.default_grid, dump) };
                assert_eq!(last.cmd_status, 4, "{} failed status={}", tname, last.cmd_status);
                assert_eq!(last.timed_out, 0, "{} timed out!", tname);
            }

            let mut logits = vec![0.0f32; 151936];
            unsafe { qwen3_copy_logits(ctx, logits.as_mut_ptr(), 151936); }
            let cross_tier_max_diff = if !have_ref {
                ref_logits.copy_from_slice(&logits);
                have_ref = true;
                0.0f32
            } else {
                logits
                    .iter()
                    .zip(ref_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            };

            if tid == 0 {
                let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                println!("  Step-0 top-5 logits (ours): {:?}", &pairs[..5]);
            }

            let mut gen = Vec::with_capacity(128);
            gen.push(last.out_tok);
            let mut cur_tok = last.out_tok;
            for step in 1..128usize {
                let pos = (prompt_ids.len() - 1 + step) as u32;
                let r = unsafe { qwen3_step(ctx, tid, cur_tok, pos, info.default_grid, 0) };
                assert_eq!(r.cmd_status, 4);
                assert_eq!(r.timed_out, 0);
                cur_tok = r.out_tok;
                gen.push(cur_tok);
            }
            if ref_gen.is_empty() {
                ref_gen = gen.clone();
            }
            let cross_tok_diffs = gen.iter().zip(ref_gen.iter()).filter(|(a, b)| a != b).count();
            let mut diffs = 0usize;
            let mut first_diff = None;
            for i in 0..128 {
                if gen[i] != golden_128[i] {
                    diffs += 1;
                    if first_diff.is_none() {
                        first_diff = Some((i, gen[i], golden_128[i]));
                    }
                }
            }
            println!(
                "  {:<28} | mlx_diffs={:>3}/128 {:?} | cross_tok_diffs={}/128 | logit_maxdiff={:.2e}",
                tname, diffs, first_diff, cross_tok_diffs, cross_tier_max_diff
            );
        }

        // Also certify T3-Chain Persistent Pipelined (127 tokens chained on GPU, zero CPU wait!)
        {
            let mut last = Qwen3StepOut::default();
            for (pos, &tok) in prompt_ids.iter().enumerate() {
                last = unsafe { qwen3_step(ctx, 4, tok, pos as u32, info.default_grid, 0) };
                assert_eq!(last.cmd_status, 4);
                assert_eq!(last.timed_out, 0);
            }
            let mut out_127 = vec![0u32; 127];
            let r = unsafe {
                qwen3_persistent_chain(
                    ctx,
                    last.out_tok,
                    prompt_ids.len() as u32,
                    127,
                    info.default_grid,
                    out_127.as_mut_ptr(),
                )
            };
            assert_eq!(r.cmd_status, 4, "T3-Chain failed status={}", r.cmd_status);
            assert_eq!(r.timed_out, 0, "T3-Chain timed out!");
            let mut gen = Vec::with_capacity(128);
            gen.push(last.out_tok);
            gen.extend_from_slice(&out_127);
            let cross_tok_diffs = gen.iter().zip(ref_gen.iter()).filter(|(a, b)| a != b).count();
            let mut diffs = 0usize;
            let mut first_diff = None;
            for i in 0..128 {
                if gen[i] != golden_128[i] {
                    diffs += 1;
                    if first_diff.is_none() {
                        first_diff = Some((i, gen[i], golden_128[i]));
                    }
                }
            }
            println!(
                "  {:<28} | mlx_diffs={:>3}/128 {:?} | cross_tok_diffs={}/128 | GPU={:.1}ms",
                "T3+: Persistent Chain (16/cb)", diffs, first_diff, cross_tok_diffs, r.gpu_ms
            );
        }
        println!();
    }

    // 2. HEAD-TO-HEAD 256-TOKEN DECODE BENCHMARK ACROSS ALL 5 TIERS!
    if mode == "all" || mode == "bench" {
        println!("=== 2. 256-TOKEN DECODE BENCHMARK (G={}, TG=256, 3 WARM RUNS PER TIER) ===", info.default_grid);
        println!(
            "  {:<28} | {:>10} {:>10} | {:>10} {:>10} | {:>8}",
            "Tier", "Wall tok/s", "Wall ms/t", "GPU tok/s", "GPU ms/t", "MBU(%)"
        );
        println!("  {}", "-".repeat(88));

        for &(tname, tid) in tiers {
            // Warmup 16 tokens
            for i in 0..16u32 {
                unsafe { qwen3_step(ctx, tid, 4710, i, info.default_grid, 0); }
            }

            let mut wall_tps_runs = Vec::new();
            let mut gpu_tps_runs = Vec::new();
            for _run in 0..3 {
                // Prefill prompt
                let mut cur_tok = 0u32;
                for (pos, &tok) in prompt_ids.iter().enumerate() {
                    let r = unsafe { qwen3_step(ctx, tid, tok, pos as u32, info.default_grid, 0) };
                    cur_tok = r.out_tok;
                }
                let mut gpu_sum_ms = 0.0;
                let t0 = Instant::now();
                for step in 1..256usize {
                    let pos = (prompt_ids.len() - 1 + step) as u32;
                    let r = unsafe { qwen3_step(ctx, tid, cur_tok, pos, info.default_grid, 0) };
                    assert_eq!(r.timed_out, 0);
                    gpu_sum_ms += r.gpu_ms;
                    cur_tok = r.out_tok;
                }
                let wall_s = t0.elapsed().as_secs_f64();
                wall_tps_runs.push(255.0 / wall_s);
                gpu_tps_runs.push(255.0 / (gpu_sum_ms * 1e-3));
            }
            wall_tps_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            gpu_tps_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let wtps = wall_tps_runs[1];
            let gtps = gpu_tps_runs[1];
            // 1.192 GB exact BF16 weight traffic per token / 400 GB/s nominal M2 Max peak
            let mbu = (gtps * 1.192 / 400.0) * 100.0;
            println!(
                "  {:<28} | {:>10.2} {:>9.2}ms | {:>10.2} {:>9.2}ms | {:>6.1}%",
                tname,
                wtps,
                1000.0 / wtps,
                gtps,
                1000.0 / gtps,
                mbu
            );
        }

        // Also benchmark T3+ Chained Persistent (pipelined 16-tok CBs, zero CPU wait, preemption-safe!)
        {
            let mut dummy = vec![0u32; 16];
            unsafe { qwen3_persistent_chain(ctx, 4710, 0, 16, info.default_grid, dummy.as_mut_ptr()); }
            let mut wall_tps_runs = Vec::new();
            let mut gpu_tps_runs = Vec::new();
            let mut out_255 = vec![0u32; 255];
            for _run in 0..3 {
                let mut cur_tok = 0u32;
                for (pos, &tok) in prompt_ids.iter().enumerate() {
                    let r = unsafe { qwen3_step(ctx, 4, tok, pos as u32, info.default_grid, 0) };
                    cur_tok = r.out_tok;
                }
                let t0 = Instant::now();
                let r = unsafe {
                    qwen3_persistent_chain(
                        ctx,
                        cur_tok,
                        prompt_ids.len() as u32,
                        255,
                        info.default_grid,
                        out_255.as_mut_ptr(),
                    )
                };
                assert_eq!(r.cmd_status, 4);
                assert_eq!(r.timed_out, 0, "T3-Chain bench timed out!");
                let wall_s = t0.elapsed().as_secs_f64();
                wall_tps_runs.push(255.0 / wall_s);
                gpu_tps_runs.push(255.0 / (r.gpu_ms * 1e-3));
            }
            wall_tps_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            gpu_tps_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let wtps = wall_tps_runs[1];
            let gtps = gpu_tps_runs[1];
            let mbu = (gtps * 1.192 / 400.0) * 100.0;
            println!(
                "  {:<28} | {:>10.2} {:>9.2}ms | {:>10.2} {:>9.2}ms | {:>6.1}%",
                "T3+: Persistent Chain (16/cb)",
                wtps,
                1000.0 / wtps,
                gtps,
                1000.0 / gtps,
                mbu
            );
        }
        println!();

        // 3. GRID SIZE SWEEP ON TIER 3 PERSISTENT (to inspect register-pressure / MLP sensitivity!)
        println!("=== 3. PERSISTENT MEGAKERNEL GRID-SIZE SWEEP (G <= G_max={}) ===", info.certified_gmax);
        let gs = [30u32, 60, 78, 90, 100, 104, 108, 112, info.certified_gmax];
        let mut seen = Vec::new();
        for &g in &gs {
            if g > info.certified_gmax || g == 0 || seen.contains(&g) { continue; }
            seen.push(g);
            let mut out_128 = vec![0u32; 128];
            let mut w_dummy = vec![0u32; 8];
            let w = unsafe { qwen3_persistent_chain(ctx, 4710, 0, 8, g, w_dummy.as_mut_ptr()) };
            if w.timed_out != 0 || w.cmd_status != 4 {
                println!("  G={:>3} | TIMEOUT during warmup (near occupancy cliff!)", g);
                continue;
            }
            let t0 = Instant::now();
            let r = unsafe { qwen3_persistent_chain(ctx, 4710, 0, 128, g, out_128.as_mut_ptr()) };
            let wall_s = t0.elapsed().as_secs_f64();
            if r.timed_out != 0 || r.cmd_status != 4 {
                println!("  G={:>3} | TIMEOUT/ERR (status={}, timed_out={})", g, r.cmd_status, r.timed_out);
                continue;
            }
            let wtps = 128.0 / wall_s;
            let gtps = 128.0 / (r.gpu_ms * 1e-3);
            let mbu = (gtps * 1.192 / 400.0) * 100.0;
            println!(
                "  G={:>3} | Wall={:>6.2} tok/s ({:.2}ms) | GPU={:>6.2} tok/s ({:.2}ms) | MBU={:>5.1}%",
                g, wtps, 1000.0 / wtps, gtps, 1000.0 / gtps, mbu
            );
        }
    }

    // 4. PER-PHASE GPU BANDWIDTH PROFILE (each stage timed over all 28 layers cold from DRAM!)
    if mode == "all" || mode == "profile" {
        println!("\n=== 4. PER-PHASE GPU TIME & ACHIEVED BANDWIDTH PROFILE (pos=128) ===");
        for &g in &[info.default_grid, 128u32, 240u32] {
            let mut p = Qwen3PhaseProfile::default();
            unsafe { qwen3_profile_phases(ctx, 128, g, 10, &mut p); }
            let sum = p.embed_ms + p.qkv_ms + p.attn_ms + p.oproj_ms + p.mlp_gu_ms + p.mlp_down_ms + p.lm_head_ms + p.argmax_ms;
            // Exact BF16 weight bytes per phase across 28 layers:
            // qkv:      28 * 4096 * 1024 * 2 = 234.88 MB
            // oproj:    28 * 1024 * 2048 * 2 = 117.44 MB
            // mlp_gu:   28 * 6144 * 1024 * 2 = 352.32 MB
            // mlp_down: 28 * 1024 * 3072 * 2 = 176.16 MB
            // lm_head:  151936 * 1024 * 2    = 311.16 MB
            println!("  --- Grid G={} (sum={:.3} ms -> {:.1} tok/s) ---", g, sum, 1000.0 / sum);
            println!("    qkv      (28L, 234.9 MB): {:>6.3} ms | {:>6.1} GB/s", p.qkv_ms,      234.881 / p.qkv_ms);
            println!("    attn     (28L, pos=128 ): {:>6.3} ms | {:>6.1} us/L", p.attn_ms,     p.attn_ms * 1000.0 / 28.0);
            println!("    oproj    (28L, 117.4 MB): {:>6.3} ms | {:>6.1} GB/s", p.oproj_ms,    117.441 / p.oproj_ms);
            println!("    mlp_gu   (28L, 352.3 MB): {:>6.3} ms | {:>6.1} GB/s", p.mlp_gu_ms,   352.322 / p.mlp_gu_ms);
            println!("    mlp_down (28L, 176.2 MB): {:>6.3} ms | {:>6.1} GB/s", p.mlp_down_ms, 176.161 / p.mlp_down_ms);
            println!("    lm_head  (1x , 311.2 MB): {:>6.3} ms | {:>6.1} GB/s", p.lm_head_ms,  311.165 / p.lm_head_ms);
            println!("    embed+argmax            : {:>6.3} ms", p.embed_ms + p.argmax_ms);
        }
    }

    // 5. BIT-EXACT LOSSLESS W12 BODY + CERTIFIED 2-STAGE EXACT LM HEAD!
    if mode == "all" || mode == "w12" || mode == "w12prof" || mode == "w12fast" || mode == "w12check" {
        println!("\n================================================================================");
        println!("PHASE 1B: LOSSLESS W12 BODY (660.6 MB) + CERTIFIED 2-STAGE EXACT HEAD (88.1 MB)");
        println!("================================================================================");

        // First record exact 128-tok BF16 reference sequence (skip when profiling/fast bench!)
        let mut bf16_ref_128 = Vec::with_capacity(128);
        if mode != "w12prof" && mode != "w12fast" {
            let mut last = Qwen3StepOut::default();
            for (pos, &tok) in prompt_ids.iter().enumerate() {
                last = unsafe { qwen3_step(ctx, 4, tok, pos as u32, info.default_grid, 0) };
                assert_eq!(last.cmd_status, 4);
            }
            bf16_ref_128.push(last.out_tok);
            let mut out_127 = vec![0u32; 127];
            let r = unsafe {
                qwen3_persistent_chain(ctx, last.out_tok, prompt_ids.len() as u32, 127, info.default_grid, out_127.as_mut_ptr())
            };
            assert_eq!(r.cmd_status, 4);
            bf16_ref_128.extend_from_slice(&out_127);
        }

        let packed = build_w12_and_head(&st, true);
        println!(
            "W12+Head packed+verified in {:.1} ms | body={}M weights | bit_diffs={}/{} | outliers={} ({:.4}%, {:.1} KB)",
            packed.pack_ms,
            packed.total_body_weights / 1_000_000,
            packed.verified_bit_diffs,
            packed.total_body_weights,
            packed.total_outliers,
            (packed.total_outliers as f64) * 100.0 / (packed.total_body_weights as f64),
            (packed.patch_entries.len() * 4) as f64 / 1024.0
        );
        assert_eq!(packed.verified_bit_diffs, 0, "W12 bit-exact verification failed!");
        println!(
            "Footprint: W12 body={:.1} MB (vs 880.8 MB BF16, -25.0%) | 2-Stage Head sketch={:.1} MB (vs 311.2 MB BF16, -71.7%)",
            (packed.w12_data.len() * 4) as f64 / 1e6,
            (packed.head_q4.len() * 4 + packed.head_scales.len() * 2 + packed.head_err.len() * 4) as f64 / 1e6
        );

        let w12_shader_path = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/qwen3_w12.metal");
        let w12_src = fs::read_to_string(w12_shader_path).expect("failed to read shaders/qwen3_w12.metal");
        let c_w12_src = CString::new(w12_src).unwrap();
        let w12_desc = Qwen3W12ModelDesc {
            embed_tokens: desc.embed_tokens,
            final_norm: desc.final_norm,
            lm_head: desc.lm_head,
            max_ctx: 2048,
            grid_size: 0,
            max_spin: 20_000_000,
            bf16_round,
            use_2stage_head: 1,
            _pad0: 0,
            bf16_layers: desc.layers,
            w12_layers: packed.layer_offs,
        };
        let mut w12_info = Qwen3Info::default();
        let wctx = unsafe {
            qwen3_w12_init(
                c_w12_src.as_ptr(),
                st.ptr as *mut c_void, st.mapped_len,
                &w12_desc,
                packed.w12_data.as_ptr(), packed.w12_data.len(),
                packed.patch_row_ptr.as_ptr(), packed.patch_row_ptr.len(),
                packed.patch_entries.as_ptr(), packed.patch_entries.len(),
                packed.head_q4.as_ptr(), packed.head_q4.len(),
                packed.head_scales.as_ptr(), packed.head_scales.len(),
                packed.head_err.as_ptr(), packed.head_err.len(),
                2048,
                &mut w12_info,
            )
        };
        assert!(!wctx.is_null(), "qwen3_w12_init failed");
        println!(
            "W12 Persistent PSO: maxTG={} | staticTGMem={} B | Certified G_max={} (default G={})\n",
            w12_info.pers_max_tg, w12_info.pers_static_tg_mem, w12_info.certified_gmax, w12_info.default_grid
        );

        if mode == "w12prof" {
            for &g in &[48u32, 100, 128, 240] {
                println!("\n=== 5D. W12 + 2-STAGE HEAD PER-PHASE PROFILE (pos=128, G={}) ===", g);
                let mut wp = Qwen3W12PhaseProfile::default();
                unsafe { qwen3_w12_profile_phases(wctx, 128, g, 10, &mut wp); }
                let wsum = wp.qkv_ms + wp.attn_ms + wp.oproj_ms + wp.mlp_gu_ms + wp.mlp_down_ms + wp.head_s1_ms + wp.head_s2_ms;
                println!("  Sum = {:.3} ms ({:.1} tok/s | Eff BF16 = {:.1} GB/s):", wsum, 1000.0 / wsum, (1000.0 / wsum) * 1.192);
                println!("    w12_qkv      (176.2 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.qkv_ms, 176.16 / wp.qkv_ms, 234.88 / wp.qkv_ms);
                println!("    attn         (pos=128 ): {:>6.3} ms | {:>6.1} us/L", wp.attn_ms, wp.attn_ms * 1000.0 / 28.0);
                println!("    w12_oproj    ( 88.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.oproj_ms, 88.08 / wp.oproj_ms, 117.44 / wp.oproj_ms);
                println!("    w12_mlp_gu   (264.2 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.mlp_gu_ms, 264.24 / wp.mlp_gu_ms, 352.32 / wp.mlp_gu_ms);
                println!("    w12_mlp_down (132.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.mlp_down_ms, 132.12 / wp.mlp_down_ms, 176.16 / wp.mlp_down_ms);
                println!("    head_s1_int4 ( 88.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.head_s1_ms, 88.12 / wp.head_s1_ms, 311.16 / wp.head_s1_ms);
                println!("    head_s2_ver  (exact   ): {:>6.3} ms", wp.head_s2_ms);
            }
            unsafe { qwen3_w12_destroy(wctx); qwen3_destroy(ctx); }
            return;
        }

        if mode == "w12fast" {
            println!("=== 5B-FAST. LOCKED-CLOCK 256-TOKEN BENCHMARK (3 WARM RUNS PER CONFIG) ===");
            println!(
                "  {:<32} | {:>10} {:>10} | {:>10} {:>10} | {:>10}",
                "Configuration", "Wall tok/s", "Wall ms/t", "GPU tok/s", "GPU ms/t", "Eff BF16 GB/s"
            );
            println!("  {}", "-".repeat(94));
            let fast_cfgs: &[(&str, u32, u32, u32, u32)] = &[
                ("W12 + 2-Stage    (T1a M3 Chain)", 0, 1, 2, 240),
                ("W12 + 2-Stage    (T3-Hyb Chain)", 4, 1, 1, w12_info.default_grid),
                ("W12 + BF16 Head  (T3-Hyb Chain)", 4, 0, 1, w12_info.default_grid),
                ("W12 + 2-Stage    (T1a M3 1-tok)", 0, 1, 0, 240),
                ("W12 + 2-Stage    (T3-Hyb 1-tok)", 4, 1, 0, w12_info.default_grid),
                ("W12 + 2-Stage    (T1b M4 1-tok)", 1, 1, 0, 240),
            ];
            for &(cname, tid, u2s, mkind, g_use) in fast_cfgs {
                for i in 0..8u32 {
                    unsafe { qwen3_w12_step(wctx, tid, 4710, i, g_use, u2s); }
                }
                let mut wtps_v = Vec::new();
                let mut gtps_v = Vec::new();
                let mut out_255 = vec![0u32; 255];
                for _run in 0..3 {
                    let mut cur_tok = 0u32;
                    for (pos, &tok) in prompt_ids.iter().enumerate() {
                        let r = unsafe { qwen3_w12_step(wctx, tid, tok, pos as u32, g_use, u2s) };
                        cur_tok = r.out_tok;
                    }
                    if mkind == 1 {
                        let t0 = Instant::now();
                        let r = unsafe { qwen3_w12_persistent_chain(wctx, cur_tok, prompt_ids.len() as u32, 255, g_use, u2s, out_255.as_mut_ptr()) };
                        assert_eq!(r.cmd_status, 4);
                        assert_eq!(r.timed_out, 0);
                        wtps_v.push(255.0 / t0.elapsed().as_secs_f64());
                        gtps_v.push(255.0 / (r.gpu_ms * 1e-3));
                    } else if mkind == 2 {
                        let t0 = Instant::now();
                        let r = unsafe { qwen3_w12_m3_chain(wctx, cur_tok, prompt_ids.len() as u32, 255, g_use, out_255.as_mut_ptr()) };
                        assert_eq!(r.cmd_status, 4);
                        wtps_v.push(255.0 / t0.elapsed().as_secs_f64());
                        gtps_v.push(255.0 / (r.gpu_ms * 1e-3));
                    } else {
                        let mut gsum = 0.0;
                        let t0 = Instant::now();
                        for step in 1..256usize {
                            let pos = (prompt_ids.len() - 1 + step) as u32;
                            let r = unsafe { qwen3_w12_step(wctx, tid, cur_tok, pos, g_use, u2s) };
                            assert_eq!(r.cmd_status, 4);
                            assert_eq!(r.timed_out, 0);
                            gsum += r.gpu_ms;
                            cur_tok = r.out_tok;
                        }
                        wtps_v.push(255.0 / t0.elapsed().as_secs_f64());
                        gtps_v.push(255.0 / (gsum * 1e-3));
                    }
                }
                wtps_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                gtps_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let wt = wtps_v[1];
                let gt = gtps_v[1];
                println!(
                    "  {:<32} | {:>10.2} {:>9.2}ms | {:>10.2} {:>9.2}ms | {:>9.1} GB/s",
                    cname, wt, 1000.0 / wt, gt, 1000.0 / gt, gt * 1.192
                );
            }
            unsafe { qwen3_w12_destroy(wctx); qwen3_destroy(ctx); }
            return;
        }

        // 5A. EXACTNESS CERTIFICATION (128 GREEDY TOKENS: 2-STAGE HEAD vs FULL BF16 HEAD!)
        println!("=== 5A. W12 + 2-STAGE HEAD EXACTNESS CERTIFICATION (128 GREEDY TOKENS) ===");
        let configs: &[(&str, u32, u32)] = &[
            ("W12 + Full BF16 Head (T3)",    4, 0),
            ("W12 + 2-Stage Head (T1a M3)",  0, 1),
            ("W12 + 2-Stage Head (T1b M4)",  1, 1),
            ("W12 + 2-Stage Head (T3 Pers)", 4, 1),
        ];
        let mut w12_bf16h_ref: Vec<u32> = Vec::new();
        for &(cname, tid, u2s) in configs {
            let mut last = Qwen3W12StepOut::default();
            for (pos, &tok) in prompt_ids.iter().enumerate() {
                last = unsafe { qwen3_w12_step(wctx, tid, tok, pos as u32, w12_info.default_grid, u2s) };
                assert_eq!(last.cmd_status, 4);
                assert_eq!(last.timed_out, 0);
            }
            let mut gen = Vec::with_capacity(128);
            gen.push(last.out_tok);
            let mut cur_tok = last.out_tok;
            let mut surv_sum = last.surv_count as u64;
            let mut surv_max = last.surv_count;
            for step in 1..128usize {
                let pos = (prompt_ids.len() - 1 + step) as u32;
                let r = unsafe { qwen3_w12_step(wctx, tid, cur_tok, pos, w12_info.default_grid, u2s) };
                assert_eq!(r.cmd_status, 4);
                assert_eq!(r.timed_out, 0);
                cur_tok = r.out_tok;
                surv_sum += r.surv_count as u64;
                if r.surv_count > surv_max { surv_max = r.surv_count; }
                gen.push(cur_tok);
            }
            if w12_bf16h_ref.is_empty() {
                w12_bf16h_ref = gen.clone();
            }
            let head_diffs = gen.iter().zip(w12_bf16h_ref.iter()).filter(|(a, b)| a != b).count();
            let bf16_diffs = gen.iter().zip(bf16_ref_128.iter()).filter(|(a, b)| a != b).count();
            println!(
                "  {:<30} | head_exact_diffs={}/128 | vs_bf16_order={:>3}/128 | avg_surv={:>5.1} (max={:>5}, {:.3}%)",
                cname, head_diffs, bf16_diffs, surv_sum as f64 / 128.0, surv_max,
                (surv_sum as f64 / 128.0) * 100.0 / 151936.0
            );
            assert_eq!(head_diffs, 0, "Certified 2-Stage Head MUST be 0/128 vs Full BF16 Head!");
        }
        // Also certify pipelined T1a M3 Chain (G=240) and T3-Hybrid Chain (G=default) 0/128!
        for &(cname, is_m3, g_use) in &[
            ("W12 + 2-Stage (T1a M3 Chain)",  true,  240u32),
            ("W12 + 2-Stage (T3-Hyb Chain)",  false, w12_info.default_grid),
        ] {
            let mut last = Qwen3W12StepOut::default();
            for (pos, &tok) in prompt_ids.iter().enumerate() {
                last = unsafe { qwen3_w12_step(wctx, if is_m3 { 0 } else { 4 }, tok, pos as u32, g_use, 1) };
                assert_eq!(last.cmd_status, 4);
                assert_eq!(last.timed_out, 0);
            }
            let mut out_127 = vec![0u32; 127];
            let r = unsafe {
                if is_m3 {
                    qwen3_w12_m3_chain(wctx, last.out_tok, prompt_ids.len() as u32, 127, g_use, out_127.as_mut_ptr())
                } else {
                    qwen3_w12_persistent_chain(wctx, last.out_tok, prompt_ids.len() as u32, 127, g_use, 1, out_127.as_mut_ptr())
                }
            };
            assert_eq!(r.cmd_status, 4);
            assert_eq!(r.timed_out, 0);
            let mut gen = Vec::with_capacity(128);
            gen.push(last.out_tok);
            gen.extend_from_slice(&out_127);
            let head_diffs = gen.iter().zip(w12_bf16h_ref.iter()).filter(|(a, b)| a != b).count();
            println!(
                "  {:<30} | head_exact_diffs={}/128 | 127-tok GPU={:.1}ms ({:.1} tok/s)",
                cname, head_diffs, r.gpu_ms, 127.0 / (r.gpu_ms * 1e-3)
            );
            assert_eq!(head_diffs, 0, "{} MUST be 0/128 vs Full BF16 Head!", cname);
        }
        if mode == "w12check" {
            unsafe { qwen3_w12_destroy(wctx); qwen3_destroy(ctx); }
            return;
        }

        // 5B. 256-TOKEN SPEED BENCHMARK (W12 + 2-STAGE EXACT HEAD ACROSS TIERS + ABLATION!)
        println!("\n=== 5B. W12 + CERTIFIED 2-STAGE HEAD 256-TOKEN BENCHMARK (G={}, 3 WARM RUNS) ===", w12_info.default_grid);
        println!(
            "  {:<32} | {:>10} {:>10} | {:>10} {:>10} | {:>10}",
            "Configuration", "Wall tok/s", "Wall ms/t", "GPU tok/s", "GPU ms/t", "Eff BF16 GB/s"
        );
        println!("  {}", "-".repeat(94));

        // Also benchmark optimal-grid Tier 1a/1b (G=240) + M3-Chain vs T3-Hybrid Chain!
        // mode_kind: 0=step, 1=t3_chain, 2=m3_chain
        let bench_cfgs: &[(&str, u32, u32, u32, u32)] = &[
            ("W12 + BF16 Head  (T3-Hyb Chain)", 4, 0, 1, w12_info.default_grid),
            ("W12 + 2-Stage    (T1a M3 G=240)", 0, 1, 0, 240),
            ("W12 + 2-Stage    (T1b M4 G=240)", 1, 1, 0, 240),
            ("W12 + 2-Stage    (T1a M3 Chain)", 0, 1, 2, 240),
            ("W12 + 2-Stage    (T3-Hyb 1-tok)", 4, 1, 0, w12_info.default_grid),
            ("W12 + 2-Stage    (T3-Hyb Chain)", 4, 1, 1, w12_info.default_grid),
        ];
        for &(cname, tid, u2s, mkind, g_use) in bench_cfgs {
            // Brief 400ms thermal breather between configs so M2 Max stays locked at peak clocks!
            std::thread::sleep(std::time::Duration::from_millis(400));
            for i in 0..8u32 {
                unsafe { qwen3_w12_step(wctx, tid, 4710, i, g_use, u2s); }
            }
            let mut wtps_v = Vec::new();
            let mut gtps_v = Vec::new();
            let mut out_255 = vec![0u32; 255];
            let mut any_fail = false;
            for run in 0..3 {
                let mut cur_tok = 0u32;
                for (pos, &tok) in prompt_ids.iter().enumerate() {
                    let r = unsafe { qwen3_w12_step(wctx, tid, tok, pos as u32, g_use, u2s) };
                    if r.timed_out != 0 || r.cmd_status != 4 {
                        eprintln!("  [diag] {} prefill run={} pos={} status={} to={} gpu_ms={:.2}",
                                  cname, run, pos, r.cmd_status, r.timed_out, r.gpu_ms);
                        any_fail = true;
                        break;
                    }
                    cur_tok = r.out_tok;
                }
                if any_fail { break; }
                if mkind == 1 {
                    let t0 = Instant::now();
                    let r = unsafe {
                        qwen3_w12_persistent_chain(
                            wctx, cur_tok, prompt_ids.len() as u32, 255,
                            g_use, u2s, out_255.as_mut_ptr()
                        )
                    };
                    if r.cmd_status != 4 || r.timed_out != 0 {
                        eprintln!("  [diag] {} run={} status={} to={} gpu_ms={:.2}",
                                  cname, run, r.cmd_status, r.timed_out, r.gpu_ms);
                        any_fail = true;
                        break;
                    }
                    let ws = t0.elapsed().as_secs_f64();
                    wtps_v.push(255.0 / ws);
                    gtps_v.push(255.0 / (r.gpu_ms * 1e-3));
                } else if mkind == 2 {
                    let t0 = Instant::now();
                    let r = unsafe {
                        qwen3_w12_m3_chain(
                            wctx, cur_tok, prompt_ids.len() as u32, 255,
                            g_use, out_255.as_mut_ptr()
                        )
                    };
                    if r.cmd_status != 4 || r.timed_out != 0 {
                        eprintln!("  [diag] {} run={} status={} to={} gpu_ms={:.2}",
                                  cname, run, r.cmd_status, r.timed_out, r.gpu_ms);
                        any_fail = true;
                        break;
                    }
                    let ws = t0.elapsed().as_secs_f64();
                    wtps_v.push(255.0 / ws);
                    gtps_v.push(255.0 / (r.gpu_ms * 1e-3));
                } else {
                    let mut gsum = 0.0;
                    let t0 = Instant::now();
                    for step in 1..256usize {
                        let pos = (prompt_ids.len() - 1 + step) as u32;
                        let r = unsafe { qwen3_w12_step(wctx, tid, cur_tok, pos, g_use, u2s) };
                        if r.cmd_status != 4 || r.timed_out != 0 {
                            eprintln!("  [diag] {} run={} step={} pos={} tok={} status={} to={} gpu_ms={:.2}",
                                      cname, run, step, pos, cur_tok, r.cmd_status, r.timed_out, r.gpu_ms);
                            any_fail = true;
                            break;
                        }
                        gsum += r.gpu_ms;
                        cur_tok = r.out_tok;
                    }
                    if any_fail { break; }
                    let ws = t0.elapsed().as_secs_f64();
                    wtps_v.push(255.0 / ws);
                    gtps_v.push(255.0 / (gsum * 1e-3));
                }
            }
            if any_fail || wtps_v.len() < 3 {
                println!("  {:<32} | FAILED/TIMEOUT (see diag above)", cname);
                continue;
            }
            wtps_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            gtps_v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let wt = wtps_v[1];
            let gt = gtps_v[1];
            println!(
                "  {:<32} | {:>10.2} {:>9.2}ms | {:>10.2} {:>9.2}ms | {:>9.1} GB/s",
                cname, wt, 1000.0 / wt, gt, 1000.0 / gt, gt * 1.192
            );
        }

        // 5C. W12 GRID SWEEP + PER-PHASE PROFILER
        println!("\n=== 5C. W12 + 2-STAGE HEAD GRID-SIZE SWEEP (G <= G_max={}) ===", w12_info.certified_gmax);
        let wgs = [60u32, 78, 90, 100, 108, 112, 116, 128, w12_info.certified_gmax];
        let mut wseen = Vec::new();
        for &g in &wgs {
            if g > w12_info.certified_gmax || g == 0 || wseen.contains(&g) { continue; }
            wseen.push(g);
            let mut out_128 = vec![0u32; 128];
            let mut w_dum = vec![0u32; 8];
            let w = unsafe { qwen3_w12_persistent_chain(wctx, 4710, 0, 8, g, 1, w_dum.as_mut_ptr()) };
            if w.timed_out != 0 || w.cmd_status != 4 {
                println!("  G={:>3} | TIMEOUT during warmup", g);
                continue;
            }
            let t0 = Instant::now();
            let r = unsafe { qwen3_w12_persistent_chain(wctx, 4710, 0, 128, g, 1, out_128.as_mut_ptr()) };
            let ws = t0.elapsed().as_secs_f64();
            if r.timed_out != 0 || r.cmd_status != 4 {
                println!("  G={:>3} | TIMEOUT/ERR (status={}, to={})", g, r.cmd_status, r.timed_out);
                continue;
            }
            let wt = 128.0 / ws;
            let gt = 128.0 / (r.gpu_ms * 1e-3);
            println!(
                "  G={:>3} | Wall={:>6.2} tok/s ({:.2}ms) | GPU={:>6.2} tok/s ({:.2}ms) | EffBF16={:>5.1} GB/s",
                g, wt, 1000.0 / wt, gt, 1000.0 / gt, gt * 1.192
            );
        }

        println!("\n=== 5D. W12 + 2-STAGE HEAD PER-PHASE PROFILE (pos=128, G={}) ===", w12_info.default_grid);
        let mut wp = Qwen3W12PhaseProfile::default();
        unsafe { qwen3_w12_profile_phases(wctx, 128, w12_info.default_grid, 10, &mut wp); }
        let wsum = wp.qkv_ms + wp.attn_ms + wp.oproj_ms + wp.mlp_gu_ms + wp.mlp_down_ms + wp.head_s1_ms + wp.head_s2_ms;
        println!("  Sum = {:.3} ms ({:.1} tok/s):", wsum, 1000.0 / wsum);
        println!("    w12_qkv      (176.2 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.qkv_ms, 176.16 / wp.qkv_ms, 234.88 / wp.qkv_ms);
        println!("    attn         (pos=128 ): {:>6.3} ms | {:>6.1} us/L", wp.attn_ms, wp.attn_ms * 1000.0 / 28.0);
        println!("    w12_oproj    ( 88.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.oproj_ms, 88.08 / wp.oproj_ms, 117.44 / wp.oproj_ms);
        println!("    w12_mlp_gu   (264.2 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.mlp_gu_ms, 264.24 / wp.mlp_gu_ms, 352.32 / wp.mlp_gu_ms);
        println!("    w12_mlp_down (132.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.mlp_down_ms, 132.12 / wp.mlp_down_ms, 176.16 / wp.mlp_down_ms);
        println!("    head_s1_int4 ( 88.1 MB): {:>6.3} ms | {:>6.1} GB/s (eff {:>5.1} BF16 GB/s)", wp.head_s1_ms, 88.12 / wp.head_s1_ms, 311.16 / wp.head_s1_ms);
        println!("    head_s2_ver  (exact   ): {:>6.3} ms", wp.head_s2_ms);

        unsafe { qwen3_w12_destroy(wctx); }
    }

    unsafe { qwen3_destroy(ctx); }
}
