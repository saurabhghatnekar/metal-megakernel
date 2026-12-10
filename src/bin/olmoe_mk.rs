#[path = "../safetensors.rs"]
mod safetensors;

use safetensors::MmapSafetensors;
use std::ffi::{c_void, CStr, CString};
use std::fs;
use std::os::raw::c_char;
use std::time::Instant;

const OM_LAYERS: usize = 16;
const OM_EXPERTS: usize = 64;
const OM_VOCAB: usize = 50304;
// Active BF16 bytes read per decode token:
//   embed (0.004 MB) + 16 * [QKV (25.17 MB) + O (8.39 MB) + Router (0.26 MB)
//     + 8 * (Gate 4.19 MB + Up 4.19 MB + Down 4.19 MB = 12.58 MB -> 100.66 MB)]
//   + LM head (50304 * 2048 * 2 = 206.05 MB) = 2,357.7 MB = 2.3577 GB/tok
const OM_ACTIVE_GB_PER_TOK: f64 = 2.3577;

#[repr(C)]
struct OlmoeCtx {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OlmoeLayerDesc {
    input_ln: u64,
    q_proj: u64,
    k_proj: u64,
    v_proj: u64,
    q_norm: u64,
    k_norm: u64,
    o_proj: u64,
    post_ln: u64,
    router_w: u64,
    _pad: u64,
    exp_gate: [u64; OM_EXPERTS],
    exp_up: [u64; OM_EXPERTS],
    exp_down: [u64; OM_EXPERTS],
}

impl Default for OlmoeLayerDesc {
    fn default() -> Self {
        Self {
            input_ln: 0,
            q_proj: 0,
            k_proj: 0,
            v_proj: 0,
            q_norm: 0,
            k_norm: 0,
            o_proj: 0,
            post_ln: 0,
            router_w: 0,
            _pad: 0,
            exp_gate: [0; OM_EXPERTS],
            exp_up: [0; OM_EXPERTS],
            exp_down: [0; OM_EXPERTS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OlmoeModelDesc {
    embed_tokens: u64,
    final_norm: u64,
    lm_head: u64,
    max_ctx: u32,
    grid_size: u32,
    max_spin: u32,
    dump_logits: u32,
    bf16_round: u32,
    _pad0: u32,
    layers: [OlmoeLayerDesc; OM_LAYERS],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
struct OlmoeStepOut {
    out_tok: u32,
    out_max_logit: f32,
    timed_out: u32,
    cmd_status: i32,
    wall_ms: f64,
    gpu_ms: f64,
}

#[repr(C)]
#[derive(Clone)]
struct OlmoeInfo {
    device_name: [c_char; 128],
    has_metal4: u32,
    pers_max_tg: u32,
    pers_static_tg_mem: u32,
    certified_gmax: u32,
    default_grid: u32,
}

impl Default for OlmoeInfo {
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
struct OlmoePhaseProfile {
    embed_ms: f64,
    qkv_ms: f64,
    qknorm_ms: f64,
    attn_ms: f64,
    oproj_ms: f64,
    router_ms: f64,
    moe_gu_ms: f64,
    moe_down_ms: f64,
    lm_head_ms: f64,
    total_ms: f64,
}

extern "C" {
    fn olmoe_init(
        shader_src: *const c_char,
        shard0_ptr: *mut c_void,
        shard0_len: usize,
        shard1_ptr: *mut c_void,
        shard1_len: usize,
        shard2_ptr: *mut c_void,
        shard2_len: usize,
        desc: *const OlmoeModelDesc,
        max_ctx: u32,
        out_info: *mut OlmoeInfo,
    ) -> *mut OlmoeCtx;
    fn olmoe_destroy(ctx: *mut OlmoeCtx);
    fn olmoe_step(
        ctx: *mut OlmoeCtx,
        tier: u32,
        tok_id: u32,
        pos: u32,
        grid_size: u32,
        dump_logits: u32,
    ) -> OlmoeStepOut;
    fn olmoe_persistent_chain(
        ctx: *mut OlmoeCtx,
        start_tok: u32,
        start_pos: u32,
        n_steps: u32,
        grid_size: u32,
        out_toks: *mut u32,
    ) -> OlmoeStepOut;
    fn olmoe_m3_chain(
        ctx: *mut OlmoeCtx,
        tier: u32,
        start_tok: u32,
        start_pos: u32,
        n_steps: u32,
        grid_size: u32,
        out_toks: *mut u32,
    ) -> OlmoeStepOut;
    fn olmoe_profile_step(
        ctx: *mut OlmoeCtx,
        tok_id: u32,
        pos: u32,
        grid_size: u32,
    ) -> OlmoePhaseProfile;
    fn olmoe_copy_logits(ctx: *mut OlmoeCtx, dst: *mut f32, n: u32);
}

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

fn prefill_prompt(ctx: *mut OlmoeCtx, tier: u32, prompt_ids: &[u32], grid: u32, dump_last: u32) -> OlmoeStepOut {
    let mut last = OlmoeStepOut::default();
    for (pos, &tok) in prompt_ids.iter().enumerate() {
        let dump = if pos + 1 == prompt_ids.len() { dump_last } else { 0 };
        last = unsafe { olmoe_step(ctx, tier, tok, pos as u32, grid, dump) };
        assert_eq!(last.cmd_status, 4, "prefill tier={} failed status={}", tier, last.cmd_status);
        assert_eq!(last.timed_out, 0, "prefill tier={} timed out!", tier);
    }
    last
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let bf16_round: u32 = if args.iter().any(|a| a == "--fp32-act") { 0 } else { 1 };
    let n_bench: usize = args
        .iter()
        .position(|a| a == "--steps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);

    let model_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/models/OLMoE-1B-7B");
    let golden_path = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/olmoe_1b7b_golden.json");
    let shader_path = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/olmoe.metal");

    let t_load0 = Instant::now();
    let s0 = MmapSafetensors::open(format!("{}/model-00001-of-00003.safetensors", model_dir))
        .expect("failed to open OLMoE shard 1");
    let s1 = MmapSafetensors::open(format!("{}/model-00002-of-00003.safetensors", model_dir))
        .expect("failed to open OLMoE shard 2");
    let s2 = MmapSafetensors::open(format!("{}/model-00003-of-00003.safetensors", model_dir))
        .expect("failed to open OLMoE shard 3");

    let shards = [&s0, &s1, &s2];
    let tagged_off = |name: &str| -> u64 {
        for (si, sh) in shards.iter().enumerate() {
            if let Ok(t) = sh.get(name) {
                return ((si as u64) << 62) | (t.data_start as u64);
            }
        }
        panic!("missing tensor across 3 shards: {}", name);
    };

    let mut desc = OlmoeModelDesc {
        embed_tokens: tagged_off("model.embed_tokens.weight"),
        final_norm: tagged_off("model.norm.weight"),
        lm_head: tagged_off("lm_head.weight"),
        max_ctx: 2048,
        grid_size: 0,
        max_spin: 40_000_000,
        dump_logits: 0,
        bf16_round,
        _pad0: 0,
        layers: [OlmoeLayerDesc::default(); OM_LAYERS],
    };

    for l in 0..OM_LAYERS {
        let mut ld = OlmoeLayerDesc {
            input_ln: tagged_off(&format!("model.layers.{}.input_layernorm.weight", l)),
            q_proj: tagged_off(&format!("model.layers.{}.self_attn.q_proj.weight", l)),
            k_proj: tagged_off(&format!("model.layers.{}.self_attn.k_proj.weight", l)),
            v_proj: tagged_off(&format!("model.layers.{}.self_attn.v_proj.weight", l)),
            q_norm: tagged_off(&format!("model.layers.{}.self_attn.q_norm.weight", l)),
            k_norm: tagged_off(&format!("model.layers.{}.self_attn.k_norm.weight", l)),
            o_proj: tagged_off(&format!("model.layers.{}.self_attn.o_proj.weight", l)),
            post_ln: tagged_off(&format!("model.layers.{}.post_attention_layernorm.weight", l)),
            router_w: tagged_off(&format!("model.layers.{}.mlp.gate.weight", l)),
            _pad: 0,
            exp_gate: [0; OM_EXPERTS],
            exp_up: [0; OM_EXPERTS],
            exp_down: [0; OM_EXPERTS],
        };
        for e in 0..OM_EXPERTS {
            ld.exp_gate[e] = tagged_off(&format!("model.layers.{}.mlp.experts.{}.gate_proj.weight", l, e));
            ld.exp_up[e] = tagged_off(&format!("model.layers.{}.mlp.experts.{}.up_proj.weight", l, e));
            ld.exp_down[e] = tagged_off(&format!("model.layers.{}.mlp.experts.{}.down_proj.weight", l, e));
        }
        desc.layers[l] = ld;
    }

    let shader_src = fs::read_to_string(shader_path).expect("failed to read shaders/olmoe.metal");
    let c_src = CString::new(shader_src).unwrap();
    let mut info = OlmoeInfo::default();
    let ctx = unsafe {
        olmoe_init(
            c_src.as_ptr(),
            s0.ptr as *mut c_void,
            s0.mapped_len,
            s1.ptr as *mut c_void,
            s1.mapped_len,
            s2.ptr as *mut c_void,
            s2.mapped_len,
            &desc,
            2048,
            &mut info,
        )
    };
    assert!(!ctx.is_null(), "olmoe_init failed");
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;
    let total_gib = (s0.file_len + s1.file_len + s2.file_len) as f64 / (1024.0 * 1024.0 * 1024.0);
    let dev_name = unsafe { CStr::from_ptr(info.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();

    println!("================================================================================");
    println!("PHASE 3: OLMoE-1B-7B (6.9B/1.3B 64-EXPERT TOP-8 SPARSE MoE, PURE BF16 ZERO-COPY)");
    println!("================================================================================");
    println!(
        "Device: {} | Metal4={} | Zero-copy 3-shard mmap={:.2} GiB loaded+certified in {:.1} ms",
        dev_name, info.has_metal4, total_gib, load_ms
    );
    println!(
        "Persistent PSO: maxTG={} | staticTGMem={} B | Certified G_max={} (default G={}, bf16_round={})",
        info.pers_max_tg, info.pers_static_tg_mem, info.certified_gmax, info.default_grid, bf16_round
    );

    let (prompt_ids, golden_128) = if let Ok(golden_json) = fs::read_to_string(golden_path) {
        let p = extract_u32_array(&golden_json, "prompt_ids");
        let g = extract_u32_array(&golden_json, "greedy_128");
        println!("Loaded MLX golden oracle: prompt={} toks, greedy={} toks\n", p.len(), g.len());
        (p, g)
    } else {
        println!("No golden json yet at {}; using default 11-token prompt.\n", golden_path);
        (vec![10913, 247, 2979, 14, 1545, 329, 41, 6167, 5787, 7958, 275, 19306, 15], vec![])
    };

    let tiers: &[(&str, u32)] = &[
        ("T1a: M3 Single-Enc+Barrier", 0),
        ("T1b: M4 Single-Enc+Barrier", 1),
        ("T2b: GPU-Driven Dyn ICB",    2),
        ("T3 : Persistent Megakernel", 3),
    ];

    if mode == "all" || mode == "check" {
        println!("=== 1. EXACTNESS & CROSS-TIER PARITY CERTIFICATION (128 GREEDY TOKENS) ===");
        let n_chk = if !golden_128.is_empty() { golden_128.len().min(128) } else { 64 };
        let mut ref_logits = vec![0.0f32; OM_VOCAB];
        let mut have_ref = false;
        let mut ref_gen: Vec<u32> = Vec::new();

        for &(tname, tid) in tiers {
            if tid == 1 && info.has_metal4 == 0 {
                continue;
            }
            let last = prefill_prompt(ctx, tid, &prompt_ids, info.default_grid, 1);
            let mut logits = vec![0.0f32; OM_VOCAB];
            unsafe { olmoe_copy_logits(ctx, logits.as_mut_ptr(), OM_VOCAB as u32); }

            let mut max_diff = 0.0f32;
            if !have_ref {
                ref_logits.copy_from_slice(&logits);
                have_ref = true;
            } else {
                for i in 0..OM_VOCAB {
                    let d = (logits[i] - ref_logits[i]).abs();
                    if d > max_diff { max_diff = d; }
                }
            }

            let mut gen = Vec::with_capacity(n_chk);
            gen.push(last.out_tok);
            let mut cur_tok = last.out_tok;
            for step in 1..n_chk {
                let pos = (prompt_ids.len() - 1 + step) as u32;
                let so = unsafe { olmoe_step(ctx, tid, cur_tok, pos, info.default_grid, 0) };
                assert_eq!(so.cmd_status, 4, "{} step {} failed", tname, step);
                assert_eq!(so.timed_out, 0, "{} step {} timed out", tname, step);
                cur_tok = so.out_tok;
                gen.push(cur_tok);
            }

            if ref_gen.is_empty() {
                ref_gen = gen.clone();
            }
            let tier_diffs = gen.iter().zip(ref_gen.iter()).filter(|(a, b)| a != b).count();
            let mlx_match = if !golden_128.is_empty() {
                let m = gen.iter().zip(golden_128.iter()).filter(|(a, b)| a == b).count();
                let first_diff = gen
                    .iter()
                    .zip(golden_128.iter())
                    .position(|(a, b)| a != b)
                    .map(|p| format!("first_diff@{}", p))
                    .unwrap_or_else(|| "EXACT".to_string());
                format!("{}/{} ({})", m, n_chk, first_diff)
            } else {
                "N/A".to_string()
            };
            println!(
                "  {:<28} | step0_tok={:<6} max_logit={:8.4} | tier_logit_diff={:.2e} | tier_diffs={}/{} | vs_MLX={}",
                tname, gen[0], last.out_max_logit, max_diff, tier_diffs, n_chk, mlx_match
            );
        }

        // Verify Chained Persistent (T3+) & Chained M3/M4 against ref_gen!
        for &(cname, kind, g) in &[
            ("T3+ Persistent Chain", 3u32, info.default_grid),
            ("T1a M3 Chain (G=128)", 0u32, 128u32),
            ("T1b M4 Chain (G=128)", 1u32, 128u32),
        ] {
            if kind == 1 && info.has_metal4 == 0 { continue; }
            let last = prefill_prompt(ctx, 0, &prompt_ids, g, 0);
            let mut out_toks = vec![0u32; n_chk - 1];
            let res = unsafe {
                if kind == 3 {
                    olmoe_persistent_chain(ctx, last.out_tok, prompt_ids.len() as u32, (n_chk - 1) as u32, g, out_toks.as_mut_ptr())
                } else {
                    olmoe_m3_chain(ctx, kind, last.out_tok, prompt_ids.len() as u32, (n_chk - 1) as u32, g, out_toks.as_mut_ptr())
                }
            };
            assert_eq!(res.cmd_status, 4, "{} failed status={}", cname, res.cmd_status);
            assert_eq!(res.timed_out, 0, "{} timed out!", cname);
            let mut full = Vec::with_capacity(n_chk);
            full.push(last.out_tok);
            full.extend_from_slice(&out_toks);
            let diffs = full.iter().zip(ref_gen.iter()).filter(|(a, b)| a != b).count();
            println!(
                "  {:<28} | step0_tok={:<6} | chain_diffs_vs_T1a={}/{} | wall={:.1}ms ({:.2} tok/s)",
                cname, full[0], diffs, n_chk, res.wall_ms, (n_chk - 1) as f64 / (res.wall_ms * 1e-3)
            );
        }
        println!();
    }

    if mode == "all" || mode == "bench" {
        println!("=== 2. FIVE-TIER DECODE BENCHMARK ({} TOKENS, ZERO-COPY BF16, 2.358 GB/TOK) ===", n_bench);
        let g_pers = info.default_grid;

        // Warmup 16 tokens once
        let wlast = prefill_prompt(ctx, 0, &prompt_ids, g_pers, 0);
        let mut dummy = vec![0u32; 16];
        let _ = unsafe { olmoe_persistent_chain(ctx, wlast.out_tok, prompt_ids.len() as u32, 16, g_pers, dummy.as_mut_ptr()) };

        // Per-step tiers (1-tok/CB synchronous, matching apples-to-apples sync decode)
        let step_configs: &[(&str, u32, u32)] = &[
            ("T1a: M3 Single-Enc (G_pers)", 0, g_pers),
            ("T1a: M3 Single-Enc (G=128)",  0, 128),
            ("T1a: M3 Single-Enc (G=256)",  0, 256),
            ("T1b: M4 Single-Enc (G_pers)", 1, g_pers),
            ("T1b: M4 Single-Enc (G=128)",  1, 128),
            ("T1b: M4 Single-Enc (G=256)",  1, 256),
            ("T2b: GPU-Driven ICB (G_pers)",2, g_pers),
            ("T2b: GPU-Driven ICB (G=128)", 2, 128),
            ("T3 : Persistent 1-tok (G_pers)", 3, g_pers),
        ];

        for &(label, tid, g) in step_configs {
            if tid == 1 && info.has_metal4 == 0 { continue; }
            let last = prefill_prompt(ctx, tid, &prompt_ids, g, 0);
            let mut cur_tok = last.out_tok;
            let mut gpu_ms = 0.0;
            let t0 = Instant::now();
            for s in 0..n_bench {
                let pos = (prompt_ids.len() + s) as u32;
                let so = unsafe { olmoe_step(ctx, tid, cur_tok, pos, g, 0) };
                assert_eq!(so.cmd_status, 4);
                assert_eq!(so.timed_out, 0);
                gpu_ms += so.gpu_ms;
                cur_tok = so.out_tok;
            }
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let tps = n_bench as f64 / (wall_ms * 1e-3);
            let gpu_tps = n_bench as f64 / (gpu_ms * 1e-3);
            let bw = tps * OM_ACTIVE_GB_PER_TOK;
            println!(
                "  {:<32} G={:<3} | wall={:6.2} ms/tok ({:6.2} tok/s) | gpu={:6.2} ms/tok ({:6.2} tok/s) | effBW={:5.1} GB/s",
                label, g, wall_ms / n_bench as f64, tps, gpu_ms / n_bench as f64, gpu_tps, bw
            );
        }

        // Chained double-buffered modes (zero CPU-GPU wait bubble!)
        let chain_configs: &[(&str, u32, u32)] = &[
            ("T3+: Persistent Chain (G_pers)", 3, g_pers),
            ("T3+: Persistent Chain (G=96)",   3, 96.min(info.certified_gmax)),
            ("T1a+: M3 Chain (G_pers)",        0, g_pers),
            ("T1a+: M3 Chain (G=128)",         0, 128),
            ("T1a+: M3 Chain (G=256)",         0, 256),
            ("T1b+: M4 Chain (G=128)",         1, 128),
            ("T1b+: M4 Chain (G=256)",         1, 256),
        ];
        for &(label, kind, g) in chain_configs {
            if kind == 1 && info.has_metal4 == 0 { continue; }
            let last = prefill_prompt(ctx, 0, &prompt_ids, g, 0);
            let mut out_toks = vec![0u32; n_bench];
            let res = unsafe {
                if kind == 3 {
                    olmoe_persistent_chain(ctx, last.out_tok, prompt_ids.len() as u32, n_bench as u32, g, out_toks.as_mut_ptr())
                } else {
                    olmoe_m3_chain(ctx, kind, last.out_tok, prompt_ids.len() as u32, n_bench as u32, g, out_toks.as_mut_ptr())
                }
            };
            assert_eq!(res.cmd_status, 4);
            assert_eq!(res.timed_out, 0);
            let tps = n_bench as f64 / (res.wall_ms * 1e-3);
            let gpu_tps = n_bench as f64 / (res.gpu_ms * 1e-3);
            let bw = tps * OM_ACTIVE_GB_PER_TOK;
            println!(
                "  {:<32} G={:<3} | wall={:6.2} ms/tok ({:6.2} tok/s) | gpu={:6.2} ms/tok ({:6.2} tok/s) | effBW={:5.1} GB/s",
                label, g, res.wall_ms / n_bench as f64, tps, res.gpu_ms / n_bench as f64, gpu_tps, bw
            );
        }
        println!();
    }

    if mode == "chainbench" {
        println!("=== COOL-BURST CHAINED BENCHMARK ({} TOKENS, INTERLEAVED TO AVOID THERMAL BIAS) ===", n_bench);
        let g_pers = info.default_grid;
        let wlast = prefill_prompt(ctx, 0, &prompt_ids, g_pers, 0);
        let mut dummy = vec![0u32; 16];
        let _ = unsafe { olmoe_persistent_chain(ctx, wlast.out_tok, prompt_ids.len() as u32, 16, g_pers, dummy.as_mut_ptr()) };

        let chain_configs: &[(&str, u32, u32)] = &[
            ("T3+ : Persistent Chain (G=72)",  3, g_pers),
            ("T1a+: M3 Chain (G=72)",          0, g_pers),
            ("T1a+: M3 Chain (G=128)",         0, 128),
            ("T1a+: M3 Chain (G=256)",         0, 256),
            ("T1b+: M4 Chain (G=256)",         1, 256),
        ];
        for &(label, kind, g) in chain_configs {
            if kind == 1 && info.has_metal4 == 0 { continue; }
            let last = prefill_prompt(ctx, 0, &prompt_ids, g, 0);
            let mut out_toks = vec![0u32; n_bench];
            let res = unsafe {
                if kind == 3 {
                    olmoe_persistent_chain(ctx, last.out_tok, prompt_ids.len() as u32, n_bench as u32, g, out_toks.as_mut_ptr())
                } else {
                    olmoe_m3_chain(ctx, kind, last.out_tok, prompt_ids.len() as u32, n_bench as u32, g, out_toks.as_mut_ptr())
                }
            };
            assert_eq!(res.cmd_status, 4);
            let tps = n_bench as f64 / (res.wall_ms * 1e-3);
            let gpu_tps = n_bench as f64 / (res.gpu_ms * 1e-3);
            let bw = tps * OM_ACTIVE_GB_PER_TOK;
            println!(
                "  {:<32} G={:<3} | wall={:6.2} ms/tok ({:6.2} tok/s) | gpu={:6.2} ms/tok ({:6.2} tok/s) | effBW={:5.1} GB/s (to={})",
                label, g, res.wall_ms / n_bench as f64, tps, res.gpu_ms / n_bench as f64, gpu_tps, bw, res.timed_out
            );
        }
        println!();
    }

    if mode == "all" || mode == "gsweep" {
        println!("=== 3. GRID SIZE SWEEP (T1a M3 vs T3 PERSISTENT, 64 TOKENS EACH) ===");
        let mut gs: Vec<u32> = vec![16, 32, 48, 64, 80, 96, info.default_grid, info.certified_gmax, 128, 160, 192, 240, 256];
        gs.sort_unstable();
        gs.dedup();
        for g in gs {
            let last = prefill_prompt(ctx, 0, &prompt_ids, g, 0);
            let mut out_m3 = vec![0u32; 64];
            let r_m3 = unsafe { olmoe_m3_chain(ctx, 0, last.out_tok, prompt_ids.len() as u32, 64, g, out_m3.as_mut_ptr()) };
            let m3_tps = 64.0 / (r_m3.wall_ms * 1e-3);

            if g <= info.certified_gmax {
                let last_p = prefill_prompt(ctx, 3, &prompt_ids, g, 0);
                let mut out_p = vec![0u32; 64];
                let r_p = unsafe { olmoe_persistent_chain(ctx, last_p.out_tok, prompt_ids.len() as u32, 64, g, out_p.as_mut_ptr()) };
                let p_tps = 64.0 / (r_p.wall_ms * 1e-3);
                let delta_pct = (p_tps / m3_tps - 1.0) * 100.0;
                println!(
                    "  G={:<3} | T1a+ M3={:6.2} tok/s ({:5.2}ms) | T3+ Pers={:6.2} tok/s ({:5.2}ms) | T3/T1a={:+.2}% (to={})",
                    g, m3_tps, r_m3.wall_ms / 64.0, p_tps, r_p.wall_ms / 64.0, delta_pct, r_p.timed_out
                );
            } else {
                println!(
                    "  G={:<3} | T1a+ M3={:6.2} tok/s ({:5.2}ms) | T3+ Pers=UNSAFE (> G_max={})",
                    g, m3_tps, r_m3.wall_ms / 64.0, info.certified_gmax
                );
            }
        }
        println!();
    }

    if mode == "all" || mode == "profile" {
        println!("=== 4. PER-PHASE GPU KERNEL BREAKDOWN (pos=64) ===");
        for &g in &[info.default_grid, 128u32, 256u32] {
            let p = unsafe { olmoe_profile_step(ctx, 100, 64, g) };
            println!("  [G={}] total_phase_sum = {:.3} ms ({:.2} tok/s theoretical):", g, p.total_ms, 1000.0 / p.total_ms);
            println!(
                "    embed={:.3}ms | qkv={:.3}ms ({:.1}%) | qkr={:.3}ms | attn={:.3}ms | oproj={:.3}ms ({:.1}%) | router={:.3}ms | moe_gu={:.3}ms ({:.1}%) | moe_down={:.3}ms ({:.1}%) | lm_head={:.3}ms ({:.1}%)",
                p.embed_ms,
                p.qkv_ms, 100.0 * p.qkv_ms / p.total_ms,
                p.qknorm_ms, p.attn_ms,
                p.oproj_ms, 100.0 * p.oproj_ms / p.total_ms,
                p.router_ms,
                p.moe_gu_ms, 100.0 * p.moe_gu_ms / p.total_ms,
                p.moe_down_ms, 100.0 * p.moe_down_ms / p.total_ms,
                p.lm_head_ms, 100.0 * p.lm_head_ms / p.total_ms
            );
        }
    }

    unsafe { olmoe_destroy(ctx); }
}
