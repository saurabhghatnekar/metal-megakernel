//! Inkling 2 Mini (26.4B / 3.4B active, 48-Visit Looped MoE) Apple Silicon Metal 3/4/ICB/Persistent CLI.
//! Zero external crates!

#[path = "../safetensors.rs"]
mod safetensors;
#[path = "../inkling_pack.rs"]
mod inkling_pack;
#[path = "../dspark_pack.rs"]
mod dspark_pack;
#[path = "../inkling_spec.rs"]
mod inkling_spec;

use dspark_pack::{
    load_and_pack_dspark, InkDraftArgs, InkDraftBenchOut, InkDraftDesc, InkDraftInitInfo,
    InkDraftOut,
};
use inkling_pack::{load_and_pack_inkling, InkModelDesc, InkStepRow, INK_MAX_T, INK_V0};
use inkling_spec::{SpecBackend, SpecConfig, SpecController, TargetOut};
use safetensors::MmapSafetensors;
use std::ffi::CString;
use std::fs;
use std::time::Instant;

const SHADER_SRC: &str = include_str!("../../shaders/inkling.metal");
const DSPARK_SHADER_SRC: &str = include_str!("../../shaders/dspark.metal");

#[repr(C)]
struct InkCtxOpaque {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InkStepOut {
    out_greedy: [i32; INK_MAX_T],
    out_sample: [i32; INK_MAX_T],
    wall_ms: f64,
    gpu_ms: f64,
    timed_out: u32,
    surv_count: u32,
    cmd_status: i32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InkInitInfo {
    certified_gmax: u32,
    default_grid: u32,
    body_max_tg: u32,
    has_metal4: u32,
    max_buf_gib: f64,
    rec_ws_gib: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InkPhaseProfile {
    embed_ms: f64,
    msgz_ms: f64,
    blend_ms: f64,
    qkvr_ms: f64,
    attn_prep_ms: f64,
    attn_core_ms: f64,
    oproj_ms: f64,
    mlp_res_ms: f64,
    router_ms: f64,
    moe_w13_ms: f64,
    moe_q4a_ms: f64,
    moe_w2_ms: f64,
    post_moe_ms: f64,
    head_ms: f64,
    total_ms: f64,
}

extern "C" {
    fn ink_init(
        shader_src: *const std::ffi::c_char,
        w0_ptr: *const std::ffi::c_void,
        w0_len: usize,
        w1_ptr: *const std::ffi::c_void,
        w1_len: usize,
        md: *const InkModelDesc,
        f32_consts: *const f32,
        f32_consts_len: usize,
        w12_data: *const u32,
        w12_u32_len: usize,
        w12_rp: *const u32,
        w12_rp_len: usize,
        w12_patch: *const u32,
        w12_patch_len: usize,
        head_q4: *const u32,
        head_q4_u32_len: usize,
        head_scales: *const u16,
        head_scales_u16_len: usize,
        head_err: *const f32,
        head_err_len: usize,
        max_ctx: u32,
        info_out: *mut InkInitInfo,
    ) -> *mut InkCtxOpaque;

    fn ink_destroy(ctx: *mut InkCtxOpaque);
    fn ink_reset_state(ctx: *mut InkCtxOpaque);

    fn ink_step(
        ctx: *mut InkCtxOpaque,
        tier: u32,
        rows: *const InkStepRow,
        t_cnt: u32,
        grid_size: u32,
        use_w12: u32,
        head_mode: u32,
        act_quant: u32,
        stack_bf16: u32,
        out_logits_opt: *mut f32,
    ) -> InkStepOut;

    fn ink_profile_step(
        ctx: *mut InkCtxOpaque,
        rows: *const InkStepRow,
        t_cnt: u32,
        grid_size: u32,
        use_w12: u32,
        head_mode: u32,
        act_quant: u32,
        stack_bf16: u32,
    ) -> InkPhaseProfile;

    fn ink_init_dspark(
        ctx: *mut InkCtxOpaque,
        dspark_shader_src: *const std::ffi::c_char,
        dd: *const InkDraftDesc,
        nvfp4_w: *const u8,
        nvfp4_w_len: usize,
        nvfp4_s: *const u8,
        nvfp4_s_len: usize,
        bf16_blob: *const u16,
        bf16_u16_len: usize,
        how_t_bf16: *const u16,
        hob_bf16: *const u16,
        info_out: *mut InkDraftInitInfo,
    ) -> i32;

    fn ink_dspark_run(
        ctx: *mut InkCtxOpaque,
        args: *const InkDraftArgs,
        markov_tier: u32,
        markov_grid_override: u32,
    ) -> InkDraftOut;

    fn ink_dspark_bench_markov(
        ctx: *mut InkCtxOpaque,
        args: *const InkDraftArgs,
        iters: u32,
        t3_grid_override: u32,
    ) -> InkDraftBenchOut;

    fn ink_compact_tree(
        ctx: *mut InkCtxOpaque,
        pos0: i32,
        srcs: *const i32,
        dsts: *const i32,
        n_moves: i32,
    );
}

struct InkEngine {
    _mm: MmapSafetensors,
    ctx: *mut InkCtxOpaque,
    info: InkInitInfo,
    max_ctx: usize,
    pos: usize,
    has_dspark: bool,
    ds_info: InkDraftInitInfo,
    target_tier: u32,
    markov_tier: u32,
}

impl Drop for InkEngine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { ink_destroy(self.ctx); }
        }
    }
}

impl InkEngine {
    fn open(model_dir: &str, max_ctx: u32, build_w12: bool, build_2stage: bool, verify_w12: bool) -> Self {
        let t0 = Instant::now();
        let st_path = format!("{}/model-00001-of-00001.safetensors", model_dir);
        let mm = MmapSafetensors::open(&st_path).expect("failed to mmap Inkling safetensors");
        let mut packed = load_and_pack_inkling(&mm, build_w12, build_2stage, verify_w12)
            .expect("failed to pack Inkling");
        packed.md.max_ctx = max_ctx;
        packed.md.max_spin = 4_000_000;
        packed.md.act_quant = 1;
        packed.md.stack_bf16 = 1;

        eprintln!(
            "inkling-mk: zero-copy mmap {:.2} GiB -> W0={:.2} GiB + W1={:.2} GiB (pack={:.0} ms, W12={} outliers={}/{} diffs={}, 2stage={})",
            mm.file_len as f64 / (1024.0 * 1024.0 * 1024.0),
            packed.w0_len as f64 / (1024.0 * 1024.0 * 1024.0),
            packed.w1_len as f64 / (1024.0 * 1024.0 * 1024.0),
            packed.pack_ms,
            if build_w12 { "ON" } else { "OFF" },
            packed.w12_total_outliers,
            packed.w12_total_weights,
            packed.w12_bit_diffs,
            if build_2stage { "ON" } else { "OFF" }
        );
        if verify_w12 {
            assert_eq!(packed.w12_bit_diffs, 0, "W12 bit-exact verification FAILED!");
        }

        let c_src = CString::new(SHADER_SRC).expect("shader NUL");
        let w0_ptr = unsafe { mm.ptr.add(packed.w0_off) as *const std::ffi::c_void };
        let w1_ptr = if packed.w1_len > 0 {
            unsafe { mm.ptr.add(packed.w1_off) as *const std::ffi::c_void }
        } else {
            std::ptr::null()
        };
        let mut info = InkInitInfo::default();
        let ctx = unsafe {
            ink_init(
                c_src.as_ptr(),
                w0_ptr,
                packed.w0_len,
                w1_ptr,
                packed.w1_len,
                &packed.md,
                packed.f32_consts.as_ptr(),
                packed.f32_consts.len(),
                packed.w12_data.as_ptr(),
                packed.w12_data.len(),
                packed.w12_rp.as_ptr(),
                packed.w12_rp.len(),
                packed.w12_patch.as_ptr(),
                packed.w12_patch.len(),
                packed.head_q4.as_ptr(),
                packed.head_q4.len(),
                packed.head_scales.as_ptr(),
                packed.head_scales.len(),
                packed.head_err.as_ptr(),
                packed.head_err.len(),
                max_ctx,
                &mut info,
            )
        };
        assert!(!ctx.is_null(), "ink_init returned NULL!");
        eprintln!(
            "inkling-mk: Metal ready in {:.2}s | maxBuf={:.2} GiB recWS={:.2} GiB | Metal4={} | body maxTG={} certified G_max={} default_G={}",
            t0.elapsed().as_secs_f64(),
            info.max_buf_gib,
            info.rec_ws_gib,
            info.has_metal4,
            info.body_max_tg,
            info.certified_gmax,
            info.default_grid
        );
        Self {
            _mm: mm,
            ctx,
            info,
            max_ctx: max_ctx as usize,
            pos: 0,
            has_dspark: false,
            ds_info: InkDraftInitInfo::default(),
            target_tier: if info.has_metal4 != 0 { 1 } else { 0 },
            markov_tier: 3,
        }
    }

    fn init_dspark(&mut self, model_dir: &str) {
        let mtp_path = format!("{}/mtp.safetensors", model_dir);
        let packed = load_and_pack_dspark(&mtp_path).expect("failed to load & pack DSpark mtp.safetensors");
        let c_src = CString::new(DSPARK_SHADER_SRC).expect("dspark shader NUL");
        let mut ds_info = InkDraftInitInfo::default();
        let rc = unsafe {
            ink_init_dspark(
                self.ctx,
                c_src.as_ptr(),
                &packed.dd,
                packed.nvfp4_w.as_ptr(),
                packed.nvfp4_w.len(),
                packed.nvfp4_s.as_ptr(),
                packed.nvfp4_s.len(),
                packed.bf16_blob.as_ptr(),
                packed.bf16_blob.len(),
                packed.how_t_bf16.as_ptr(),
                packed.hob_bf16.as_ptr(),
                &mut ds_info,
            )
        };
        assert_eq!(rc, 0, "ink_init_dspark failed with rc={}", rc);
        eprintln!(
            "inkling-mk: DSpark ready (pack={:.0} ms, fold={:.1} ms, mem={:.1} MB | Markov maxTG={} certified G_max={} default_G={})",
            packed.pack_ms,
            ds_info.fold_ms,
            ds_info.total_mb,
            ds_info.markov_max_tg,
            ds_info.markov_certified_gmax,
            ds_info.markov_default_grid
        );
        self.has_dspark = true;
        self.ds_info = ds_info;
    }

    fn reset(&self) {
        unsafe { ink_reset_state(self.ctx); }
    }

    fn reset_mut(&mut self) {
        unsafe { ink_reset_state(self.ctx); }
        self.pos = 0;
    }

    fn prefill(
        &mut self,
        prompt: &[i32],
        use_w12: u32,
        head_mode: u32,
        temp: f32,
        seed: u32,
        update_draft: bool,
    ) -> TargetOut {
        assert!(!prompt.is_empty());
        let n = prompt.len();
        let mut done = 0usize;
        let mut last = TargetOut::default();
        let lin = [0usize, 1, 2, 3, 4, 5, 6, 7];
        while done < n {
            let pos0 = self.pos;
            let end = (done + INK_MAX_T).min(n);
            let hm = if end == n { head_mode } else { 0 };
            let r = self.step_linear(
                self.target_tier,
                &prompt[done..end],
                pos0 as i32,
                0,
                use_w12,
                hm,
                1,
                1,
                temp,
                seed,
                None,
            );
            assert_eq!(r.timed_out, 0, "timeout during prefill");
            if update_draft && self.has_dspark {
                self.dspark_commit_only(&lin[..(end - done)], pos0);
            }
            self.pos += end - done;
            if end == n {
                let k = end - done - 1;
                last = TargetOut {
                    greedy: r.out_greedy[k],
                    sample: r.out_sample[k],
                };
            }
            done = end;
        }
        last
    }

    fn step_linear(
        &self,
        tier: u32,
        toks: &[i32],
        pos0: i32,
        grid: u32,
        use_w12: u32,
        head_mode: u32,
        act_quant: u32,
        stack_bf16: u32,
        temp: f32,
        seed: u32,
        out_logits: Option<&mut [f32]>,
    ) -> InkStepOut {
        let t_cnt = toks.len();
        assert!(t_cnt >= 1 && t_cnt <= INK_MAX_T);
        let mut rows = [InkStepRow::default(); INK_MAX_T];
        for t in 0..t_cnt {
            let p = pos0 + t as i32;
            rows[t] = InkStepRow {
                pos: p,
                tok: toks[t],
                kv_slot: p,
                lag1: if t >= 1 { (t - 1) as i32 } else if p - 1 >= 0 { -(p - 1) - 1 } else { -999999 },
                lag2: if t >= 2 { (t - 2) as i32 } else if p - 2 >= 0 { -(p - 2) - 1 } else { -999999 },
                lag3: if t >= 3 { (t - 3) as i32 } else if p - 3 >= 0 { -(p - 3) - 1 } else { -999999 },
                anc_mask: (1u32 << (t + 1)) - 1u32,
                ctx_before: pos0,
                temp,
                seed,
                _pad: [0; 2],
            };
        }
        let lptr = match out_logits {
            Some(sl) => {
                assert!(sl.len() >= t_cnt * INK_V0);
                sl.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        unsafe {
            ink_step(
                self.ctx, tier, rows.as_ptr(), t_cnt as u32,
                grid, use_w12, head_mode, act_quant, stack_bf16, lptr,
            )
        }
    }
}

impl SpecBackend for InkEngine {
    fn pos(&self) -> usize { self.pos }
    fn set_pos(&mut self, p: usize) { self.pos = p; }
    fn room(&self) -> usize { self.max_ctx.saturating_sub(self.pos) }
    fn has_draft(&self) -> bool { self.has_dspark }

    fn step_tree(&mut self, rows: &[InkStepRow], head_mode: u32, use_w12: u32) -> Vec<TargetOut> {
        let t_cnt = rows.len();
        assert!(t_cnt >= 1 && t_cnt <= INK_MAX_T);
        let r = unsafe {
            ink_step(
                self.ctx,
                self.target_tier,
                rows.as_ptr(),
                t_cnt as u32,
                0,
                use_w12,
                head_mode,
                1,
                1,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(r.timed_out, 0, "target step_tree timed out");
        static DBG_SPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DBG_SPEC.get_or_init(|| std::env::var("INKMK_DEBUG_SPEC").is_ok()) {
            eprintln!("    [VER T={}] wall={:.2}ms gpu={:.2}ms surv={}", t_cnt, r.wall_ms, r.gpu_ms, r.surv_count);
        }
        (0..t_cnt)
            .map(|t| TargetOut {
                greedy: r.out_greedy[t],
                sample: r.out_sample[t],
            })
            .collect()
    }

    fn compact_tree(&mut self, pos0: usize, moves: &[(usize, usize)]) {
        if moves.is_empty() { return; }
        let srcs: Vec<i32> = moves.iter().map(|&(s, _)| s as i32).collect();
        let dsts: Vec<i32> = moves.iter().map(|&(_, d)| d as i32).collect();
        unsafe {
            ink_compact_tree(self.ctx, pos0 as i32, srcs.as_ptr(), dsts.as_ptr(), moves.len() as i32);
        }
    }

    fn dspark_commit_only(&mut self, valid_rows: &[usize], commit_pos0: usize) {
        if !self.has_dspark || valid_rows.is_empty() { return; }
        let mut args = InkDraftArgs::default();
        args.n_valid = valid_rows.len() as i32;
        for (i, &r) in valid_rows.iter().enumerate() {
            args.valid_rows[i] = r as i32;
        }
        args.commit_pos0 = commit_pos0 as i32;
        args.do_draft = 0;
        unsafe { ink_dspark_run(self.ctx, &args, self.markov_tier, 0); }
    }

    fn dspark_commit_and_draft(
        &mut self,
        valid_rows: &[usize],
        commit_pos0: usize,
        anchor: i32,
        pos_anchor: usize,
        ndraft: usize,
        tree_mode: bool,
        tau_branch: f32,
        tau_early: f32,
        temp: f32,
        seed: u32,
    ) -> InkDraftOut {
        let mut args = InkDraftArgs::default();
        args.n_valid = valid_rows.len() as i32;
        for (i, &r) in valid_rows.iter().enumerate() {
            args.valid_rows[i] = r as i32;
        }
        args.commit_pos0 = commit_pos0 as i32;
        args.do_draft = 1;
        args.anchor = anchor;
        args.l_pos = pos_anchor as i32;
        args.ndraft = ndraft.clamp(1, 7) as i32;
        args.tree_mode = if tree_mode { 1 } else { 0 };
        args.tau_branch = tau_branch;
        args.tau_early = tau_early;
        args.temp = temp;
        args.seed = seed;
        let out = unsafe { ink_dspark_run(self.ctx, &args, self.markov_tier, 0) };
        assert_eq!(out.timed_out, 0, "DSpark Markov persistent timed out!");
        static DBG_SPEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DBG_SPEC.get_or_init(|| std::env::var("INKMK_DEBUG_SPEC").is_ok()) {
            eprintln!("    [DSPARK nv={} nd={} tree={}] wall={:.2}ms gpu={:.2}ms n_a={}", args.n_valid, args.ndraft, args.tree_mode, out.wall_ms, out.gpu_ms, out.n_a);
        }
        out
    }
}

// =================================================================================================
// Minimal zero-dependency parser for tests/oracle/golden.json!
// =================================================================================================
struct GoldenStep {
    token: i32,
    top: Vec<(usize, f32)>,
}

struct GoldenCase {
    name: String,
    prompt_ids: Vec<i32>,
    steps: Vec<GoldenStep>,
}

struct GJs<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> GJs<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> { self.ws(); self.b.get(self.i).copied() }
    fn expect(&mut self, c: u8) {
        self.ws();
        assert_eq!(self.b.get(self.i).copied(), Some(c), "expected '{}' at {}", c as char, self.i);
        self.i += 1;
    }
    fn parse_str(&mut self) -> String {
        self.expect(b'"');
        let mut s = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' { return s; }
            if c == b'\\' {
                let e = self.b[self.i];
                self.i += 1;
                match e {
                    b'n' => s.push('\n'),
                    b't' => s.push('\t'),
                    b'r' => s.push('\r'),
                    b'u' => { self.i += 4; s.push('?'); }
                    o => s.push(o as char),
                }
            } else {
                s.push(c as char);
            }
        }
        panic!("unterminated string");
    }
    fn parse_num(&mut self) -> f64 {
        self.ws();
        let st = self.i;
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        std::str::from_utf8(&self.b[st..self.i]).unwrap().parse::<f64>().unwrap()
    }
    fn skip_val(&mut self) {
        match self.peek().unwrap() {
            b'"' => { self.parse_str(); }
            b'{' => {
                self.i += 1;
                if self.peek() == Some(b'}') { self.i += 1; return; }
                loop {
                    self.parse_str(); self.expect(b':'); self.skip_val();
                    match self.peek() { Some(b',') => self.i += 1, Some(b'}') => { self.i += 1; return; } _ => panic!("bad obj") }
                }
            }
            b'[' => {
                self.i += 1;
                if self.peek() == Some(b']') { self.i += 1; return; }
                loop {
                    self.skip_val();
                    match self.peek() { Some(b',') => self.i += 1, Some(b']') => { self.i += 1; return; } _ => panic!("bad arr") }
                }
            }
            _ => {
                while self.i < self.b.len() && !matches!(self.b[self.i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    self.i += 1;
                }
            }
        }
    }
}

fn load_golden(path: &str) -> Vec<GoldenCase> {
    let data = fs::read(path).expect("failed to read golden.json");
    let mut j = GJs { b: &data, i: 0 };
    j.expect(b'{');
    let mut cases = Vec::new();
    loop {
        let k = j.parse_str();
        j.expect(b':');
        if k == "cases" {
            j.expect(b'[');
            while j.peek() != Some(b']') {
                j.expect(b'{');
                let mut name = String::new();
                let mut prompt_ids = Vec::new();
                let mut steps = Vec::new();
                loop {
                    let ck = j.parse_str();
                    j.expect(b':');
                    match ck.as_str() {
                        "name" => name = j.parse_str(),
                        "prompt_ids" => {
                            j.expect(b'[');
                            while j.peek() != Some(b']') {
                                prompt_ids.push(j.parse_num() as i32);
                                if j.peek() == Some(b',') { j.i += 1; }
                            }
                            j.expect(b']');
                        }
                        "steps" => {
                            j.expect(b'[');
                            while j.peek() != Some(b']') {
                                j.expect(b'{');
                                let mut tok = 0i32;
                                let mut top = Vec::new();
                                loop {
                                    let sk = j.parse_str();
                                    j.expect(b':');
                                    match sk.as_str() {
                                        "token" => tok = j.parse_num() as i32,
                                        "top" => {
                                            j.expect(b'[');
                                            while j.peek() != Some(b']') {
                                                j.expect(b'[');
                                                let tid = j.parse_num() as usize;
                                                j.expect(b',');
                                                let lp = j.parse_num() as f32;
                                                j.expect(b']');
                                                top.push((tid, lp));
                                                if j.peek() == Some(b',') { j.i += 1; }
                                            }
                                            j.expect(b']');
                                        }
                                        _ => j.skip_val(),
                                    }
                                    match j.peek() {
                                        Some(b',') => j.i += 1,
                                        Some(b'}') => { j.i += 1; break; }
                                        _ => panic!("bad step"),
                                    }
                                }
                                steps.push(GoldenStep { token: tok, top });
                                if j.peek() == Some(b',') { j.i += 1; }
                            }
                            j.expect(b']');
                        }
                        _ => j.skip_val(),
                    }
                    match j.peek() {
                        Some(b',') => j.i += 1,
                        Some(b'}') => { j.i += 1; break; }
                        _ => panic!("bad case"),
                    }
                }
                cases.push(GoldenCase { name, prompt_ids, steps });
                if j.peek() == Some(b',') { j.i += 1; }
            }
            j.expect(b']');
        } else {
            j.skip_val();
        }
        match j.peek() {
            Some(b',') => j.i += 1,
            Some(b'}') => break,
            _ => panic!("bad top json"),
        }
    }
    cases
}

fn log_softmax_and_argmax(logits: &[f32]) -> (usize, Vec<f32>) {
    let mut mx = f32::NEG_INFINITY;
    let mut arg = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > mx {
            mx = v;
            arg = i;
        }
    }
    let mut sum = 0.0f64;
    for &v in logits {
        sum += ((v - mx) as f64).exp();
    }
    let lse = mx as f64 + sum.ln();
    let lps: Vec<f32> = logits.iter().map(|&v| (v as f64 - lse) as f32).collect();
    (arg, lps)
}

fn cmd_check(eng: &InkEngine, golden_path: &str, tier: u32, use_w12: u32, act_quant: u32, stack_bf16: u32, only: Option<&str>) {
    let cases = load_golden(golden_path);
    let mut logits = vec![0.0f32; INK_V0];
    let mut tot_steps = 0usize;
    let mut tot_mism = 0usize;
    let mut global_worst = 0.0f32;

    for case in &cases {
        if let Some(o) = only {
            if case.name != o { continue; }
        }
        eng.reset();
        let mut pos = 0i32;
        // Prefill prompt[:-1] in batches of up to 8 (or T=1 for strict exactness)!
        for &tok in &case.prompt_ids[..case.prompt_ids.len() - 1] {
            let r = eng.step_linear(tier, &[tok], pos, 0, use_w12, 0, act_quant, stack_bf16, 0.0, 0, None);
            assert_eq!(r.timed_out, 0, "timeout during prefill!");
            pos += 1;
        }
        let mut cur = *case.prompt_ids.last().unwrap();
        let mut worst = 0.0f32;
        let mut mism = 0usize;
        let t0 = Instant::now();
        for s in &case.steps {
            let r = eng.step_linear(tier, &[cur], pos, 0, use_w12, 1, act_quant, stack_bf16, 0.0, 0, Some(&mut logits));
            assert_eq!(r.timed_out, 0, "timeout during check!");
            pos += 1;
            let (arg, lp) = log_softmax_and_argmax(&logits);
            assert_eq!(arg as i32, r.out_greedy[0], "GPU argmax != CPU argmax!");
            for &(tid, ref_lp) in &s.top {
                if ref_lp > -20.0 {
                    let d = (lp[tid] - ref_lp).abs();
                    if d > worst { worst = d; }
                }
            }
            if arg as i32 != s.token { mism += 1; }
            cur = s.token;
        }
        tot_steps += case.steps.len();
        tot_mism += mism;
        if worst > global_worst { global_worst = worst; }
        println!(
            "  {:6} {:3} steps: argmax mismatches = {:2}, max |dlogprob| (top-20 > -20) = {:.4}  ({:.2} tok/s)",
            case.name, case.steps.len(), mism, worst, case.steps.len() as f64 / t0.elapsed().as_secs_f64()
        );
    }
    println!(
        "SUMMARY (tier={}, w12={}, act_quant={}, stack_bf16={}): {}/{} mismatches, worst |dlogprob| = {:.4}",
        tier, use_w12, act_quant, stack_bf16, tot_mism, tot_steps, global_worst
    );
}

fn cmd_parity(eng: &InkEngine, golden_path: &str, steps: usize) {
    let cases = load_golden(golden_path);
    let case = &cases[0];
    let configs: &[(&str, u32, u32, u32)] = &[
        ("T1a M3 BF16+FullHead",       0, 0, 1),
        ("T1b M4 BF16+FullHead",       1, 0, 1),
        ("T2b DynICB BF16+FullHead",   2, 0, 1),
        ("T3-Hyb Pers BF16+FullHead",  3, 0, 1),
        ("T1a M3 W12+FullHead",        0, 1, 1),
        ("T3-Hyb Pers W12+FullHead",   3, 1, 1),
        ("T1a M3 W12+2StageHead",      0, 1, 2),
        ("T1b M4 W12+2StageHead",      1, 1, 2),
        ("T2b DynICB W12+2StageHead",  2, 1, 2),
        ("T3-Hyb Pers W12+2StageHead", 3, 1, 2),
    ];

    let mut ref_toks: Vec<i32> = Vec::new();
    let mut ref_logits = vec![0.0f32; INK_V0];
    let mut cur_logits = vec![0.0f32; INK_V0];

    println!("=== Cross-Tier & Optimization Exact Parity Check ({} decode tokens, arith prompt) ===", steps);
    for (ci, &(label, tier, w12, hm)) in configs.iter().enumerate() {
        eng.reset();
        let mut pos = 0i32;
        for &tok in &case.prompt_ids[..case.prompt_ids.len() - 1] {
            eng.step_linear(tier, &[tok], pos, 0, w12, 0, 1, 1, 0.0, 0, None);
            pos += 1;
        }
        let mut cur = *case.prompt_ids.last().unwrap();
        let mut toks = Vec::with_capacity(steps);
        let mut max_ldiff = 0.0f32;
        let mut tot_surv = 0u64;
        for s in 0..steps {
            let want_l = hm == 1 && s == 0;
            let r = eng.step_linear(
                tier, &[cur], pos, 0, w12, hm, 1, 1, 0.0, 0,
                if want_l { Some(&mut cur_logits) } else { None },
            );
            assert_eq!(r.timed_out, 0, "timeout on {}", label);
            assert_eq!(r.cmd_status, 4, "bad Metal cmd status {} on {}", r.cmd_status, label);
            if want_l {
                if ci == 0 {
                    ref_logits.copy_from_slice(&cur_logits);
                } else {
                    for i in 0..INK_V0 {
                        let d = (cur_logits[i] - ref_logits[i]).abs();
                        if d > max_ldiff { max_ldiff = d; }
                    }
                }
            }
            tot_surv += r.surv_count as u64;
            let next_t = r.out_greedy[0];
            toks.push(next_t);
            cur = next_t;
            pos += 1;
        }
        if ci == 0 {
            ref_toks = toks.clone();
            println!("  {:28} | BASELINE | first 8 toks={:?}", label, &toks[..toks.len().min(8)]);
        } else {
            let diffs = toks.iter().zip(ref_toks.iter()).filter(|(a, b)| a != b).count();
            if hm == 1 {
                println!("  {:28} | diffs={:2}/{} | step0 max_logit_diff={:.2e}", label, diffs, steps, max_ldiff);
            } else {
                let avg_s = tot_surv as f64 / steps as f64;
                println!(
                    "  {:28} | diffs={:2}/{} | avg_surv={:.1}/{} ({:.3}%)",
                    label, diffs, steps, avg_s, INK_V0, 100.0 * avg_s / INK_V0 as f64
                );
            }
        }
    }

    // Also test T=1 vs T=8 batch verify exact parity (greedy AND temp=0.6 keyed Philox!)
    println!("\n=== T=1 vs T=8 Batch Verify Exact Parity (Greedy + Temp=0.6 Philox Gumbel-Max) ===");
    let seq: Vec<i32> = case.prompt_ids.iter().copied().chain(case.steps.iter().take(16).map(|s| s.token)).collect();
    for &(temp, label) in &[(0.0f32, "temp=0.0 (greedy)"), (0.6f32, "temp=0.6 (Philox)")] {
        let mut g1 = Vec::new();
        let mut s1 = Vec::new();
        eng.reset();
        let pre = case.prompt_ids.len() - 1;
        for p in 0..pre {
            eng.step_linear(0, &[seq[p]], p as i32, 0, 1, 0, 1, 1, temp, 42, None);
        }
        for k in 0..8 {
            let r = eng.step_linear(0, &[seq[pre + k]], (pre + k) as i32, 0, 1, 2, 1, 1, temp, 42, None);
            g1.push(r.out_greedy[0]);
            s1.push(r.out_sample[0]);
        }

        eng.reset();
        for p in 0..pre {
            eng.step_linear(0, &[seq[p]], p as i32, 0, 1, 0, 1, 1, temp, 42, None);
        }
        let r8 = eng.step_linear(0, &seq[pre..pre + 8], pre as i32, 0, 1, 2, 1, 1, temp, 42, None);
        let gd = (0..8).filter(|&k| g1[k] != r8.out_greedy[k]).count();
        let sd = (0..8).filter(|&k| s1[k] != r8.out_sample[k]).count();
        println!("  {:20} | greedy_diffs={}/8 | sample_diffs={}/8", label, gd, sd);
    }
}

fn cmd_profile(eng: &InkEngine, use_w12: u32, head_mode: u32, t_cnt: usize) {
    eng.reset();
    // Prefill 32 tokens so attention & rings are realistic!
    for p in 0..32i32 {
        eng.step_linear(0, &[100 + p], p, 0, use_w12, 0, 1, 1, 0.0, 0, None);
    }
    let toks: Vec<i32> = (0..t_cnt).map(|i| 500 + i as i32).collect();
    let mut rows = [InkStepRow::default(); INK_MAX_T];
    for t in 0..t_cnt {
        let p = 32 + t as i32;
        rows[t] = InkStepRow {
            pos: p,
            tok: toks[t],
            kv_slot: p,
            lag1: if t >= 1 { (t - 1) as i32 } else { -(p - 1) - 1 },
            lag2: if t >= 2 { (t - 2) as i32 } else { -(p - 2) - 1 },
            lag3: if t >= 3 { (t - 3) as i32 } else { -(p - 3) - 1 },
            anc_mask: (1u32 << (t + 1)) - 1u32,
            ctx_before: 32,
            temp: 0.0,
            seed: 0,
            _pad: [0; 2],
        };
    }
    let p = unsafe { ink_profile_step(eng.ctx, rows.as_ptr(), t_cnt as u32, 240, use_w12, head_mode, 1, 1) };
    println!("\n=== Per-Phase GPU Profile (T={}, w12={}, head_mode={}) | Total={:.2} ms ({:.1} tok/s @ T=1) ===",
             t_cnt, use_w12, head_mode, p.total_ms, 1000.0 / p.total_ms);
    let items = [
        ("embed",     p.embed_ms),
        ("msgz",      p.msgz_ms),
        ("blend",     p.blend_ms),
        ("qkvr",      p.qkvr_ms),
        ("attn_prep", p.attn_prep_ms),
        ("attn_core", p.attn_core_ms),
        ("oproj",     p.oproj_ms),
        ("mlp_res",   p.mlp_res_ms),
        ("router",    p.router_ms),
        ("moe_w13",   p.moe_w13_ms),
        ("moe_q4a",   p.moe_q4a_ms),
        ("moe_w2",    p.moe_w2_ms),
        ("post_moe",  p.post_moe_ms),
        ("head",      p.head_ms),
    ];
    for (name, ms) in items {
        println!("  {:12} {:7.3} ms  ({:5.1}%)", name, ms, 100.0 * ms / p.total_ms);
    }
}

fn cmd_bench(eng: &InkEngine, n_steps: usize, tier_filter: Option<u32>, use_w12: u32, head_mode: u32, t_cnt: usize) {
    let configs: &[(&str, u32, u32)] = &[
        ("T1a M3 Single-Enc (auto)",     0, 0),
        ("T1b M4 Unified Enc (auto)",    1, 0),
        ("T2b Dyn-ICB MoE (auto)",       2, 0),
        ("T3-Hyb Persistent (G=def)",    3, eng.info.default_grid),
        ("T1a M3 Single-Enc (G=def)",    0, eng.info.default_grid),
    ];

    let batch_toks = [371, 150409, 171960, 149878, 150744, 169292, 150377, 149880];
    println!("=== Inkling 2 Mini Decode Benchmark (T={}, N={}, w12={}, head_mode={}) ===", t_cnt, n_steps, use_w12, head_mode);
    println!("{:28} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
             "Tier / Config", "Wall ms", "GPU ms", "Wall t/s", "GPU t/s", "AvgSurv");
    println!("{}", "-".repeat(86));

    for &(label, tier, grid) in configs {
        if let Some(tf) = tier_filter {
            if tier != tf { continue; }
        }
        eng.reset();
        // Warmup 4 steps
        let mut cur = 1775i32;
        let mut pos = 0i32;
        for _ in 0..4 {
            let sl: &[i32] = if t_cnt == 1 { std::slice::from_ref(&cur) } else { &batch_toks[..t_cnt] };
            let r = eng.step_linear(tier, sl, pos, grid, use_w12, head_mode, 1, 1, 0.0, 0, None);
            assert_eq!(r.timed_out, 0, "timeout on warmup {}", label);
            cur = r.out_greedy[t_cnt - 1];
            pos += t_cnt as i32;
        }
        let mut wall_sum = 0.0f64;
        let mut gpu_sum = 0.0f64;
        let mut surv_sum = 0u64;
        for _ in 0..n_steps {
            let sl: &[i32] = if t_cnt == 1 { std::slice::from_ref(&cur) } else { &batch_toks[..t_cnt] };
            let r = eng.step_linear(tier, sl, pos, grid, use_w12, head_mode, 1, 1, 0.0, 0, None);
            assert_eq!(r.timed_out, 0, "timeout on {}", label);
            assert_eq!(r.cmd_status, 4, "bad cmd_status {} on {}", r.cmd_status, label);
            wall_sum += r.wall_ms;
            gpu_sum += r.gpu_ms;
            surv_sum += r.surv_count as u64;
            cur = r.out_greedy[t_cnt - 1];
            pos += t_cnt as i32;
        }
        let wm = wall_sum / n_steps as f64;
        let gm = gpu_sum / n_steps as f64;
        println!(
            "{:28} | {:9.3} | {:9.3} | {:9.2} | {:9.2} | {:8.1}",
            label, wm, gm, (t_cnt as f64 * 1000.0) / wm, (t_cnt as f64 * 1000.0) / gm, surv_sum as f64 / n_steps as f64
        );
    }
}

fn cmd_draftbench(eng: &mut InkEngine, golden_path: &str, iters: u32, t3_grid: u32) {
    let cases = load_golden(golden_path);
    let c = cases.iter().find(|x| x.name == "code").unwrap_or(&cases[0]);
    eng.reset_mut();
    let first = eng.prefill(&c.prompt_ids, 1, 2, 0.0, 42, true);

    let mut args = InkDraftArgs::default();
    args.n_valid = 0;
    args.do_draft = 1;
    args.anchor = first.greedy;
    args.l_pos = eng.pos as i32;
    args.ndraft = 7;
    args.tree_mode = 0; // pure 7-step chain for clean SLC measurement
    args.tau_branch = 0.08;
    args.tau_early = 0.0; // force ALL 7 steps so all tiers do identical 7x 29.6 MB SLC work!
    args.temp = 0.0;
    args.seed = 42;

    let b = unsafe { ink_dspark_bench_markov(eng.ctx, &args, iters, t3_grid) };
    println!("\n=== REGIME B: SLC-Resident 29.6 MB DSpark 7-Step M_fp4 Markov Benchmark (case={}, iters={}) ===", c.name, iters);
    println!(
        "  Full DSpark (3 NVFP4 layers + unembed_q4 + 7-step Markov): wall={:.3} ms | gpu={:.3} ms",
        b.full_draft_wall_ms, b.full_draft_gpu_ms
    );
    println!("  Stage 4 ONLY (7 steps x 29.6 MB M_fp4 + bvec + base = 216 MB SLC traffic, 28 barriers):");
    println!("  {:32} | {:>9} | {:>9} | {:>10} | {:>8}", "Tier", "Wall ms", "GPU ms", "Eff BW", "Diffs");
    println!("  {}", "-".repeat(80));
    let total_mb = 7.0 * 30.8; // 25.6 + 3.2 + 0.8 + 0.8 + 0.4 MB per step
    println!(
        "  {:32} | {:9.3} | {:9.3} | {:7.1} GB/s | {:>8}",
        "T1a M3 Standalone (G=240)", b.t1a_wall_ms, b.t1a_gpu_ms, total_mb / b.t1a_gpu_ms, "ref"
    );
    println!(
        "  {:32} | {:>9} | {:9.3} | {:7.1} GB/s | {:>8}",
        format!("T1a M3 Standalone (G={})", b.t3_grid), "-", b.t1a_matched_gpu_ms, total_mb / b.t1a_matched_gpu_ms, "0"
    );
    println!(
        "  {:32} | {:9.3} | {:9.3} | {:7.1} GB/s | {:>8}",
        "T1b M4 Unified Enc (G=240)", b.t1b_wall_ms, b.t1b_gpu_ms, total_mb / b.t1b_gpu_ms, b.diffs_t1b
    );
    println!(
        "  {:32} | {:9.3} | {:9.3} | {:7.1} GB/s | {:>8} (to={})",
        format!("T3 Persistent SLC (G={})", b.t3_grid), b.t3_wall_ms, b.t3_gpu_ms, total_mb / b.t3_gpu_ms, b.diffs_t3, b.t3_timed_out
    );
    println!(
        "  T3 vs T1a speedup: {:.2}x wall | {:.2}x GPU | T3 vs T1b: {:.2}x wall | {:.2}x GPU",
        b.t1a_wall_ms / b.t3_wall_ms,
        b.t1a_gpu_ms / b.t3_gpu_ms,
        b.t1b_wall_ms / b.t3_wall_ms,
        b.t1b_gpu_ms / b.t3_gpu_ms
    );
    print!("  Proposed 7 drafts (n_a={}): ", b.n_a);
    for k in 0..(b.n_a as usize).min(7) {
        print!("({},{:.2}) ", b.tok_a[k], b.prob_a[k]);
    }
    println!();
    assert_eq!(b.diffs_t1b, 0, "DSpark T1b Markov parity FAILED!");
    assert_eq!(b.diffs_t3, 0, "DSpark T3 Persistent Markov parity FAILED!");
    assert_eq!(b.t3_timed_out, 0, "DSpark T3 Persistent timed out!");
}

fn cmd_speccheck(eng: &mut InkEngine, golden_path: &str, max_toks: usize, only: Option<&str>) {
    let cases = load_golden(golden_path);
    println!("\n=== Exact Speculative Decoding Certification (speccheck, max_toks={}) ===", max_toks);
    let mut total_diffs = 0usize;

    for c in &cases {
        if let Some(f) = only {
            if !c.name.contains(f) { continue; }
        }
        for &(label, temp, seed) in &[("greedy(temp=0.0)", 0.0f32, 0u32), ("philox(temp=0.6)", 0.6f32, 42u32)] {
            // 1. Reference non-spec T=1 generation
            eng.reset_mut();
            let first_ref = eng.prefill(&c.prompt_ids, 1, 2, temp, seed, false);
            let mut ref_toks = Vec::with_capacity(max_toks);
            let mut cur = if temp > 0.0 { first_ref.sample } else { first_ref.greedy };
            ref_toks.push(cur);
            while ref_toks.len() < max_toks && cur != 2 {
                let r = eng.step_linear(eng.target_tier, &[cur], eng.pos as i32, 0, 1, 2, 1, 1, temp, seed, None);
                eng.pos += 1;
                cur = if temp > 0.0 { r.out_sample[0] } else { r.out_greedy[0] };
                ref_toks.push(cur);
            }

            // 2. Verify BOTH linear (--tree 0) AND 2-branch tree (--tree 1) speculative decoding!
            for &tree in &[false, true] {
                eng.reset_mut();
                let first_sp = eng.prefill(&c.prompt_ids, 1, 2, temp, seed, true);
                let first_id = if temp > 0.0 { first_sp.sample } else { first_sp.greedy };
                let mut ctrl = SpecController::new();
                let cfg = SpecConfig {
                    tree,
                    ..SpecConfig::default()
                };
                let (sp_toks, st) = ctrl.generate(eng, &c.prompt_ids, first_id, 2, max_toks, temp, seed, &cfg);
                let diffs = ref_toks.iter().zip(sp_toks.iter()).filter(|(a, b)| a != b).count()
                    + ref_toks.len().abs_diff(sp_toks.len());
                total_diffs += diffs;
                let acc_rate = if st.drafts_proposed > 0 {
                    100.0 * st.drafts_accepted as f64 / st.drafts_proposed as f64
                } else { 0.0 };
                let tok_per_step = st.tokens_emitted as f64 / st.steps.max(1) as f64;
                println!(
                    "  {:6} | {:16} | tree={} | diffs={}/{} | steps={:2} | tok/step={:.2} | acc={:4.1}% ({}/{}) | alt_hits={} comp={}",
                    c.name, label, if tree { 1 } else { 0 }, diffs, ref_toks.len(),
                    st.steps, tok_per_step, acc_rate, st.drafts_accepted, st.drafts_proposed,
                    st.alt_branch_hits, st.compactions
                );
                if diffs > 0 {
                    for (idx, (a, b)) in ref_toks.iter().zip(sp_toks.iter()).enumerate() {
                        if a != b {
                            eprintln!("    FIRST DIFF at step {}: ref={} spec={}", idx, a, b);
                            break;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(total_diffs, 0, "speccheck FAILED with {} diffs!", total_diffs);
    println!("  CERTIFIED: 0 / ALL token diffs across greedy & temp=0.6, linear & tree!");
}

fn cmd_specbench(eng: &mut InkEngine, golden_path: &str, max_toks: usize, temp: f32, only: Option<&str>) {
    let cases = load_golden(golden_path);
    println!("\n=== End-to-End Speculative Decoding Benchmark (M2 Max, max_toks={}, temp={:.1}) ===", max_toks, temp);
    println!(
        "{:8} | {:14} | {:>7} | {:>8} | {:>7} | {:>7} | {:>8} | {:>8} | {:>6}",
        "Case", "Mode", "Toks", "Wall s", "tok/s", "tok/stp", "Draft ms", "Ver ms", "Acc%"
    );
    println!("{}", "-".repeat(94));

    let seed = if temp > 0.0 { 42u32 } else { 0u32 };
    for c in &cases {
        if let Some(f) = only {
            if !c.name.contains(f) { continue; }
        }
        // Mode 0: No-Spec T=1 baseline
        {
            eng.reset_mut();
            let first = eng.prefill(&c.prompt_ids, 1, 2, temp, seed, false);
            let mut cur = if temp > 0.0 { first.sample } else { first.greedy };
            let mut n_toks = 1usize;
            let t0 = Instant::now();
            while n_toks < max_toks && cur != 2 {
                let r = eng.step_linear(eng.target_tier, &[cur], eng.pos as i32, 0, 1, 2, 1, 1, temp, seed, None);
                eng.pos += 1;
                cur = if temp > 0.0 { r.out_sample[0] } else { r.out_greedy[0] };
                n_toks += 1;
            }
            let wall = t0.elapsed().as_secs_f64();
            let gen_toks = n_toks.saturating_sub(1);
            println!(
                "{:8} | {:14} | {:7} | {:8.3} | {:7.2} | {:7.2} | {:8.2} | {:8.2} | {:6}",
                c.name, "No-Spec (T=1)", gen_toks, wall, gen_toks as f64 / wall, 1.00, 0.0,
                (wall * 1e3) / gen_toks.max(1) as f64, "-"
            );
        }

        // Mode 1: Linear DSpark + 6-gram (--tree 0) & Mode 2: Tree DSpark + 6-gram (--tree 1)
        for &(mlabel, tree, fixed_k) in &[
            ("Spec Dyn Lin", false, 0usize),
            ("Spec Dyn Tree", true, 0usize),
            ("Spec Fixed K=7", false, 7usize),
        ] {
            eng.reset_mut();
            let first = eng.prefill(&c.prompt_ids, 1, 2, temp, seed, true);
            let first_id = if temp > 0.0 { first.sample } else { first.greedy };
            let mut ctrl = SpecController::new();
            let cfg = SpecConfig {
                tree,
                fixed_k,
                ..SpecConfig::default()
            };
            let t0 = Instant::now();
            let (gen, st) = ctrl.generate(eng, &c.prompt_ids, first_id, 2, max_toks, temp, seed, &cfg);
            let wall = t0.elapsed().as_secs_f64();
            let gen_toks = gen.len().saturating_sub(1);
            let acc_pct = if st.drafts_proposed > 0 {
                100.0 * st.drafts_accepted as f64 / st.drafts_proposed as f64
            } else { 0.0 };
            println!(
                "{:8} | {:14} | {:7} | {:8.3} | {:7.2} | {:7.2} | {:8.2} | {:8.2} | {:5.1}%",
                c.name,
                mlabel,
                gen_toks,
                wall,
                gen_toks as f64 / wall,
                st.tokens_emitted as f64 / st.steps.max(1) as f64,
                st.draft_time_ms / st.steps.max(1) as f64,
                st.verify_time_ms / st.steps.max(1) as f64,
                acc_pct
            );
        }
    }
}

fn cmd_steptime(eng: &InkEngine, tier: u32, use_w12: u32, head_mode: u32) {
    println!("=== Batch Verify Step-Time Curve T=1..8 (tier={}, w12={}, head_mode={}) ===", tier, use_w12, head_mode);
    let toks = [371, 150409, 171960, 149878, 150744, 169292, 150377, 149880];
    for t_cnt in 1..=8usize {
        eng.reset();
        for p in 0..16i32 {
            eng.step_linear(tier, &[100 + p], p, 0, use_w12, 0, 1, 1, 0.0, 0, None);
        }
        // Warmup 1
        eng.step_linear(tier, &toks[..t_cnt], 16, 0, use_w12, head_mode, 1, 1, 0.0, 0, None);
        let iters = 8;
        let mut ws = 0.0;
        let mut gs = 0.0;
        for i in 0..iters {
            let r = eng.step_linear(tier, &toks[..t_cnt], 16 + (i * t_cnt) as i32, 0, use_w12, head_mode, 1, 1, 0.0, 0, None);
            assert_eq!(r.timed_out, 0);
            ws += r.wall_ms;
            gs += r.gpu_ms;
        }
        let wm = ws / iters as f64;
        let gm = gs / iters as f64;
        println!(
            "  T={} | wall={:6.2} ms | gpu={:6.2} ms | ms/tok(all acc)={:5.2} ms ({:6.1} tok/s ceiling)",
            t_cnt, wm, gm, wm / t_cnt as f64, (t_cnt as f64 * 1000.0) / wm
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: inkling-mk <check|parity|profile|bench|steptime|draftbench|speccheck|specbench> [options]");
        eprintln!("  --model <dir>       default: models/Inkling-2-Mini");
        eprintln!("  --golden <path>     default: ../inkling-2-mini-engine/refs/kuroshio/tests/oracle/golden.json");
        eprintln!("  --tier <0..3>       0=M3, 1=M4, 2=DynICB, 3=Persistent");
        eprintln!("  --w12 <0|1>         build & use FP16-SWAR W12 attention (default 1)");
        eprintln!("  --head <1|2>        1=Full BF16, 2=Certified 2-Stage INT4+BF16 (default 2)");
        eprintln!("  --steps <N>         number of steps/tokens for bench/parity/speccheck/specbench (default 32)");
        eprintln!("  --only <case>       filter golden case name");
        eprintln!("  --t <1..8>          batch size for profile/bench (default 1)");
        eprintln!("  --temp <f32>        sampling temperature for specbench (default 0.0)");
        eprintln!("  --grid <G>          grid override for draftbench T3 persistent");
        eprintln!("  --mk-tier <0|1|3>   DSpark Markov tier for specbench/speccheck (default 3)");
        std::process::exit(1);
    }

    let cmd = args[1].as_str();
    let mut model_dir = "models/Inkling-2-Mini".to_string();
    let mut golden_path = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/inkling_golden.json").to_string();
    let mut tier: Option<u32> = None;
    let mut use_w12: u32 = 1;
    let mut head_mode: u32 = 2;
    let mut act_quant: u32 = 1;
    let mut stack_bf16: u32 = 1;
    let mut steps: usize = 32;
    let mut only: Option<String> = None;
    let mut t_cnt: usize = 1;
    let mut temp: f32 = 0.0;
    let mut grid_ov: u32 = 0;
    let mut mk_tier: u32 = 3;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--model"      => { model_dir = args[i + 1].clone(); i += 2; }
            "--golden"     => { golden_path = args[i + 1].clone(); i += 2; }
            "--tier"       => { tier = Some(args[i + 1].parse().unwrap()); i += 2; }
            "--w12"        => { use_w12 = args[i + 1].parse().unwrap(); i += 2; }
            "--head"       => { head_mode = args[i + 1].parse().unwrap(); i += 2; }
            "--act-quant"  => { act_quant = args[i + 1].parse().unwrap(); i += 2; }
            "--stack-bf16" => { stack_bf16 = args[i + 1].parse().unwrap(); i += 2; }
            "--steps"      => { steps = args[i + 1].parse().unwrap(); i += 2; }
            "--only"       => { only = Some(args[i + 1].clone()); i += 2; }
            "--t"          => { t_cnt = args[i + 1].parse().unwrap(); i += 2; }
            "--temp"       => { temp = args[i + 1].parse().unwrap(); i += 2; }
            "--grid"       => { grid_ov = args[i + 1].parse().unwrap(); i += 2; }
            "--mk-tier"    => { mk_tier = args[i + 1].parse().unwrap(); i += 2; }
            other => { eprintln!("unknown arg: {}", other); std::process::exit(1); }
        }
    }

    let needs_dspark = matches!(cmd, "draftbench" | "speccheck" | "specbench");
    let build_w12 = cmd == "parity" || use_w12 != 0;
    let build_2stage = cmd == "parity" || head_mode == 2 || needs_dspark;
    let verify_w12 = cmd == "parity" || cmd == "check";

    let mut eng = InkEngine::open(&model_dir, 4096, build_w12, build_2stage, verify_w12);
    if let Some(t) = tier {
        eng.target_tier = t;
    }
    eng.markov_tier = mk_tier;
    if needs_dspark {
        eng.init_dspark(&model_dir);
    }
    match cmd {
        "check"      => cmd_check(&eng, &golden_path, tier.unwrap_or(0), use_w12, act_quant, stack_bf16, only.as_deref()),
        "parity"     => cmd_parity(&eng, &golden_path, steps),
        "profile"    => cmd_profile(&eng, use_w12, head_mode, t_cnt),
        "bench"      => cmd_bench(&eng, steps, tier, use_w12, head_mode, t_cnt),
        "steptime"   => cmd_steptime(&eng, tier.unwrap_or(0), use_w12, head_mode),
        "draftbench" => cmd_draftbench(&mut eng, &golden_path, steps as u32, grid_ov),
        "speccheck"  => cmd_speccheck(&mut eng, &golden_path, steps, only.as_deref()),
        "specbench"  => cmd_specbench(&mut eng, &golden_path, steps, temp, only.as_deref()),
        other        => { eprintln!("unknown cmd: {}", other); std::process::exit(1); }
    }
}
