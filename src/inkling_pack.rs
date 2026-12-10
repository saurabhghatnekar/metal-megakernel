//! Zero-copy Inkling 2 Mini loader + 2-slice mmap splitter (bypassing M2 Max's 18.72 GiB
//! MTLDevice.maxBufferLength) + optional FP16-SWAR Lossless W12 attention packer +
//! Certified Group-32 INT4 LM Head builder. Zero external crates.
use crate::safetensors::MmapSafetensors;
use std::time::Instant;

pub const INK_NL: usize = 24;
pub const INK_NVIS: usize = 48;
pub const INK_D: usize = 2304;
pub const INK_NE: usize = 128;
pub const INK_V0: usize = 200_058;
pub const INK_MAX_T: usize = 8;
pub const INK_W1_TAG: u64 = 1u64 << 63;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkLayerDesc {
    pub wq: u64,
    pub wr: u64,
    pub gate: u64,
    pub sink: u64,
    pub wk: u64,
    pub wv: u64,
    pub k_sconv_proj: u64,
    pub v_sconv_proj: u64,
    pub wo: u64,

    pub wq_w12_u32: u64,
    pub wr_w12_u32: u64,
    pub gate_w12_u32: u64,
    pub wk_w12_u32: u64,
    pub wv_w12_u32: u64,
    pub wo_w12_u32: u64,
    pub wq_rp_u32: u64,
    pub wr_rp_u32: u64,
    pub gate_rp_u32: u64,
    pub wk_rp_u32: u64,
    pub wv_rp_u32: u64,
    pub wo_rp_u32: u64,

    pub q_scale: u64,
    pub r_scale: u64,
    pub rel_proj: u64,
    pub k_sconv_w: u64,
    pub v_sconv_w: u64,
    pub attn_sconv_w: u64,
    pub mlp_sconv_w: u64,
    pub attn_norm: [u64; 3],
    pub mlp_norm: u64,

    pub attn_q_f32: u64,
    pub mlp_q_f32: u64,
    pub msg_q_f32: [u64; 4],

    pub ctl_down: [u64; 4],
    pub ctl_gain: [u64; 4],
    pub ctl_forget: [u64; 4],

    pub router_w: u64,
    pub router_b: u64,
    pub w13_w: u64,
    pub w13_s: u64,
    pub w2_w: u64,
    pub w2_s: u64,

    pub w13_outer_f32: u64,
    pub w2_outer_f32: u64,

    pub is_global: u32,
    pub is_fp8: u32,
    pub _pad: [u32; 2],
}

impl Default for InkLayerDesc {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkVisitMeta {
    pub layer: u32,
    pub pass: u32,
    pub is_global: u32,
    pub is_first: u32,
    pub kv_idx: u32,
    pub bank_base: u32,
    pub tap_idx: i32,
    pub next_layer: u32,
    pub next_looped: u32,
    pub next_global: u32,
    pub next_restart: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkModelDesc {
    pub embed: u64,
    pub embed_norm: u64,
    pub final_norm: u64,
    pub unembed: u64,
    pub output_q_f32: u64,

    pub max_ctx: u32,
    pub grid_size: u32,
    pub max_spin: u32,
    pub use_w12: u32,
    pub head_mode: u32,
    pub act_quant: u32,
    pub stack_bf16: u32,
    pub write_logits: u32,

    pub layers: [InkLayerDesc; INK_NL],
    pub visits: [InkVisitMeta; INK_NVIS],
}

impl Default for InkModelDesc {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkStepRow {
    pub pos: i32,
    pub tok: i32,
    pub kv_slot: i32,
    pub lag1: i32,
    pub lag2: i32,
    pub lag3: i32,
    pub anc_mask: u32,
    pub ctx_before: i32,
    pub temp: f32,
    pub seed: u32,
    pub _pad: [u32; 2],
}

pub struct PackedInkling {
    pub md: InkModelDesc,
    pub w0_off: usize,
    pub w0_len: usize,
    pub w1_off: usize,
    pub w1_len: usize,
    pub f32_consts: Vec<f32>,
    pub w12_data: Vec<u32>,
    pub w12_rp: Vec<u32>,
    pub w12_patch: Vec<u32>,
    pub head_q4: Vec<u32>,
    pub head_scales: Vec<u16>,
    pub head_err: Vec<f32>,
    pub w12_total_weights: usize,
    pub w12_total_outliers: usize,
    pub w12_bit_diffs: usize,
    pub pack_ms: f64,
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline(always)]
fn f32_to_f16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let hexp = exp - 127 + 15;
    if hexp >= 31 {
        return sign | 0x7BFF;
    }
    if hexp <= 0 {
        if hexp < -10 {
            return sign;
        }
        let m = mant | 0x800000;
        let shift = (14 - hexp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let lsb = (m >> shift) & 1;
        let rounded = (m + half_bit - 1 + lsb) >> shift;
        return sign | (rounded as u16);
    }
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0FFF + lsb;
    if rounded >= 0x800000 {
        let h2 = hexp + 1;
        if h2 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((h2 as u16) << 10);
    }
    sign | ((hexp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fexp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | fexp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F800000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline(always)]
fn w12_pair_decode_u32(v: u32) -> (u32, u32) {
    let h2 = ((v & 0x0800_0800u32) << 4) | ((v & 0x07FF_07FFu32) << 3);
    let f0 = f16_to_f32((h2 & 0xFFFF) as u16).to_bits();
    let f1 = f16_to_f32((h2 >> 16) as u16).to_bits();
    (f0, f1)
}

#[inline(always)]
fn w12_extract_d(a: u32, b: u32, c: u32) -> u32 {
    ((a >> 12) & 0x0000_000F)
        | ((a >> 24) & 0x0000_00F0)
        | ((b >> 4) & 0x0000_0F00)
        | ((b >> 12) & 0x000F_0000)
        | ((c << 8) & 0x00F0_0000)
        | ((c >> 4) & 0x0F00_0000)
}

struct PackedW12Mat {
    w12: Vec<u32>,
    row_ptr: Vec<u32>,
    patches: Vec<u32>,
    bit_diffs: usize,
}

fn pack_bf16_w12(raw: &[u8], rows: usize, cols: usize, verify: bool) -> PackedW12Mat {
    assert_eq!(cols % 256, 0);
    assert_eq!(raw.len(), rows * cols * 2);
    let n_blks = cols / 256;
    let words_per_row = n_blks * 96;
    let mut w12 = vec![0u32; rows * words_per_row];
    let mut row_ptr = Vec::with_capacity(rows + 1);
    let mut patches = Vec::new();
    let mut bit_diffs = 0usize;

    row_ptr.push(0u32);
    for r in 0..rows {
        let row_b = &raw[r * cols * 2..(r + 1) * cols * 2];
        let row_out = &mut w12[r * words_per_row..(r + 1) * words_per_row];
        for blk in 0..n_blks {
            let blk_out = &mut row_out[blk * 96..(blk + 1) * 96];
            for lane in 0..32usize {
                let c_base = blk * 256 + lane * 8;
                let mut u = [0u32; 8];
                let mut exp_f32 = [0u32; 8];
                for j in 0..8usize {
                    let col = c_base + j;
                    let raw_u = u16::from_le_bytes([row_b[col * 2], row_b[col * 2 + 1]]);
                    let exp = ((raw_u >> 7) & 0xFF) as u32;
                    if (113..=127).contains(&exp) {
                        let sign = ((raw_u >> 15) & 1) as u32;
                        let e4 = exp - 112;
                        let mant = (raw_u & 0x7F) as u32;
                        u[j] = (sign << 11) | (e4 << 7) | mant;
                        exp_f32[j] = (raw_u as u32) << 16;
                    } else {
                        u[j] = 0;
                        exp_f32[j] = 0;
                        patches.push(((raw_u as u32) << 16) | (col as u32));
                    }
                }
                let wa = u[0] | (u[1] << 16) | ((u[6] & 0xF) << 12) | (((u[6] >> 4) & 0xF) << 28);
                let wb = u[2] | (u[3] << 16) | (((u[6] >> 8) & 0xF) << 12) | ((u[7] & 0xF) << 28);
                let wc = u[4] | (u[5] << 16) | (((u[7] >> 4) & 0xF) << 12) | (((u[7] >> 8) & 0xF) << 28);
                blk_out[lane] = wa;
                blk_out[32 + lane] = wb;
                blk_out[64 + lane] = wc;

                if verify {
                    let wd = w12_extract_d(wa, wb, wc);
                    let (d0, d1) = w12_pair_decode_u32(wa);
                    let (d2, d3) = w12_pair_decode_u32(wb);
                    let (d4, d5) = w12_pair_decode_u32(wc);
                    let (d6, d7) = w12_pair_decode_u32(wd);
                    let dec = [d0, d1, d2, d3, d4, d5, d6, d7];
                    for j in 0..8 {
                        if dec[j] != exp_f32[j] {
                            bit_diffs += 1;
                        }
                    }
                }
            }
        }
        row_ptr.push(patches.len() as u32);
    }
    PackedW12Mat { w12, row_ptr, patches, bit_diffs }
}

fn pack_head_g32_int4(raw_bytes: &[u8], rows: usize, cols: usize) -> (Vec<u32>, Vec<u16>, Vec<f32>) {
    assert_eq!(cols, INK_D);
    let ng = cols / 32; // 72 groups of 32 weights
    let u32_per_row = ng * 4; // 288 u32s
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
    let mut head_q4 = vec![0u32; rows * u32_per_row];
    let mut head_scales = vec![0u16; rows * ng];
    let mut head_err = vec![0.0f32; rows];

    let chunk_rows = (rows + n_threads - 1) / n_threads;
    std::thread::scope(|sc| {
        let mut q4_rest = head_q4.as_mut_slice();
        let mut sc_rest = head_scales.as_mut_slice();
        let mut er_rest = head_err.as_mut_slice();
        let mut r_start = 0usize;

        for _ in 0..n_threads {
            if r_start >= rows {
                break;
            }
            let r_cnt = (rows - r_start).min(chunk_rows);
            let (q4_sl, q4_next) = q4_rest.split_at_mut(r_cnt * u32_per_row);
            let (sc_sl, sc_next) = sc_rest.split_at_mut(r_cnt * ng);
            let (er_sl, er_next) = er_rest.split_at_mut(r_cnt);
            q4_rest = q4_next;
            sc_rest = sc_next;
            er_rest = er_next;
            let bytes_sl = &raw_bytes[r_start * cols * 2..(r_start + r_cnt) * cols * 2];
            r_start += r_cnt;

            sc.spawn(move || {
                let mut vals = [0.0f32; 32];
                for r in 0..r_cnt {
                    let rb = &bytes_sl[r * cols * 2..(r + 1) * cols * 2];
                    let qrow = &mut q4_sl[r * u32_per_row..(r + 1) * u32_per_row];
                    let srow = &mut sc_sl[r * ng..(r + 1) * ng];
                    let mut err_sq = 0.0f64;

                    for g in 0..ng {
                        let mut amax = 0.0f32;
                        for j in 0..32usize {
                            let idx = (g * 32 + j) * 2;
                            let v = bf16_to_f32(u16::from_le_bytes([rb[idx], rb[idx + 1]]));
                            vals[j] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let raw_scale = (amax / 7.0f32).max(1e-7f32);
                        let s_f16 = f32_to_f16_rne(raw_scale);
                        srow[g] = s_f16;
                        let s = f16_to_f32(s_f16).max(1e-7f32);
                        let inv_s = 1.0f32 / s;

                        for u in 0..4usize {
                            let mut word = 0u32;
                            for k in 0..8usize {
                                let v = vals[u * 8 + k];
                                let q = (v * inv_s).round().clamp(-7.0, 7.0) as i32;
                                let nib = (q + 8) as u32;
                                word |= nib << (k * 4);
                                let diff = (v as f64) - ((q as f64) * (s as f64));
                                err_sq += diff * diff;
                            }
                            qrow[g * 4 + u] = word;
                        }
                    }
                    er_sl[r] = (err_sq.sqrt() as f32) * 1.0002f32 + 1e-5f32;
                }
            });
        }
    });

    (head_q4, head_scales, head_err)
}

fn read_f32_or_bf16_vec(st: &MmapSafetensors, name: &str, scale: f32) -> Result<Vec<f32>, String> {
    let info = st.get(name)?;
    let raw = st.slice(name)?;
    let mut out = Vec::new();
    match info.dtype.as_str() {
        "F32" => {
            out.reserve(raw.len() / 4);
            for ch in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out.push(v * scale);
            }
        }
        "BF16" => {
            out.reserve(raw.len() / 2);
            for ch in raw.chunks_exact(2) {
                let b = u16::from_le_bytes([ch[0], ch[1]]);
                out.push(bf16_to_f32(b) * scale);
            }
        }
        dt => return Err(format!("unexpected dtype {} for {}", dt, name)),
    }
    Ok(out)
}

fn build_visit_table() -> [InkVisitMeta; INK_NVIS] {
    let mut pairs = [(0u32, 0u32); INK_NVIS];
    let mut idx = 0usize;
    for l in 0..6u32 {
        pairs[idx] = (l, 0);
        idx += 1;
    }
    for p in 0..3u32 {
        for l in 6..18u32 {
            pairs[idx] = (l, p);
            idx += 1;
        }
    }
    for l in 18..24u32 {
        pairs[idx] = (l, 0);
        idx += 1;
    }
    assert_eq!(idx, INK_NVIS);

    let is_glob = |l: u32| matches!(l, 5 | 11 | 17 | 23);
    let mut out = [InkVisitMeta::default(); INK_NVIS];
    let mut loc_k = 0u32;
    let mut glb_k = 0u32;

    for v in 0..INK_NVIS {
        let (l, p) = pairs[v];
        let g = is_glob(l);
        let kv_idx = if g {
            let k = glb_k;
            glb_k += 1;
            k
        } else {
            let k = loc_k;
            loc_k += 1;
            k
        };
        let tap_idx = match v {
            5 => 0,
            23 => 1,
            41 => 2,
            _ => -1,
        };
        let (nl, np) = if v + 1 < INK_NVIS { pairs[v + 1] } else { (0, 0) };
        let next_restart = (v + 1 < INK_NVIS && nl == 6 && np > 0) as u32;
        out[v] = InkVisitMeta {
            layer: l,
            pass: p,
            is_global: g as u32,
            is_first: (l % 6 == 0) as u32,
            kv_idx,
            bank_base: if p == 1 { 2 } else if p == 2 { 4 } else { 0 },
            tap_idx,
            next_layer: nl,
            next_looped: (np > 0) as u32,
            next_global: is_glob(nl) as u32,
            next_restart,
            _pad: 0,
        };
    }
    assert_eq!(loc_k, 40);
    assert_eq!(glb_k, 8);
    out
}

pub fn load_and_pack_inkling(
    st: &MmapSafetensors,
    build_w12: bool,
    build_2stage_head: bool,
    verify_w12: bool,
) -> Result<PackedInkling, String> {
    let t0 = Instant::now();
    let page = 16384usize;

    // Split mmap cleanly into two page-aligned zero-copy Metal buffers strictly under 18.72 GiB!
    // Choose w0_end <= 14 GiB; find minimum data_start of any tensor that ends > 14 GiB!
    let split_target = 14usize * 1024 * 1024 * 1024;
    let (w0_len, w1_off, w1_len) = if st.mapped_len <= split_target {
        (st.mapped_len, 0usize, 0usize)
    } else {
        let mut min_hi_start = st.file_len;
        for info in st.tensors.values() {
            if info.data_start + info.data_len > split_target && info.data_start < min_hi_start {
                min_hi_start = info.data_start;
            }
        }
        let w1_start = min_hi_start & !(page - 1);
        let w0_sz = (split_target + page - 1) & !(page - 1);
        let w1_sz = st.mapped_len - w1_start;
        assert!(w0_sz <= 18usize * 1024 * 1024 * 1024, "w0 exceeds maxBufferLength");
        assert!(w1_sz <= 18usize * 1024 * 1024 * 1024, "w1 exceeds maxBufferLength");
        (w0_sz, w1_start, w1_sz)
    };

    let tag_off = |name: &str| -> Result<u64, String> {
        let info = st.get(name)?;
        if info.data_start + info.data_len <= w0_len {
            Ok(info.data_start as u64)
        } else {
            assert!(
                info.data_start >= w1_off && info.data_start + info.data_len <= w1_off + w1_len,
                "tensor {} [{}, {}) straddles W0/W1 split!",
                name,
                info.data_start,
                info.data_start + info.data_len
            );
            Ok(INK_W1_TAG | ((info.data_start - w1_off) as u64))
        }
    };

    let mut md = InkModelDesc::default();
    md.visits = build_visit_table();

    let mut f32_consts: Vec<f32> = Vec::with_capacity(512 * 1024);
    let mut push_f32 = |v: &[f32]| -> u64 {
        let off = f32_consts.len() as u64;
        f32_consts.extend_from_slice(v);
        off
    };

    let inv48 = 1.0f32 / 48.0f32;
    md.embed = tag_off("model.llm.embed.weight")?;
    md.embed_norm = tag_off("model.llm.embed_norm.weight")?;
    md.final_norm = tag_off("model.llm.norm.weight")?;
    md.unembed = tag_off("model.llm.unembed.weight")?;
    md.output_q_f32 = push_f32(&read_f32_or_bf16_vec(st, "model.llm.attn_res.output_query", inv48)?);

    let cross_a = read_f32_or_bf16_vec(st, "model.llm.middle_cycle_cross_pass_queries", inv48)?;
    let cross_kv = read_f32_or_bf16_vec(st, "model.llm.middle_cycle_cross_pass_kv_queries", inv48)?;
    assert_eq!(cross_a.len(), 12 * 2 * INK_D);
    assert_eq!(cross_kv.len(), 12 * 2 * INK_D);

    for l in 0..INK_NL {
        let p = format!("model.llm.layers.{}.", l);
        let is_global = matches!(l, 5 | 11 | 17 | 23);
        let is_fp8 = st.get(&format!("{}mlp.experts.w13_weight", p))?.dtype == "F8_E4M3";
        let mut ld = InkLayerDesc::default();
        ld.is_global = is_global as u32;
        ld.is_fp8 = is_fp8 as u32;

        ld.wq = tag_off(&format!("{}attn.wq_du.weight", p))?;
        ld.wr = tag_off(&format!("{}attn.wr_du.weight", p))?;
        ld.gate = tag_off(&format!("{}attn.gate_attn.weight", p))?;
        ld.sink = tag_off(&format!("{}attn.attn_sink_proj.weight", p))?;
        ld.wk = tag_off(&format!("{}attn.wk_dv.weight", p))?;
        ld.wv = tag_off(&format!("{}attn.wv_dv.weight", p))?;
        ld.wo = tag_off(&format!("{}attn.wo_ud.weight", p))?;

        ld.q_scale = tag_off(&format!("{}attn.q_l2_clip.scale", p))?;
        ld.r_scale = tag_off(&format!("{}attn.rel_l2_clip.scale", p))?;
        ld.rel_proj = tag_off(&format!("{}attn.rel_logits_proj.proj", p))?;
        ld.attn_sconv_w = tag_off(&format!("{}attn_sconv.weight", p))?;
        ld.mlp_sconv_w = tag_off(&format!("{}mlp_sconv.weight", p))?;
        ld.mlp_norm = tag_off(&format!("{}mlp_norm.weight", p))?;

        if is_global {
            ld.k_sconv_w = tag_off(&format!("{}attn.k_sconv.static_w", p))?;
            ld.v_sconv_w = tag_off(&format!("{}attn.v_sconv.static_w", p))?;
            ld.k_sconv_proj = tag_off(&format!("{}attn.k_sconv.weight_proj", p))?;
            ld.v_sconv_proj = tag_off(&format!("{}attn.v_sconv.weight_proj", p))?;
            ld.attn_norm[0] = tag_off(&format!("{}q_input_norm.weight", p))?;
            ld.attn_norm[1] = tag_off(&format!("{}k_input_norm.weight", p))?;
            ld.attn_norm[2] = tag_off(&format!("{}v_input_norm.weight", p))?;
        } else {
            ld.k_sconv_w = tag_off(&format!("{}attn.k_sconv.weight", p))?;
            ld.v_sconv_w = tag_off(&format!("{}attn.v_sconv.weight", p))?;
            let an = tag_off(&format!("{}attn_norm.weight", p))?;
            ld.attn_norm = [an, an, an];
        }

        if l > 0 {
            let aq = read_f32_or_bf16_vec(st, &format!("model.llm.attn_res.attn_queries.{}", l - 1), inv48)?;
            ld.attn_q_f32 = push_f32(&aq);
        }
        let mq = read_f32_or_bf16_vec(st, &format!("model.llm.attn_res.mlp_queries.{}", l), inv48)?;
        ld.mlp_q_f32 = push_f32(&mq);

        if (6..18).contains(&l) {
            let j = l - 6;
            ld.msg_q_f32[0] = push_f32(&cross_a[(2 * j) * INK_D..(2 * j + 1) * INK_D]);
            ld.msg_q_f32[1] = push_f32(&cross_kv[(2 * j) * INK_D..(2 * j + 1) * INK_D]);
            ld.msg_q_f32[2] = push_f32(&cross_kv[(2 * j + 1) * INK_D..(2 * j + 2) * INK_D]);
            ld.msg_q_f32[3] = push_f32(&cross_a[(2 * j + 1) * INK_D..(2 * j + 2) * INK_D]);

            for (s, sname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                ld.ctl_down[s] = tag_off(&format!("{}controllers.{}.down_weight", p, sname))?;
                ld.ctl_gain[s] = tag_off(&format!("{}controllers.{}.gain_weight", p, sname))?;
                ld.ctl_forget[s] = tag_off(&format!("{}controllers.{}.forget_weight", p, sname))?;
            }
        }

        ld.router_w = tag_off(&format!("{}mlp.gate.weight", p))?;
        ld.router_b = tag_off(&format!("{}mlp.gate.bias", p))?;
        ld.w13_w = tag_off(&format!("{}mlp.experts.w13_weight", p))?;
        ld.w13_s = tag_off(&format!("{}mlp.experts.w13_weight_scale", p))?;
        ld.w2_w = tag_off(&format!("{}mlp.experts.w2_weight", p))?;
        ld.w2_s = tag_off(&format!("{}mlp.experts.w2_weight_scale", p))?;

        if !is_fp8 {
            let am13 = read_f32_or_bf16_vec(st, &format!("{}mlp.experts.w13_weight_amax", p), 1.0)?;
            let den13 = read_f32_or_bf16_vec(st, &format!("{}mlp.experts.w13_weight_outer_scale_denominator", p), 1.0)?[0];
            let am2 = read_f32_or_bf16_vec(st, &format!("{}mlp.experts.w2_weight_amax", p), 1.0)?;
            let den2 = read_f32_or_bf16_vec(st, &format!("{}mlp.experts.w2_weight_outer_scale_denominator", p), 1.0)?[0];
            let s13: Vec<f32> = am13.iter().map(|&a| a / den13).collect();
            let s2: Vec<f32> = am2.iter().map(|&a| a / den2).collect();
            assert_eq!(s13.len(), INK_NE);
            assert_eq!(s2.len(), INK_NE);
            ld.w13_outer_f32 = push_f32(&s13);
            ld.w2_outer_f32 = push_f32(&s2);
        }

        md.layers[l] = ld;
    }

    // Optional FP16-SWAR Lossless W12 for all 24 layers' attention projections (wq, wr, gate, wk, wv, wo)!
    let mut w12_data = Vec::new();
    let mut w12_rp = Vec::new();
    let mut w12_patch = Vec::new();
    let mut w12_total_weights = 0usize;
    let mut w12_total_outliers = 0usize;
    let mut w12_bit_diffs = 0usize;

    if build_w12 {
        struct AttnJob<'a> {
            wq: &'a [u8],
            wr: &'a [u8],
            gate: &'a [u8],
            wk: &'a [u8],
            wv: &'a [u8],
            wo: &'a [u8],
        }
        let jobs: Vec<AttnJob> = (0..INK_NL)
            .map(|l| {
                let p = format!("model.llm.layers.{}.attn.", l);
                AttnJob {
                    wq: st.slice(&format!("{}wq_du.weight", p)).unwrap(),
                    wr: st.slice(&format!("{}wr_du.weight", p)).unwrap(),
                    gate: st.slice(&format!("{}gate_attn.weight", p)).unwrap(),
                    wk: st.slice(&format!("{}wk_dv.weight", p)).unwrap(),
                    wv: st.slice(&format!("{}wv_dv.weight", p)).unwrap(),
                    wo: st.slice(&format!("{}wo_ud.weight", p)).unwrap(),
                }
            })
            .collect();

        let mut per_l: Vec<Option<[PackedW12Mat; 6]>> = (0..INK_NL).map(|_| None).collect();
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
        let chunk = (INK_NL + n_threads - 1) / n_threads;

        std::thread::scope(|sc| {
            let mut rest = per_l.as_mut_slice();
            let mut l0 = 0usize;
            for _ in 0..n_threads {
                if l0 >= INK_NL {
                    break;
                }
                let cnt = (INK_NL - l0).min(chunk);
                let (sl, next) = rest.split_at_mut(cnt);
                rest = next;
                let jsl = &jobs[l0..l0 + cnt];
                l0 += cnt;
                sc.spawn(move || {
                    for (dst, jb) in sl.iter_mut().zip(jsl.iter()) {
                        *dst = Some([
                            pack_bf16_w12(jb.wq, 3072, INK_D, verify_w12),
                            pack_bf16_w12(jb.wr, 384, INK_D, verify_w12),
                            pack_bf16_w12(jb.gate, 3072, INK_D, verify_w12),
                            pack_bf16_w12(jb.wk, 1024, INK_D, verify_w12),
                            pack_bf16_w12(jb.wv, 1024, INK_D, verify_w12),
                            pack_bf16_w12(jb.wo, INK_D, 3072, verify_w12),
                        ]);
                    }
                });
            }
        });

        let mut tot_w12 = 0usize;
        let mut tot_rp = 0usize;
        let mut tot_p = 0usize;
        for l in 0..INK_NL {
            for m in per_l[l].as_ref().unwrap().iter() {
                tot_w12 += m.w12.len();
                tot_rp += m.row_ptr.len();
                tot_p += m.patches.len();
                w12_bit_diffs += m.bit_diffs;
            }
        }
        w12_data.reserve(tot_w12);
        w12_rp.reserve(tot_rp);
        w12_patch.reserve(tot_p);
        w12_total_outliers = tot_p;
        w12_total_weights = INK_NL * ((3072 + 384 + 3072 + 1024 + 1024) * INK_D + INK_D * 3072);

        for l in 0..INK_NL {
            let mats = per_l[l].take().unwrap();
            let mut add = |m: PackedW12Mat| -> (u64, u64) {
                let wo = w12_data.len() as u64;
                let rpo = w12_rp.len() as u64;
                let pb = w12_patch.len() as u32;
                w12_data.extend_from_slice(&m.w12);
                for &rp in &m.row_ptr {
                    w12_rp.push(pb + rp);
                }
                w12_patch.extend_from_slice(&m.patches);
                (wo, rpo)
            };
            let [m0, m1, m2, m3, m4, m5] = mats;
            let (w, r) = add(m0); md.layers[l].wq_w12_u32 = w; md.layers[l].wq_rp_u32 = r;
            let (w, r) = add(m1); md.layers[l].wr_w12_u32 = w; md.layers[l].wr_rp_u32 = r;
            let (w, r) = add(m2); md.layers[l].gate_w12_u32 = w; md.layers[l].gate_rp_u32 = r;
            let (w, r) = add(m3); md.layers[l].wk_w12_u32 = w; md.layers[l].wk_rp_u32 = r;
            let (w, r) = add(m4); md.layers[l].wv_w12_u32 = w; md.layers[l].wv_rp_u32 = r;
            let (w, r) = add(m5); md.layers[l].wo_w12_u32 = w; md.layers[l].wo_rp_u32 = r;
        }
    }

    // Optional Certified Group-32 INT4 LM Head ([200058, 2304])
    let (head_q4, head_scales, head_err) = if build_2stage_head {
        let un_raw = st.slice("model.llm.unembed.weight")?;
        pack_head_g32_int4(&un_raw[..INK_V0 * INK_D * 2], INK_V0, INK_D)
    } else {
        (vec![0u32; 16], vec![0u16; 16], vec![0.0f32; 16])
    };

    if w12_data.is_empty() { w12_data.push(0); }
    if w12_rp.is_empty() { w12_rp.push(0); }
    if w12_patch.is_empty() { w12_patch.push(0); }

    Ok(PackedInkling {
        md,
        w0_off: 0,
        w0_len,
        w1_off,
        w1_len,
        f32_consts,
        w12_data,
        w12_rp,
        w12_patch,
        head_q4,
        head_scales,
        head_err,
        w12_total_weights,
        w12_total_outliers,
        w12_bit_diffs,
        pack_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}
