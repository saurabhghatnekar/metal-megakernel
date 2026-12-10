//! Zero-dependency multi-threaded loader & NVFP4 packer for Inkling 2 Mini's DSpark MTP drafter.
//! Drops `mtp.safetensors` mmap immediately after packing so peak UMA stays well below M2 Max's 24.96 GiB budget.

use crate::inkling_pack::{INK_D, INK_V0};
use crate::safetensors::MmapSafetensors;
use std::time::Instant;

pub const INK_DS_DH: usize = 128;
pub const INK_DS_DQ: usize = 3072;
pub const INK_DS_DKV: usize = 1024;
pub const INK_DS_DI: usize = 9216;
pub const INK_DS_MR: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkDraftMatDesc {
    pub w_off: u64,
    pub s_off: u64,
    pub outer: f32,
    pub rows: u32,
    pub cols: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct InkDraftDesc {
    pub alpha: [f32; 16],
    pub ctx_norm_off: u64,
    pub kcn_off: u64,
    pub in_norm_off: [u64; 3],
    pub post_norm_off: [u64; 3],
    pub qn_off: [u64; 3],
    pub kn_off: [u64; 3],
    pub mask_embed_off: u64,
    pub norm_off: u64,
    pub rnn_b_off: u64,
    pub rnn_sw_off: u64,
    pub rnn_hf_off: u64,
    pub w1_off: u64,

    pub kvctx: InkDraftMatDesc,
    pub qkv: [InkDraftMatDesc; 3],
    pub o: [InkDraftMatDesc; 3],
    pub gu: [InkDraftMatDesc; 3],
    pub down: [InkDraftMatDesc; 3],

    pub max_ctx: u32,
    pub markov_grid: u32,
    pub max_spin: u32,
    pub use_q4_unembed: u32,
}

impl Default for InkDraftDesc {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkDraftArgs {
    pub n_valid: i32,
    pub valid_rows: [i32; 8],
    pub commit_pos0: i32,
    pub do_draft: i32,
    pub anchor: i32,
    pub l_pos: i32,
    pub ndraft: i32,
    pub tree_mode: i32,
    pub tau_branch: f32,
    pub tau_early: f32,
    pub temp: f32,
    pub seed: u32,
    pub step_idx: u32,
    pub grid_size: u32,
    pub max_steps: u32,
    pub op_kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkDraftOut {
    pub n_a: i32,
    pub has_b: i32,
    pub n_b: i32,
    pub tok_a: [i32; 7],
    pub prob_a: [f32; 7],
    pub tok_a_alt: [i32; 7],
    pub prob_a_alt: [f32; 7],
    pub tok_b: [i32; 5],
    pub prob_b: [f32; 5],
    pub wall_ms: f64,
    pub gpu_ms: f64,
    pub timed_out: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkDraftInitInfo {
    pub markov_max_tg: u32,
    pub markov_certified_gmax: u32,
    pub markov_default_grid: u32,
    pub fold_ms: f64,
    pub total_mb: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct InkDraftBenchOut {
    pub t1a_wall_ms: f64,
    pub t1a_gpu_ms: f64,
    pub t1b_wall_ms: f64,
    pub t1b_gpu_ms: f64,
    pub t3_wall_ms: f64,
    pub t3_gpu_ms: f64,
    pub t1a_matched_gpu_ms: f64,
    pub full_draft_wall_ms: f64,
    pub full_draft_gpu_ms: f64,
    pub diffs_t1b: u32,
    pub diffs_t3: u32,
    pub t3_timed_out: u32,
    pub t3_grid: u32,
    pub n_a: i32,
    pub tok_a: [i32; 7],
    pub prob_a: [f32; 7],
}

pub struct PackedDspark {
    pub dd: InkDraftDesc,
    pub nvfp4_w: Vec<u8>,
    pub nvfp4_s: Vec<u8>,
    pub bf16_blob: Vec<u16>,
    pub how_t_bf16: Vec<u16>,
    pub hob_bf16: Vec<u16>,
    pub pack_ms: f64,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn bf16_round_f32(x: f32) -> f32 {
    let mut u = x.to_bits();
    u = u.wrapping_add(0x7FFFu32.wrapping_add((u >> 16) & 1));
    f32::from_bits(u & 0xFFFF_0000)
}

/// Exact unsigned E4M3FN encoder (0..=126 -> [0, 448.0]) matching Metal `ue4m3_tab` bit-for-bit!
#[inline]
fn ue4m3_encode_f32(x: f32) -> u8 {
    if x <= 0.0 {
        return 0;
    }
    if x >= 448.0 {
        return 0x7E;
    }
    if x < 0.015625 {
        let m = (x * 512.0).round_ties_even() as u32;
        return m.min(8) as u8;
    }
    let u = x.to_bits();
    let rounded = (u.wrapping_add(0x7FFFF).wrapping_add((u >> 20) & 1)) & 0xFFF0_0000;
    let exp_f32 = (rounded >> 23) & 0xFF;
    if exp_f32 < 121 {
        return 0x08;
    }
    let e4 = exp_f32 - 120;
    let m3 = (rounded >> 20) & 7;
    ((e4 << 3) | m3).min(0x7E) as u8
}

#[inline]
fn ue4m3_decode_f32(b: u8) -> f32 {
    let mag = (b & 0x7F) as u32;
    if mag < 8 {
        return (mag as f32) * (1.0 / 512.0);
    }
    let e = ((mag >> 3) as i32) - 7;
    let m = (mag & 7) as f32;
    (1.0 + m * 0.125) * 2.0f32.powi(e)
}

#[inline]
fn e2m1_encode_f32(v: f32) -> u8 {
    let a = v.abs();
    let mag: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if v < 0.0 {
        8 | mag
    } else {
        mag
    }
}

fn slice_u16<'a>(mm: &'a MmapSafetensors, name: &str) -> Result<&'a [u16], String> {
    let raw = mm.slice(name)?;
    if raw.len() % 2 != 0 {
        return Err(format!("odd byte len for bf16 tensor {}", name));
    }
    Ok(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) })
}

/// Multi-threaded BF16 row-major -> flat row-major NVFP4 quantizer (per-16 UE4M3 scales + tensor outer = amax / 2688).
fn quant_bf16_rows_nvfp4(
    src_slices: &[&[u16]],
    rows: usize,
    cols: usize,
    interleave_gu: bool,
    out_w: &mut Vec<u8>,
    out_s: &mut Vec<u8>,
) -> InkDraftMatDesc {
    assert_eq!(cols % 16, 0);
    // Align offsets to 16 bytes
    while out_w.len() % 16 != 0 {
        out_w.push(0);
    }
    while out_s.len() % 16 != 0 {
        out_s.push(0);
    }
    let w_off = out_w.len() as u64;
    let s_off = out_s.len() as u64;

    // 1. Compute global amax across all source slices
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(10);

    // Flatten references into (slice_idx, row_within_slice) lookup
    let mut row_ptrs: Vec<usize> = Vec::with_capacity(rows);
    if interleave_gu {
        assert_eq!(src_slices.len(), 2);
        let half_r = rows / 2;
        assert_eq!(src_slices[0].len(), half_r * cols);
        assert_eq!(src_slices[1].len(), half_r * cols);
        for j in 0..half_r {
            row_ptrs.push(unsafe { src_slices[0].as_ptr().add(j * cols) as usize });
            row_ptrs.push(unsafe { src_slices[1].as_ptr().add(j * cols) as usize });
        }
    } else {
        for sl in src_slices {
            let sr = sl.len() / cols;
            for r in 0..sr {
                row_ptrs.push(unsafe { sl.as_ptr().add(r * cols) as usize });
            }
        }
    }
    assert_eq!(row_ptrs.len(), rows);

    let amax: f32 = std::thread::scope(|sc| {
        let chunk = (rows + nthreads - 1) / nthreads;
        let mut handles = Vec::with_capacity(nthreads);
        for t in 0..nthreads {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                continue;
            }
            let rps = &row_ptrs[r0..r1];
            handles.push(sc.spawn(move || {
                let mut mx = 0.0f32;
                for &p in rps {
                    let row = unsafe { std::slice::from_raw_parts(p as *const u16, cols) };
                    for &b in row {
                        let a = bf16_to_f32(b).abs();
                        if a > mx {
                            mx = a;
                        }
                    }
                }
                mx
            }));
        }
        let mut gmx = 0.0f32;
        for h in handles {
            let v = h.join().unwrap();
            if v > gmx {
                gmx = v;
            }
        }
        gmx
    });

    let outer = if amax > 0.0 { amax / 2688.0 } else { 0.0 };
    let enc = if amax > 0.0 { 2688.0 / amax } else { 0.0 };

    let w_bytes = rows * (cols / 2);
    let s_bytes = rows * (cols / 16);
    let w_start = out_w.len();
    let s_start = out_s.len();
    out_w.resize(w_start + w_bytes, 0);
    out_s.resize(s_start + s_bytes, 0);

    let w_dst = &mut out_w[w_start..];
    let s_dst = &mut out_s[s_start..];

    let row_w = cols / 2;
    let row_s = cols / 16;

    std::thread::scope(|sc| {
        let chunk = (rows + nthreads - 1) / nthreads;
        let mut w_rem = w_dst;
        let mut s_rem = s_dst;
        for t in 0..nthreads {
            let r0 = t * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                break;
            }
            let cnt = r1 - r0;
            let (wc, wn) = w_rem.split_at_mut(cnt * row_w);
            let (sc_buf, sn) = s_rem.split_at_mut(cnt * row_s);
            w_rem = wn;
            s_rem = sn;
            let rps = &row_ptrs[r0..r1];
            sc.spawn(move || {
                for (lr, &p) in rps.iter().enumerate() {
                    let row = unsafe { std::slice::from_raw_parts(p as *const u16, cols) };
                    let wr = &mut wc[lr * row_w..(lr + 1) * row_w];
                    let sr = &mut sc_buf[lr * row_s..(lr + 1) * row_s];
                    for b in 0..row_s {
                        let blk = &row[b * 16..(b + 1) * 16];
                        let mut bm = 0.0f32;
                        let mut fv = [0.0f32; 16];
                        for i in 0..16 {
                            let f = bf16_to_f32(blk[i]);
                            fv[i] = f;
                            let a = f.abs();
                            if a > bm {
                                bm = a;
                            }
                        }
                        if bm <= 0.0 || outer <= 0.0 {
                            sr[b] = 0;
                            continue;
                        }
                        let sb = ue4m3_encode_f32((bm * enc * (1.0 / 6.0)).min(448.0));
                        sr[b] = sb;
                        let s_val = ue4m3_decode_f32(sb);
                        let inv = if s_val > 0.0 {
                            1.0 / (s_val * outer)
                        } else {
                            0.0
                        };
                        let wb = &mut wr[b * 8..(b + 1) * 8];
                        for p2 in 0..8 {
                            let n0 = e2m1_encode_f32(fv[p2 * 2] * inv);
                            let n1 = e2m1_encode_f32(fv[p2 * 2 + 1] * inv);
                            wb[p2] = n0 | (n1 << 4);
                        }
                    }
                }
            });
        }
    });

    InkDraftMatDesc {
        w_off,
        s_off,
        outer,
        rows: rows as u32,
        cols: cols as u32,
        _pad: 0,
    }
}

fn push_bf16_aligned(blob: &mut Vec<u16>, data: &[u16]) -> u64 {
    while blob.len() % 8 != 0 {
        blob.push(0);
    }
    let byte_off = (blob.len() * 2) as u64;
    blob.extend_from_slice(data);
    byte_off
}

pub fn load_and_pack_dspark(mtp_path: &str) -> Result<PackedDspark, String> {
    let t0 = Instant::now();
    let mm = MmapSafetensors::open(mtp_path)?;

    let mut dd = InkDraftDesc::default();
    let mut nvfp4_w: Vec<u8> = Vec::with_capacity(136 * 1024 * 1024);
    let mut nvfp4_s: Vec<u8> = Vec::with_capacity(18 * 1024 * 1024);
    let mut bf16_blob: Vec<u16> = Vec::with_capacity(56 * 1024 * 1024);

    // 1. alpha = bf16_round(softmax(fuse_weight, dim=-1))
    {
        let fw = slice_u16(&mm, "fuse_weight")?;
        if fw.len() != 16 {
            return Err(format!("bad fuse_weight len {}", fw.len()));
        }
        for r in 0..4 {
            let mut mx = bf16_to_f32(fw[r * 4]);
            for k in 1..4 {
                mx = mx.max(bf16_to_f32(fw[r * 4 + k]));
            }
            let mut sm = 0.0f32;
            for k in 0..4 {
                sm += (bf16_to_f32(fw[r * 4 + k]) - mx).exp();
            }
            for k in 0..4 {
                let p = (bf16_to_f32(fw[r * 4 + k]) - mx).exp() / sm;
                dd.alpha[r * 4 + k] = bf16_round_f32(p);
            }
        }
    }

    // 2. ctx_norm[4 * D] & kcn[3 * DH]
    {
        let mut cn = Vec::with_capacity(4 * INK_D);
        let mut kcn = Vec::with_capacity(3 * INK_DS_DH);
        for i in 0..3 {
            cn.extend_from_slice(slice_u16(&mm, &format!("layers.{}.dflare_norm.weight", i))?);
            kcn.extend_from_slice(slice_u16(&mm, &format!("layers.{}.self_attn.k_norm_ctx.weight", i))?);
        }
        cn.extend_from_slice(slice_u16(&mm, "markov_head.dflare_norm.weight")?);
        dd.ctx_norm_off = push_bf16_aligned(&mut bf16_blob, &cn);
        dd.kcn_off = push_bf16_aligned(&mut bf16_blob, &kcn);
    }

    // 3. kvctx [6144, D] NVFP4
    {
        let k0 = slice_u16(&mm, "layers.0.self_attn.k_proj_ctx.weight")?;
        let v0 = slice_u16(&mm, "layers.0.self_attn.v_proj_ctx.weight")?;
        let k1 = slice_u16(&mm, "layers.1.self_attn.k_proj_ctx.weight")?;
        let v1 = slice_u16(&mm, "layers.1.self_attn.v_proj_ctx.weight")?;
        let k2 = slice_u16(&mm, "layers.2.self_attn.k_proj_ctx.weight")?;
        let v2 = slice_u16(&mm, "layers.2.self_attn.v_proj_ctx.weight")?;
        dd.kvctx = quant_bf16_rows_nvfp4(
            &[k0, v0, k1, v1, k2, v2],
            6144,
            INK_D,
            false,
            &mut nvfp4_w,
            &mut nvfp4_s,
        );
    }

    // 4. Three dense NVFP4 draft layers
    for i in 0..3 {
        let q = slice_u16(&mm, &format!("layers.{}.self_attn.q_proj.weight", i))?;
        let k = slice_u16(&mm, &format!("layers.{}.self_attn.k_proj.weight", i))?;
        let v = slice_u16(&mm, &format!("layers.{}.self_attn.v_proj.weight", i))?;
        let o = slice_u16(&mm, &format!("layers.{}.self_attn.o_proj.weight", i))?;
        let g = slice_u16(&mm, &format!("layers.{}.mlp.gate_proj.weight", i))?;
        let u = slice_u16(&mm, &format!("layers.{}.mlp.up_proj.weight", i))?;
        let dn = slice_u16(&mm, &format!("layers.{}.mlp.down_proj.weight", i))?;

        dd.qkv[i] = quant_bf16_rows_nvfp4(
            &[q, k, v],
            INK_DS_DQ + 2 * INK_DS_DKV,
            INK_D,
            false,
            &mut nvfp4_w,
            &mut nvfp4_s,
        );
        dd.o[i] = quant_bf16_rows_nvfp4(&[o], INK_D, INK_DS_DQ, false, &mut nvfp4_w, &mut nvfp4_s);
        dd.gu[i] = quant_bf16_rows_nvfp4(
            &[g, u],
            2 * INK_DS_DI,
            INK_D,
            true, // INTERLEAVED (gate[j], up[j]) for fused SiLU!
            &mut nvfp4_w,
            &mut nvfp4_s,
        );
        dd.down[i] = quant_bf16_rows_nvfp4(&[dn], INK_D, INK_DS_DI, false, &mut nvfp4_w, &mut nvfp4_s);

        dd.in_norm_off[i] = push_bf16_aligned(
            &mut bf16_blob,
            slice_u16(&mm, &format!("layers.{}.input_layernorm.weight", i))?,
        );
        dd.post_norm_off[i] = push_bf16_aligned(
            &mut bf16_blob,
            slice_u16(&mm, &format!("layers.{}.post_attention_layernorm.weight", i))?,
        );
        dd.qn_off[i] = push_bf16_aligned(
            &mut bf16_blob,
            slice_u16(&mm, &format!("layers.{}.self_attn.q_norm.weight", i))?,
        );
        dd.kn_off[i] = push_bf16_aligned(
            &mut bf16_blob,
            slice_u16(&mm, &format!("layers.{}.self_attn.k_norm.weight", i))?,
        );
    }

    // 5. Final norm, mask embed, Markov RNN head BF16 weights
    dd.mask_embed_off = push_bf16_aligned(&mut bf16_blob, slice_u16(&mm, "mask_embed")?);
    dd.norm_off = push_bf16_aligned(&mut bf16_blob, slice_u16(&mm, "norm.weight")?);
    dd.rnn_b_off = push_bf16_aligned(&mut bf16_blob, slice_u16(&mm, "markov_head.rnn_proj.bias")?);

    {
        let rp = slice_u16(&mm, "markov_head.rnn_proj.weight")?; // [768, 5120]
        if rp.len() != 768 * 5120 {
            return Err(format!("bad rnn_proj.weight len {}", rp.len()));
        }
        let mut rsw = Vec::with_capacity(768 * 512);
        let mut rhf = Vec::with_capacity(768 * 4608);
        for r in 0..768 {
            let row = &rp[r * 5120..(r + 1) * 5120];
            rsw.extend_from_slice(&row[0..512]);
            rhf.extend_from_slice(&row[512..5120]);
        }
        dd.rnn_sw_off = push_bf16_aligned(&mut bf16_blob, &rsw);
        dd.rnn_hf_off = push_bf16_aligned(&mut bf16_blob, &rhf);
    }

    {
        let w1_full = slice_u16(&mm, "markov_head.markov_w1.weight")?; // [201024, 256]
        if w1_full.len() < INK_V0 * INK_DS_MR {
            return Err(format!("markov_w1 too small: {}", w1_full.len()));
        }
        dd.w1_off = push_bf16_aligned(&mut bf16_blob, &w1_full[..INK_V0 * INK_DS_MR]);
    }

    // 6. Temporary transposed hidden_out.weight [256, 2304] & bias [2304] for GPU-side folding into M_fp4 + bvec
    let how = slice_u16(&mm, "markov_head.hidden_out.weight")?; // [2304, 256]
    let hob = slice_u16(&mm, "markov_head.hidden_out.bias")?;   // [2304]
    let mut how_t_bf16 = vec![0u16; INK_DS_MR * INK_D];
    for c in 0..INK_D {
        for j in 0..INK_DS_MR {
            how_t_bf16[j * INK_D + c] = how[c * INK_DS_MR + j];
        }
    }
    let hob_bf16 = hob.to_vec();

    // Explicit drop of `mtp.safetensors` mmap before returning!
    drop(mm);

    Ok(PackedDspark {
        dd,
        nvfp4_w,
        nvfp4_s,
        bf16_blob,
        how_t_bf16,
        hob_bf16,
        pack_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
