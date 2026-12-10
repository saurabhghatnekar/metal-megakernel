//! Exact Speculative Decoding Engine for Inkling 2 Mini on Apple Silicon:
//!   1. 6-gram Copy Drafter (up to K=7 drafts with ~0 ms draft overhead on refactors/repetitions!)
//!   2. Online-Calibrated Bayes-Optimal Dynamic Chain/Tree Speculator tuned to M2 Max's real T=1..8
//!      verify latency curve (automatically skips T=2..8 when confidence is low and takes full T=8
//!      when DSpark confidence is high!).
//!   3. 100% Exact Output Identity with `--spec 0` on BOTH greedy (`temp=0`) and keyed Philox
//!      Gumbel-Max sampling (`temp>0`), BOTH linear (`--tree 0`) and 2-branch tree (`--tree 1`)!

use crate::dspark_pack::InkDraftOut;
use crate::inkling_pack::{InkStepRow, INK_MAX_T};
use std::collections::HashMap;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default)]
pub struct TargetOut {
    pub greedy: i32,
    pub sample: i32,
}

pub trait SpecBackend {
    fn pos(&self) -> usize;
    fn set_pos(&mut self, p: usize);
    fn room(&self) -> usize;
    fn has_draft(&self) -> bool;

    fn step_tree(&mut self, rows: &[InkStepRow], head_mode: u32, use_w12: u32) -> Vec<TargetOut>;
    fn compact_tree(&mut self, pos0: usize, moves: &[(usize, usize)]);
    fn dspark_commit_only(&mut self, valid_rows: &[usize], commit_pos0: usize);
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
    ) -> InkDraftOut;
}

#[derive(Debug, Clone)]
pub struct SpecConfig {
    pub k_max: usize,      // max DSpark drafts (0 = disabled, 1..=7)
    pub fixed_k: usize,    // if > 0, always verify fixed_k drafts (ablation test)
    pub tree: bool,        // enable dynamic 2-branch tree speculation
    pub copy_max: usize,   // max 6-gram copy drafts (0 = disabled, up to 7)
    pub tau_branch: f32,   // min P(b1) to activate parallel branch B on GPU
    pub tau_early: f32,    // early exit Markov loop threshold on GPU
    pub use_w12: u32,
    pub head_mode: u32,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            k_max: 7,
            fixed_k: 0,
            tree: false,
            copy_max: 7,
            tau_branch: 0.08,
            tau_early: 0.04,
            use_w12: 1,
            head_mode: 2,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    pub steps: usize,
    pub tokens_emitted: usize,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub copy_steps: usize,
    pub copy_accepted: usize,
    pub tree_steps: usize,
    pub alt_branch_hits: usize,
    pub compactions: usize,
    pub t1_skips: usize,
    pub draft_time_ms: f64,
    pub verify_time_ms: f64,
}

/// Fast rolling 6-gram copy index over prompt + generated tokens.
pub struct NgramIndex {
    history: Vec<i32>,
    m6: HashMap<u64, usize>,
}

#[inline]
fn hash_slice(s: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in s {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl NgramIndex {
    pub fn new() -> Self {
        Self {
            history: Vec::with_capacity(4096),
            m6: HashMap::with_capacity(4096),
        }
    }

    pub fn push(&mut self, tok: i32) {
        self.history.push(tok);
        let len = self.history.len();
        if len >= 7 {
            let s = &self.history[len - 7..len - 1];
            self.m6.insert(hash_slice(s), len - 1);
        }
    }

    pub fn extend(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    pub fn propose(&self, anchor: i32, max_k: usize) -> Option<(usize, Vec<i32>)> {
        if max_k < 4 || self.history.len() < 6 {
            return None;
        }
        let n = self.history.len();
        let k6 = [
            self.history[n - 5],
            self.history[n - 4],
            self.history[n - 3],
            self.history[n - 2],
            self.history[n - 1],
            anchor,
        ];
        if let Some(&pos) = self.m6.get(&hash_slice(&k6)) {
            if pos >= 6 && self.history[pos - 6..pos] == k6 && pos < n {
                let take = max_k.min(INK_MAX_T - 1).min(n - pos);
                if take >= 4 {
                    return Some((6, self.history[pos..pos + take].to_vec()));
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy)]
struct CandNode {
    tok: i32,
    parent_cand: usize,
    depth: usize,
    raw_prob: f32,
    path_prob: f32,
    is_primary: bool,
}

#[derive(Debug, Clone, Copy)]
struct TreeNode {
    tok: i32,
    parent: Option<usize>,
    depth: usize,
    raw_prob: f32,
    is_primary: bool,
}

pub struct SpecController {
    // Measured M2 Max v0.5b verify latency curve T=1..8 (ms), updated online!
    t_verify: [f64; INK_MAX_T + 1],
    t_draft: f64,
    cal_hits: [f64; 10],
    cal_tot: [f64; 10],
    pending_valid_rows: Vec<usize>,
    pending_commit_pos0: usize,
    pub ngram: NgramIndex,
}

impl SpecController {
    pub fn new() -> Self {
        // Real measured M2 Max v0.6 W12+2StageHead steptime curve (ms)!
        let t_verify = [0.0, 22.23, 38.82, 46.37, 55.37, 63.73, 72.92, 80.98, 89.17];
        let mids: [f64; 10] = [0.08, 0.22, 0.36, 0.50, 0.64, 0.76, 0.85, 0.915, 0.96, 0.99];
        let mut cal_hits = [0.0; 10];
        let mut cal_tot = [0.0; 10];
        for b in 0..10 {
            cal_tot[b] = 4.0;
            cal_hits[b] = 4.0 * (mids[b] * 0.94).min(0.985);
        }
        Self {
            t_verify,
            t_draft: 5.5,
            cal_hits,
            cal_tot,
            pending_valid_rows: Vec::new(),
            pending_commit_pos0: 0,
            ngram: NgramIndex::new(),
        }
    }

    #[inline]
    fn bin_of(p: f32) -> usize {
        if p < 0.15 { 0 }
        else if p < 0.30 { 1 }
        else if p < 0.43 { 2 }
        else if p < 0.57 { 3 }
        else if p < 0.70 { 4 }
        else if p < 0.81 { 5 }
        else if p < 0.89 { 6 }
        else if p < 0.94 { 7 }
        else if p < 0.98 { 8 }
        else { 9 }
    }

    #[inline]
    fn calibrate(&self, p: f32) -> f64 {
        let bin = Self::bin_of(p);
        (self.cal_hits[bin] / self.cal_tot[bin]).clamp(0.02, 0.992)
    }

    #[inline]
    fn update_cal(&mut self, p: f32, accepted: bool) {
        let bin = Self::bin_of(p);
        self.cal_tot[bin] = self.cal_tot[bin] * 0.975 + 1.0;
        self.cal_hits[bin] = self.cal_hits[bin] * 0.975 + if accepted { 1.0 } else { 0.0 };
    }

    fn build_optimal_tree(
        &self,
        anchor: i32,
        d: &InkDraftOut,
        k_cap: usize,
        fixed_k: usize,
        allow_tree: bool,
    ) -> Vec<TreeNode> {
        let mut cands = Vec::with_capacity(16);
        cands.push(CandNode {
            tok: anchor,
            parent_cand: 0,
            depth: 0,
            raw_prob: 1.0,
            path_prob: 1.0,
            is_primary: true,
        });

        let n_a = (d.n_a as usize).min(7);
        let mut parent_a = 0usize;
        let mut prob_a = 1.0f32;
        let mut a1_idx = None;
        for i in 0..n_a {
            let p_cal = self.calibrate(d.prob_a[i]) as f32;
            prob_a *= p_cal;
            let idx = cands.len();
            cands.push(CandNode {
                tok: d.tok_a[i],
                parent_cand: parent_a,
                depth: i + 1,
                raw_prob: d.prob_a[i],
                path_prob: prob_a,
                is_primary: true,
            });
            if i == 0 {
                a1_idx = Some(idx);
            }
            if allow_tree && i == 1 && d.tok_a_alt[1] != d.tok_a[1] && d.prob_a_alt[1] >= 0.10 {
                if let Some(p1) = a1_idx {
                    let p_alt = cands[p1].path_prob * (self.calibrate(d.prob_a_alt[1]) as f32);
                    cands.push(CandNode {
                        tok: d.tok_a_alt[1],
                        parent_cand: p1,
                        depth: 2,
                        raw_prob: d.prob_a_alt[1],
                        path_prob: p_alt,
                        is_primary: false,
                    });
                }
            }
            parent_a = idx;
        }

        if allow_tree && d.has_b != 0 && d.n_b > 0 {
            let n_b = (d.n_b as usize).min(5);
            let mut parent_b = 0usize;
            let mut prob_b = 1.0f32;
            for i in 0..n_b {
                if i == 0 && n_a > 0 && d.tok_b[0] == d.tok_a[0] {
                    break;
                }
                let p_cal = self.calibrate(d.prob_b[i]) as f32;
                prob_b *= p_cal;
                let idx = cands.len();
                cands.push(CandNode {
                    tok: d.tok_b[i],
                    parent_cand: parent_b,
                    depth: i + 1,
                    raw_prob: d.prob_b[i],
                    path_prob: prob_b,
                    is_primary: false,
                });
                parent_b = idx;
            }
        }

        let mut order: Vec<usize> = (1..cands.len()).collect();
        order.sort_by(|&i, &j| {
            cands[j]
                .path_prob
                .partial_cmp(&cands[i].path_prob)
                .unwrap()
                .then_with(|| cands[i].depth.cmp(&cands[j].depth))
                .then_with(|| cands[j].is_primary.cmp(&cands[i].is_primary))
        });

        let max_nodes = k_cap.min(order.len()).min(INK_MAX_T - 1);
        let mut best_k = 0usize;
        if fixed_k > 0 {
            best_k = fixed_k.min(max_nodes);
        } else {
            let mut best_tps = 1.0 / (self.t_draft + self.t_verify[1]);
            let mut sum_gain = 0.0f64;
            for k in 1..=max_nodes {
                sum_gain += cands[order[k - 1]].path_prob as f64;
                let t_step = self.t_draft + self.t_verify[k + 1];
                let tps = (1.0 + sum_gain) / t_step;
                if tps > best_tps {
                    best_tps = tps;
                    best_k = k;
                }
            }
        }

        let mut chosen = vec![false; cands.len()];
        chosen[0] = true;
        let mut selected = Vec::with_capacity(best_k + 1);
        selected.push(0usize);
        for &cid in &order[..best_k] {
            if chosen[cands[cid].parent_cand] {
                chosen[cid] = true;
                selected.push(cid);
            }
        }

        // Primary chain nodes first in depth order -> zero compaction on primary branch hits!
        selected[1..].sort_by(|&a, &b| {
            cands[b]
                .is_primary
                .cmp(&cands[a].is_primary)
                .then_with(|| cands[a].depth.cmp(&cands[b].depth))
                .then_with(|| a.cmp(&b))
        });

        let mut cand_to_node = vec![0usize; cands.len()];
        let mut nodes = Vec::with_capacity(selected.len());
        for (ni, &cid) in selected.iter().enumerate() {
            cand_to_node[cid] = ni;
            let c = cands[cid];
            nodes.push(TreeNode {
                tok: c.tok,
                parent: if ni == 0 { None } else { Some(cand_to_node[c.parent_cand]) },
                depth: c.depth,
                raw_prob: c.raw_prob,
                is_primary: c.is_primary,
            });
        }
        nodes
    }

    fn build_step_rows(nodes: &[TreeNode], pos0: usize, temp: f32, seed: u32) -> Vec<InkStepRow> {
        let t = nodes.len();
        let mut anc_masks = vec![0u32; t];
        let mut rows = Vec::with_capacity(t);
        for i in 0..t {
            let n = nodes[i];
            let p = pos0 + n.depth;
            let mask = (1u32 << i) | n.parent.map_or(0u32, |par| anc_masks[par]);
            anc_masks[i] = mask;

            let get_lag = |steps_back: usize| -> i32 {
                let mut cur = Some(i);
                for _ in 0..steps_back {
                    cur = cur.and_then(|x| nodes[x].parent);
                }
                if let Some(anc_idx) = cur {
                    anc_idx as i32
                } else {
                    let target_pos = (p as isize) - (steps_back as isize);
                    if target_pos >= 0 {
                        -(target_pos as i32) - 1
                    } else {
                        -999999
                    }
                }
            };

            rows.push(InkStepRow {
                pos: p as i32,
                tok: n.tok,
                kv_slot: (pos0 + i) as i32,
                lag1: get_lag(1),
                lag2: get_lag(2),
                lag3: get_lag(3),
                anc_mask: mask,
                ctx_before: pos0 as i32,
                temp,
                seed,
                _pad: [0; 2],
            });
        }
        rows
    }

    /// Execute full speculative generation (prompt already prefilled & committed to DSpark KV!).
    /// Returns all generated token IDs (including `first_tok`).
    pub fn generate<B: SpecBackend>(
        &mut self,
        eng: &mut B,
        prompt: &[i32],
        first_tok: i32,
        eos_tok: i32,
        max_tokens: usize,
        temp: f32,
        seed: u32,
        cfg: &SpecConfig,
    ) -> (Vec<i32>, SpecStats) {
        self.ngram = NgramIndex::new();
        self.ngram.extend(prompt);
        self.pending_valid_rows.clear();

        let debug = std::env::var("INKMK_DEBUG_SPEC").is_ok();
        let mut gen = Vec::with_capacity(max_tokens);
        gen.push(first_tok);
        let mut anchor = first_tok;
        let mut stats = SpecStats::default();

        while gen.len() < max_tokens && anchor != eos_tok && eng.room() >= 1 {
            let pos0 = eng.pos();
            let max_extra = max_tokens - gen.len();
            let room_k = eng.room().saturating_sub(2).min(INK_MAX_T - 1);

            let copy_draft = if cfg.copy_max > 0 && room_k >= 4 && max_extra >= 4 {
                self.ngram.propose(anchor, cfg.copy_max.min(room_k).min(max_extra))
            } else {
                None
            };

            let (nodes, used_copy) = if let Some((_order, drafts)) = copy_draft {
                if !self.pending_valid_rows.is_empty() && eng.has_draft() {
                    eng.dspark_commit_only(&self.pending_valid_rows, self.pending_commit_pos0);
                    self.pending_valid_rows.clear();
                }
                let mut ns = Vec::with_capacity(drafts.len() + 1);
                ns.push(TreeNode { tok: anchor, parent: None, depth: 0, raw_prob: 1.0, is_primary: true });
                for (i, &dt) in drafts.iter().enumerate() {
                    ns.push(TreeNode { tok: dt, parent: Some(i), depth: i + 1, raw_prob: 0.9, is_primary: true });
                }
                stats.copy_steps += 1;
                (ns, true)
            } else if cfg.k_max > 0 && eng.has_draft() && pos0 >= 1 && room_k >= 1 && eng.room() > 8 {
                let k_cap = cfg.k_max.min(7).min(room_k);
                let td0 = Instant::now();
                let dout = eng.dspark_commit_and_draft(
                    &self.pending_valid_rows,
                    self.pending_commit_pos0,
                    anchor,
                    pos0,
                    k_cap,
                    cfg.tree,
                    cfg.tau_branch,
                    cfg.tau_early,
                    temp,
                    seed,
                );
                let d_ms = td0.elapsed().as_secs_f64() * 1e3;
                stats.draft_time_ms += d_ms;
                self.t_draft = self.t_draft * 0.9 + d_ms * 0.1;
                self.pending_valid_rows.clear();

                let ns = self.build_optimal_tree(anchor, &dout, k_cap, cfg.fixed_k, cfg.tree);
                if debug && stats.steps < 12 {
                    eprintln!(
                        "  [DBG step={:2} pos0={:3} anchor={:6}] dout: n_a={} has_b={} a0..3=[({},{:.2}),({},{:.2}),({},{:.2}),({},{:.2})] -> T={}",
                        stats.steps, pos0, anchor, dout.n_a, dout.has_b,
                        dout.tok_a[0], dout.prob_a[0], dout.tok_a[1], dout.prob_a[1],
                        dout.tok_a[2], dout.prob_a[2], dout.tok_a[3], dout.prob_a[3],
                        ns.len()
                    );
                }
                if ns.len() == 1 {
                    stats.t1_skips += 1;
                }
                if ns.iter().any(|n| !n.is_primary) {
                    stats.tree_steps += 1;
                }
                (ns, false)
            } else {
                if !self.pending_valid_rows.is_empty() && eng.has_draft() {
                    eng.dspark_commit_only(&self.pending_valid_rows, self.pending_commit_pos0);
                    self.pending_valid_rows.clear();
                }
                (
                    vec![TreeNode { tok: anchor, parent: None, depth: 0, raw_prob: 1.0, is_primary: true }],
                    false,
                )
            };

            let rows = Self::build_step_rows(&nodes, pos0, temp, seed);
            let t_sz = rows.len();
            let tv0 = Instant::now();
            let outs = eng.step_tree(&rows, cfg.head_mode, cfg.use_w12);
            let v_ms = tv0.elapsed().as_secs_f64() * 1e3;
            stats.verify_time_ms += v_ms;
            if t_sz <= INK_MAX_T {
                self.t_verify[t_sz] = self.t_verify[t_sz] * 0.95 + v_ms * 0.05;
            }

            // Walk exact accepted path through the tree
            let mut cur = 0usize;
            let mut accepted_path = vec![0usize];
            let mut emitted = Vec::with_capacity(t_sz);

            loop {
                let target_tok = if temp > 0.0 { outs[cur].sample } else { outs[cur].greedy };
                let mut hit_child = None;
                for ci in (cur + 1)..t_sz {
                    if nodes[ci].parent == Some(cur) {
                        let matched = nodes[ci].tok == target_tok;
                        if !used_copy {
                            self.update_cal(nodes[ci].raw_prob, matched);
                        }
                        if matched && hit_child.is_none() {
                            hit_child = Some(ci);
                        }
                    }
                }
                emitted.push(target_tok);
                if target_tok == eos_tok || gen.len() + emitted.len() >= max_tokens {
                    break;
                }
                if let Some(ci) = hit_child {
                    if !nodes[ci].is_primary {
                        stats.alt_branch_hits += 1;
                    }
                    accepted_path.push(ci);
                    cur = ci;
                } else {
                    break;
                }
            }

            let n_acc = accepted_path.len() - 1;
            let moves: Vec<(usize, usize)> = accepted_path
                .iter()
                .enumerate()
                .filter(|&(dst, &src)| src != dst)
                .map(|(dst, &src)| (src, dst))
                .collect();
            if !moves.is_empty() {
                eng.compact_tree(pos0, &moves);
                stats.compactions += 1;
            }

            eng.set_pos(pos0 + accepted_path.len());
            self.pending_valid_rows = accepted_path;
            self.pending_commit_pos0 = pos0;

            self.ngram.push(anchor);
            for &tok in &emitted[..emitted.len() - 1] {
                self.ngram.push(tok);
            }
            for &tok in &emitted {
                if gen.len() < max_tokens {
                    gen.push(tok);
                }
            }
            anchor = *emitted.last().unwrap();

            stats.steps += 1;
            stats.tokens_emitted += emitted.len();
            stats.drafts_proposed += t_sz - 1;
            stats.drafts_accepted += n_acc;
            if used_copy {
                stats.copy_accepted += n_acc;
            }
        }

        (gen, stats)
    }
}
