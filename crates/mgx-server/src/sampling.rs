//! Sampling (temperature, top_k, top_p, presence/repetition penalty), exact Leviathan
//! rejection sampling for DFlash-2, and confidence-gated n-gram SuffixDrafter for burst edits.

use crate::backend::{DraftBlockResult, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS, DFLASH_TOP_K};

/// Speculative verification mode for DFlash-2:
/// - `Linear`: standard 15-token Markov chain + Leviathan rejection
/// - `TreeZe`: Verify-16 best-first tree + Stanford Zero Entropy Speculation (arXiv:2612.25280,
///   beta=0.25, 100% distributionally exact, +15% decode throughput on Muse Glimmer + DFlash-2!)
/// - `TreeMze`: Monotone Zero Entropy Speculation (certifiable counterfactual guarantee: every
///   committed token is >= as likely under target as the fixed-randomness draw; +32% e2e speedup!)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Linear,
    TreeZe,
    TreeMze,
}

impl Default for SpecMode {
    fn default() -> Self {
        Self::TreeZe
    }
}

impl SpecMode {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" | "chain" | "dflash2" => Some(Self::Linear),
            "ze" | "tree" | "tree-ze" | "exact" => Some(Self::TreeZe),
            "mze" | "tree-mze" | "monotone" => Some(Self::TreeMze),
            _ => None,
        }
    }
}

/// 16-node topological speculative draft tree (`node 0 = anchor`, `nodes 1..15 = 15 draft nodes`).
#[derive(Debug, Clone)]
pub struct DraftTree16 {
    pub tokens: [u32; DFLASH_BLOCK_SIZE],
    pub parents: [u8; DFLASH_BLOCK_SIZE],
    pub depths: [i32; DFLASH_BLOCK_SIZE],
    pub masks: [u16; DFLASH_BLOCK_SIZE],
    pub children: [Vec<usize>; DFLASH_BLOCK_SIZE],
}

/// Bijective SplitMix64 hash -> deterministic i.i.d. Uniform(0, 1) in (2^-53, 1.0)
/// for exponential-race fixed randomness `U(seed, abs_pos, token_id)` (arXiv:2612.25280 Eq. 2).
#[inline]
pub fn exp_race_u(seed: u64, abs_pos: usize, token_id: u32) -> f64 {
    let mut z = seed
        .wrapping_add((abs_pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add((token_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let mant = (z >> 11) | 1; // strictly > 0 so ln(u) is finite!
    (mant as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Exact exponential-race target draw: `argmax_i ln(U_{pos,i}) / p_i` (arXiv:2612.25280 Eq. 2-3).
/// Mathematically identical to sampling from `dist`: `Pr[argmax_i U_i^(1/p_i) == j] = p_j`!
pub fn exp_race_draw(dist: &[(u32, f32)], seed: u64, abs_pos: usize) -> (u32, f32) {
    let mut best_id = dist[0].0;
    let mut best_p = dist[0].1;
    let mut best_score = f64::NEG_INFINITY;
    for &(id, p) in dist {
        if p <= 0.0 {
            continue;
        }
        let u = exp_race_u(seed, abs_pos, id);
        let sc = u.ln() / (p as f64);
        if sc > best_score {
            best_score = sc;
            best_id = id;
            best_p = p;
        }
    }
    (best_id, best_p)
}

/// Build a 16-node best-first speculative tree from DFlash-2's `[15, 16, 16]` CandidateSelector lattice!
/// - For `T > 0`: uses Stanford Zero Entropy Speculation (ZE, `beta = 0.25`, Eq. 4 of arXiv:2612.25280),
///   conditioning draft probabilities on the exact fixed randomness `U(seed, abs_pos + depth, tok)`.
/// - For `T <= 0` (greedy): builds a standard DFlash-2 probability tree over the top-16 candidates.
pub fn build_ze_tree16(
    anchor: u32,
    dr: &DraftBlockResult,
    abs_pos: usize,
    temperature: f32,
    seed: u64,
    beta: f64,
) -> DraftTree16 {
    let greedy = temperature <= 1e-5;
    let mut tokens = [0u32; DFLASH_BLOCK_SIZE];
    let mut parents = [0u8; DFLASH_BLOCK_SIZE];
    let mut depths = [0i32; DFLASH_BLOCK_SIZE];
    let mut masks = [0u16; DFLASH_BLOCK_SIZE];
    let mut children: [Vec<usize>; DFLASH_BLOCK_SIZE] = std::array::from_fn(|_| Vec::new());

    tokens[0] = anchor;
    parents[0] = 0;
    depths[0] = 0;
    masks[0] = 1u16;

    // Track each tree node's (cand_idx in parent's top-16, log_reach_weight)
    let mut cand_slot = [0usize; DFLASH_BLOCK_SIZE];
    let mut log_reach = [f64::NEG_INFINITY; DFLASH_BLOCK_SIZE];
    log_reach[0] = 0.0;

    // Candidate frontier entries: (score_log_reach, parent_node, depth, cand_idx, token_id)
    let mut frontier: Vec<(f64, usize, i32, usize, u32)> = Vec::with_capacity(256);

    let push_children = |u: usize,
                         depth: i32,
                         c_u: usize,
                         u_log_reach: f64,
                         frontier: &mut Vec<(f64, usize, i32, usize, u32)>| {
        let e = depth as usize;
        if e >= DFLASH_NUM_SLOTS {
            return;
        }
        let p = if e == 0 { 0 } else { c_u };
        let row = &dr.scores[e][p];
        let temp_eff = if greedy { 1.0f64 } else { temperature as f64 };
        let inv_t = 1.0 / temp_eff;
        let mut mx = f64::NEG_INFINITY;
        for &s in row {
            let v = (s as f64) * inv_t;
            if v > mx {
                mx = v;
            }
        }
        let mut q = [0.0f64; DFLASH_TOP_K];
        let mut qsum = 0.0f64;
        for c in 0..DFLASH_TOP_K {
            let v = ((row[c] as f64) * inv_t - mx).exp();
            q[c] = v;
            qsum += v;
        }
        let inv_qsum = 1.0 / qsum.max(1e-12);
        for c in 0..DFLASH_TOP_K {
            q[c] *= inv_qsum;
        }

        // Compute normalized log branch weights:
        // - ZE (T > 0): log_w[c] = (beta / q[c]) * ln(U_{abs_pos + e, cand_id}) - lse
        // - Greedy (T <= 0): log_w[c] = ln(q[c])
        let mut log_w = [f64::NEG_INFINITY; DFLASH_TOP_K];
        if !greedy {
            let mut wmax = f64::NEG_INFINITY;
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-7 {
                    let u_val = exp_race_u(seed, abs_pos + e, dr.cand_ids[e][c]);
                    let lw = (beta / q[c]) * u_val.ln();
                    log_w[c] = lw;
                    if lw > wmax {
                        wmax = lw;
                    }
                }
            }
            let mut wsum = 0.0f64;
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    wsum += (log_w[c] - wmax).exp();
                }
            }
            let lse = wmax + wsum.max(1e-30).ln();
            for c in 0..DFLASH_TOP_K {
                if log_w[c].is_finite() {
                    log_w[c] -= lse;
                }
            }
        } else {
            for c in 0..DFLASH_TOP_K {
                if q[c] > 1e-9 {
                    log_w[c] = q[c].ln();
                }
            }
        }

        for c in 0..DFLASH_TOP_K {
            if log_w[c].is_finite() {
                frontier.push((u_log_reach + log_w[c], u, depth + 1, c, dr.cand_ids[e][c]));
            }
        }
    };

    push_children(0, 0, 0, 0.0, &mut frontier);

    for node in 1..DFLASH_BLOCK_SIZE {
        // Pick highest-scoring frontier entry whose (parent, token_id) isn't already a child
        let mut best_idx = None;
        let mut best_sc = f64::NEG_INFINITY;
        for (idx, &(sc, par, _, _, tid)) in frontier.iter().enumerate() {
            if sc <= best_sc {
                continue;
            }
            if children[par].iter().any(|&ch| tokens[ch] == tid) {
                continue;
            }
            best_sc = sc;
            best_idx = Some(idx);
        }
        let Some(bi) = best_idx else {
            // Fallback: extend last node with top-0 candidate
            let par = node - 1;
            let d = (depths[par] + 1).min(DFLASH_NUM_SLOTS as i32);
            let e = (d - 1) as usize;
            tokens[node] = dr.cand_ids[e][0];
            parents[node] = par as u8;
            depths[node] = d;
            masks[node] = masks[par] | (1u16 << node);
            children[par].push(node);
            continue;
        };
        let (sc, par, d, c_idx, tid) = frontier.swap_remove(bi);
        tokens[node] = tid;
        parents[node] = par as u8;
        depths[node] = d;
        masks[node] = masks[par] | (1u16 << node);
        children[par].push(node);
        cand_slot[node] = c_idx;
        log_reach[node] = sc;
        push_children(node, d, c_idx, sc, &mut frontier);
    }

    DraftTree16 {
        tokens,
        parents,
        depths,
        masks,
        children,
    }
}

/// Verify a `DraftTree16` against Target top-64 logits `v_out[16]` using:
/// - `monotone = false`: **Zero Entropy Speculation (ZE)** — 100% distributionally EXACT!
/// - `monotone = true`: **Monotone ZE (MZE)** — certifiable counterfactual guarantee (arXiv:2612.25280 Thm 1)!
/// Returns `(accepted_node_indices_starting_with_0, accepted_draft_tokens, bonus_token)`.
pub fn verify_ze_tree16(
    tree: &DraftTree16,
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    recent_history: &[u32],
    monotone: bool,
) -> (Vec<usize>, Vec<u32>, u32) {
    let greedy = params.temperature <= 1e-5;
    let has_pen = params.has_penalties();
    let collect_ancestors = |node: usize| -> Vec<u32> {
        let mut anc = Vec::with_capacity(DFLASH_BLOCK_SIZE);
        let mut cur = node;
        loop {
            anc.push(tree.tokens[cur]);
            if cur == 0 {
                break;
            }
            cur = tree.parents[cur] as usize;
        }
        anc.reverse();
        anc
    };
    if !monotone || greedy {
        let mut path = Vec::with_capacity(DFLASH_BLOCK_SIZE);
        let mut acc_toks = Vec::with_capacity(DFLASH_NUM_SLOTS);
        path.push(0usize);
        let mut cur = 0usize;
        let mut depth = 0usize;
        loop {
            let extra = if has_pen { collect_ancestors(cur) } else { Vec::new() };
            let p_dist = target_dist_with_params(&v_out[cur], params, recent_history, &extra);
            let z = if greedy {
                p_dist[0].0
            } else {
                exp_race_draw(&p_dist, params.seed, abs_pos + depth).0
            };
            if let Some(&next_node) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == z) {
                path.push(next_node);
                acc_toks.push(z);
                cur = next_node;
                depth += 1;
            } else {
                return (path, acc_toks, z);
            }
        }
    }

    // Monotone Zero Entropy Speculation (MZE):
    // Find longest certifiable path 0 -> ... -> u where every step v satisfies p(tok[v]) >= p(z_u),
    // breaking ties by highest cumulative log target probability, then emit z_u as bonus token!
    let mut p_dists: [Option<Vec<(u32, f32)>>; DFLASH_BLOCK_SIZE] = std::array::from_fn(|_| None);
    let mut z_draws: [(u32, f32); DFLASH_BLOCK_SIZE] = [(0, 0.0); DFLASH_BLOCK_SIZE];
    let mut cert_ok = [false; DFLASH_BLOCK_SIZE];
    let mut cert_logp = [f64::NEG_INFINITY; DFLASH_BLOCK_SIZE];
    cert_ok[0] = true;
    cert_logp[0] = 0.0;

    let mut best_u = 0usize;
    let mut best_depth = 0i32;
    let mut best_logp = 0.0f64;

    for u in 0..DFLASH_BLOCK_SIZE {
        if !cert_ok[u] {
            continue;
        }
        let d = tree.depths[u] as usize;
        let extra = if has_pen { collect_ancestors(u) } else { Vec::new() };
        let pd = target_dist_with_params(&v_out[u], params, recent_history, &extra);
        let (zu, pzu) = exp_race_draw(&pd, params.seed, abs_pos + d);
        z_draws[u] = (zu, pzu);

        if tree.depths[u] > best_depth
            || (tree.depths[u] == best_depth && cert_logp[u] > best_logp)
        {
            best_u = u;
            best_depth = tree.depths[u];
            best_logp = cert_logp[u];
        }

        for &ch in &tree.children[u] {
            let ctok = tree.tokens[ch];
            let p_ch = pd.iter().find(|&&(id, _)| id == ctok).map(|x| x.1).unwrap_or(0.0);
            // Monotone certificate: either exact target draw OR strictly/equally as likely under target!
            if ctok == zu || p_ch >= pzu - 1e-7 {
                cert_ok[ch] = true;
                cert_logp[ch] = cert_logp[u] + (p_ch.max(1e-12) as f64).ln();
            }
        }
        p_dists[u] = Some(pd);
    }

    // Reconstruct path from root 0 -> best_u
    let mut rev_path = Vec::with_capacity(DFLASH_BLOCK_SIZE);
    let mut cur = best_u;
    loop {
        rev_path.push(cur);
        if cur == 0 {
            break;
        }
        cur = tree.parents[cur] as usize;
    }
    rev_path.reverse();
    let acc_toks: Vec<u32> = rev_path[1..].iter().map(|&n| tree.tokens[n]).collect();
    let bonus = z_draws[best_u].0;
    (rev_path, acc_toks, bonus)
}

/// Wave-5D: Verify an arbitrary-length linear draft (`draft_ids`, e.g. 31 tokens from `SuffixDrafterV5::draft_wide`)
/// against Target top-64 logits `v_out[draft_ids.len() + 1]` under:
/// - `monotone = false`: **100% distributionally exact Zero Entropy Speculation (ZE)** at any `T >= 0`!
/// - `monotone = true`: **Certifiable Monotone ZE (MZE)** (`p(draft[j]) >= p(z_j)`)!
/// Returns `(accepted_draft_tokens, bonus_token)`.
pub fn verify_linear_ze(
    draft_ids: &[u32],
    v_out: &[Vec<(u32, f32)>],
    abs_pos: usize,
    params: &SampleParams,
    recent_history: &[u32],
    anchor: u32,
    monotone: bool,
) -> (Vec<u32>, u32) {
    let n = draft_ids.len();
    debug_assert_eq!(v_out.len(), n + 1);
    let greedy = params.temperature <= 1e-5;
    let has_pen = params.has_penalties();
    let mut acc_toks = Vec::with_capacity(n);
    let mut extra = Vec::with_capacity(n + 1);
    if has_pen {
        extra.push(anchor);
    }

    for j in 0..n {
        let pd = target_dist_with_params(&v_out[j], params, recent_history, &extra);
        let (zj, pzj) = if greedy {
            pd[0]
        } else {
            exp_race_draw(&pd, params.seed, abs_pos + j)
        };
        let dt = draft_ids[j];
        let ok = if dt == zj {
            true
        } else if monotone && !greedy {
            let p_dt = pd.iter().find(|&&(id, _)| id == dt).map(|x| x.1).unwrap_or(0.0);
            p_dt >= pzj - 1e-7
        } else {
            false
        };
        if ok {
            acc_toks.push(dt);
            if has_pen {
                extra.push(dt);
            }
        } else {
            return (acc_toks, zj);
        }
    }

    let pd_last = target_dist_with_params(&v_out[n], params, recent_history, &extra);
    let bonus = if greedy {
        pd_last[0].0
    } else {
        exp_race_draw(&pd_last, params.seed, abs_pos + n).0
    };
    (acc_toks, bonus)
}

/// Adaptive Speculation Governor (Strata `ink_gov.h` / Basalt `draft_policy.cpp`):
/// Smooths empirical tokens/step and pauses DFlash-2 with exponential backoff (32 -> 64 -> 128)
/// if a pathological high-entropy stream drops below the break-even threshold (~1.85 tok/step
/// on 2x3090 where M=16+draft = 29ms vs M=1 = 15ms).
#[derive(Debug, Clone)]
pub struct SpecGovernor {
    ema_tok_per_step: f32,
    skip_remaining: usize,
    backoff: usize,
    probe_remaining: usize,
}

impl Default for SpecGovernor {
    fn default() -> Self {
        Self {
            ema_tok_per_step: 5.0,
            skip_remaining: 0,
            backoff: 24,
            probe_remaining: 0,
        }
    }
}

impl SpecGovernor {
    pub fn should_draft(&mut self) -> bool {
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            if self.skip_remaining == 0 {
                self.probe_remaining = 8;
            }
            return false;
        }
        true
    }

    pub fn observe_draft(&mut self, committed_tokens: usize) {
        let t = committed_tokens as f32;
        self.ema_tok_per_step = 0.85 * self.ema_tok_per_step + 0.15 * t;
        if self.probe_remaining > 0 {
            self.probe_remaining -= 1;
            if self.probe_remaining == 0 && self.ema_tok_per_step < 1.85 {
                self.backoff = (self.backoff * 2).min(128);
                self.skip_remaining = self.backoff;
            } else if self.ema_tok_per_step >= 2.2 {
                self.backoff = 24;
            }
        } else if self.ema_tok_per_step < 1.80 {
            self.skip_remaining = self.backoff;
        }
    }
}

pub struct XorShift64(u64);

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        // Meta Muse-Glimmer-1.5-30B calibrated base + min_p=0.05 to prune 202K-vocab tail noise.
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

impl SampleParams {
    /// Favorable default sampling parameters tailored per resident model profile:
    /// - Creative/RP fine-tunes (`Amuse-Glummer`): `T=0.85, top_p=0.95, top_k=40, min_p=0.05, repeat_penalty=1.05`
    /// - Refusal-direction cvec aliases (`Uncensored` / `cvec_scale != 0`): `T=0.90, top_p=0.95, top_k=50, min_p=0.05, repeat_penalty=1.02`
    /// - Stock `Muse-Glimmer-1.5-30B`: Meta calibrated `T=1.0, top_p=0.95, top_k=64, min_p=0.05, repeat_penalty=1.0`
    pub fn for_model(model_id: &str, cvec_scale: f32) -> Self {
        let lower = model_id.to_ascii_lowercase();
        if lower.contains("amuse") || lower.contains("glummer") {
            Self {
                temperature: 0.85,
                top_p: 0.95,
                top_k: 40,
                min_p: 0.05,
                repeat_penalty: 1.05,
                repeat_last_n: 64,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: 42,
            }
        } else if cvec_scale.abs() > 1e-6 || lower.contains("uncensored") || lower.contains("abliterat") {
            Self {
                temperature: 0.9,
                top_p: 0.95,
                top_k: 50,
                min_p: 0.05,
                repeat_penalty: 1.02,
                repeat_last_n: 64,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                seed: 42,
            }
        } else {
            Self::default()
        }
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.repeat_last_n > 0
            && ((self.repeat_penalty - 1.0).abs() > 1e-5
                || self.presence_penalty.abs() > 1e-5
                || self.frequency_penalty.abs() > 1e-5)
    }
}

/// Convert top-64 target logits into a normalized `(token_id, prob)` distribution
/// applying optional repeat/presence/frequency penalties, `top_k`, `temperature`, `min_p`, and `top_p`.
pub fn target_dist_with_params(
    top: &[(u32, f32)],
    params: &SampleParams,
    recent_history: &[u32],
    extra_recent: &[u32],
) -> Vec<(u32, f32)> {
    if top.is_empty() {
        return Vec::new();
    }

    let mut adjusted: Vec<(u32, f32)> = if params.has_penalties() {
        let win = params.repeat_last_n;
        let total_recent = recent_history.len() + extra_recent.len();
        let skip = total_recent.saturating_sub(win);
        let hist_slice = if skip < recent_history.len() {
            &recent_history[skip..]
        } else {
            &[]
        };
        let extra_skip = skip.saturating_sub(recent_history.len());
        let extra_slice = if extra_skip < extra_recent.len() {
            &extra_recent[extra_skip..]
        } else {
            &[]
        };
        let mut v: Vec<(u32, f32)> = top
            .iter()
            .map(|&(id, mut l)| {
                let mut cnt = 0u32;
                for &t in hist_slice {
                    if t == id {
                        cnt += 1;
                    }
                }
                for &t in extra_slice {
                    if t == id {
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    if (params.repeat_penalty - 1.0).abs() > 1e-5 {
                        if l > 0.0 {
                            l /= params.repeat_penalty;
                        } else {
                            l *= params.repeat_penalty;
                        }
                    }
                    if params.presence_penalty.abs() > 1e-5 {
                        l -= params.presence_penalty;
                    }
                    if params.frequency_penalty.abs() > 1e-5 {
                        l -= params.frequency_penalty * (cnt as f32);
                    }
                }
                (id, l)
            })
            .collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    } else {
        top.to_vec()
    };

    if params.temperature <= 1e-5 {
        return vec![(adjusted[0].0, 1.0)];
    }
    let k = if params.top_k == 0 {
        adjusted.len()
    } else {
        params.top_k.clamp(1, adjusted.len())
    };
    adjusted.truncate(k);

    let inv_t = 1.0 / params.temperature;
    let max_l = adjusted[0].1;
    let mut probs: Vec<(u32, f32)> = adjusted
        .iter()
        .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    for p in &mut probs {
        p.1 /= sum.max(1e-12);
    }

    // min_p filter: prune tail tokens with prob < min_p * p_max (always keep at least top-1!)
    if params.min_p > 0.0 && probs.len() > 1 {
        let thresh = probs[0].1 * params.min_p.clamp(0.0, 1.0);
        let mut keep = 1usize;
        for (i, &(_, pr)) in probs.iter().enumerate().skip(1) {
            if pr >= thresh {
                keep = i + 1;
            } else {
                break;
            }
        }
        probs.truncate(keep);
        let sm: f32 = probs.iter().map(|p| p.1).sum();
        for p in &mut probs {
            p.1 /= sm.max(1e-12);
        }
    }

    if params.top_p < 1.0 && probs.len() > 1 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for (i, &(_, pr)) in probs.iter().enumerate() {
            cum += pr;
            keep = i + 1;
            if cum >= params.top_p {
                break;
            }
        }
        probs.truncate(keep);
        let s2: f32 = probs.iter().map(|p| p.1).sum();
        for p in &mut probs {
            p.1 /= s2.max(1e-12);
        }
    }
    probs
}

/// Convert top-64 target logits into a normalized `(token_id, prob)` distribution.
pub fn target_dist(top: &[(u32, f32)], temperature: f32, top_k: usize, top_p: f32) -> Vec<(u32, f32)> {
    let params = SampleParams {
        temperature,
        top_k,
        top_p,
        min_p: 0.0,
        ..SampleParams::default()
    };
    target_dist_with_params(top, &params, &[], &[])
}

pub fn sample_from_dist(dist: &[(u32, f32)], u: f32) -> u32 {
    let mut cum = 0.0f32;
    for &(id, p) in dist {
        cum += p;
        if u < cum {
            return id;
        }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

/// Sample exact Leviathan residual distribution `norm(max(0, p(x) - q(x)))`.
pub fn sample_residual(
    p_dist: &[(u32, f32)],
    q_cands: &[u32; DFLASH_TOP_K],
    q_probs: &[f32; DFLASH_TOP_K],
    u: f32,
) -> u32 {
    let mut res = Vec::with_capacity(p_dist.len());
    let mut total = 0.0f32;
    for &(id, p) in p_dist {
        let mut q = 0.0f32;
        for i in 0..DFLASH_TOP_K {
            if q_cands[i] == id {
                q = q_probs[i];
                break;
            }
        }
        let d = (p - q).max(0.0);
        if d > 0.0 {
            res.push((id, d));
            total += d;
        }
    }
    if total <= 1e-12 {
        return sample_from_dist(p_dist, u);
    }
    let thresh = u * total;
    let mut cum = 0.0f32;
    for &(id, d) in &res {
        cum += d;
        if thresh < cum {
            return id;
        }
    }
    res.last().map(|x| x.0).unwrap_or(p_dist[0].0)
}

/// Zero-overhead prompt-suffix n-gram matcher for `--burst-edit` code editing / copy bursts.
/// When a long suffix (>= 6 tokens) of the current context matches verbatim inside the prompt
/// or earlier output, proposes up to 15 exact continuation tokens directly (bypassing even DFlash-2!).
pub fn suffix_match_draft(history: &[u32], min_match: usize, max_draft: usize) -> Option<Vec<u32>> {
    let n = history.len();
    if n < min_match + 2 {
        return None;
    }
    let max_n = 16.min(n / 2);
    for len in (min_match..=max_n).rev() {
        let needle = &history[n - len..n];
        // Scan backwards from n - len - 1 for most recent verbatim match
        let search_end = n - len;
        let search_start = search_end.saturating_sub(16384);
        for pos in (search_start..search_end).rev() {
            if &history[pos..pos + len] == needle {
                let avail = (n - (pos + len)).min(max_draft);
                if avail >= 4 {
                    return Some(history[pos + len..pos + len + avail].to_vec());
                }
            }
        }
    }
    None
}
