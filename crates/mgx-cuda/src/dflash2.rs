//! Native Dual-GPU DFlash-2 Block-16 Speculative Drafter for `Muse-Glimmer-1.5-30B`.
//!
//! Wave-1B Upgrades:
//! - SM86 FP16 Tensor-Core Split-KV Bidirectional Attention (`4 Q heads x 4 tokens = 16 Q rows/CTA`)
//!   + Fused Split-Merge & Dynamic INT8 Quant (eliminates 64x redundant KV reads & 5 quant launches)
//! - 2-GPU Split Basalt 2-Bit Q2 LM-Head Proxy (`m16n8k32.u8.s8`) + Exact FRAC_Q4_G256 Top-128 Rescore
//!   (runs GPU0 `lm_head_lo` + `sel_hproj` in parallel with GPU1 `lm_head_hi`, freeing 336 MB on GPU0!)
//! - Speculative Overlapped `commit_context` on GPU0 `side` stream inside `M=16` verify CUDA Graph
//!   (fires right after Layer 49 tap capture, hiding `fc` + 5-layer context K/V behind target layers 49-51 + lm_head!)
//! - Static pre-uploaded MASK embedding (13 KB single-anchor upload vs 213 KB)
//! - In-graph async D2H of `cand_i[15, 16]` + full bilinear `scores[15, 16, 16]` lattice for exact
//!   Markov walk, Verify-16 Tree, and Zero Entropy Speculation (ZE / MZE)!

use anyhow::{bail, Result};
use mgx_core::{DType, HostEmbedTable, MgxFile};
use serde::Deserialize;

use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{Tp2Exchange, SYNC_SLOT_DF_TOPK, SYNC_SLOT_DF_XQ};
use crate::model::{MAX_CHUNK_M, SWA_RING_CAP};
use crate::weights::{load_f32_buf, repack_fq4_slice, upload_fq4, Fq4Matrix, Q2LmHead, Q2_SCREEN_CTAS};

pub const DFLASH_BLOCK_SIZE: usize = 16;
pub const DFLASH_NUM_SLOTS: usize = 15;
pub const DFLASH_TOP_K: usize = 16;
pub const DFLASH_MASK_TOKEN_ID: u32 = 201818;
pub const DFLASH_TAPS: [usize; 5] = [1, 13, 25, 37, 49];
pub const DFLASH_ATTN_SPLITS: usize = 4;

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub sliding_window: usize,
}

#[derive(Debug, Clone)]
pub struct DraftBlockResult {
    pub draft_ids: [u32; DFLASH_NUM_SLOTS],
    pub cand_ids: [[u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    pub q_probs: [[f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    /// Full `[15, 16, 16]` bilinear transition lattice `[slot][pred_idx][cand_idx]`
    /// (for Verify-16 Tree & Stanford Zero Entropy Speculation ZE/MZE!).
    pub scores: [[[f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
}

/// Pure-CPU <3 us exact Markov walk over `scores[15][16][16]` (matches GPU walk bit-for-bit!).
pub fn selector_markov_walk(
    cand_ids: &[[u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    scores: &[[[f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS],
    temperature: f32,
    uniforms: &[f32; DFLASH_NUM_SLOTS],
) -> ([u32; DFLASH_NUM_SLOTS], [[f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS]) {
    let greedy = temperature <= 1e-5;
    let mut draft_ids = [0u32; DFLASH_NUM_SLOTS];
    let mut q_probs = [[0.0f32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
    let mut prev_idx = 0usize;
    for e in 0..DFLASH_NUM_SLOTS {
        let p = if e == 0 { 0 } else { prev_idx };
        let row = &scores[e][p];
        let chosen = if greedy {
            let mut best_c = 0usize;
            let mut best_v = row[0];
            for c in 1..DFLASH_TOP_K {
                if row[c] > best_v {
                    best_v = row[c];
                    best_c = c;
                }
            }
            q_probs[e][best_c] = 1.0;
            best_c
        } else {
            let inv_t = 1.0 / temperature;
            let mut mx = f32::NEG_INFINITY;
            for &s in row {
                let v = s * inv_t;
                if v > mx {
                    mx = v;
                }
            }
            let mut sm = 0.0f32;
            for c in 0..DFLASH_TOP_K {
                let ep = (row[c] * inv_t - mx).exp();
                q_probs[e][c] = ep;
                sm += ep;
            }
            let inv_sm = 1.0 / sm.max(1e-12);
            let u = uniforms[e];
            let mut cdf = 0.0f32;
            let mut pick = DFLASH_TOP_K - 1;
            let mut found = false;
            for c in 0..DFLASH_TOP_K {
                q_probs[e][c] *= inv_sm;
                cdf += q_probs[e][c];
                if !found && cdf > u {
                    pick = c;
                    found = true;
                }
            }
            pick
        };
        draft_ids[e] = cand_ids[e][chosen];
        prev_idx = chosen;
    }
    (draft_ids, q_probs)
}

struct DFlashKernels {
    quant_bf16_to_i8_g256: Kernel,
    rmsnorm_quant_i8_g256: Kernel,
    swiglu_quant_i8_g256: Kernel,
    gemv_fq4_i8: Kernel,
    gemm_fq4_i8_mma: Kernel,
    gemm_fq4_i8_mma_bn64: Kernel,
    gemm_fq4_i8_mma_prefill: Kernel,
    gemm_fq4_i8_mma_prefill64: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    topk64_stage2: Kernel,
    q2_prep_x_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    tp2_publish_df_xq_wc: Kernel,
    dflash_init_block_res: Kernel,
    dflash_rmsnorm_bf16: Kernel,
    dflash_conv_prepare_quant_i8_g256: Kernel,
    dflash_conv_finish_add_rmsnorm: Kernel,
    dflash_ctx_kv_write: Kernel,
    dflash_block_qk_norm_rope: Kernel,
    dflash_bidir_attn_tc_s1: Kernel,
    dflash_attn_merge_quant_i8_g256: Kernel,
    dflash_merge_two_halves_top16: Kernel,
    dflash_selector_scores: Kernel,
}

impl DFlashKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            quant_bf16_to_i8_g256: gpu.kernel("quant_bf16_to_i8_g256")?,
            rmsnorm_quant_i8_g256: gpu.kernel("rmsnorm_quant_i8_g256")?,
            swiglu_quant_i8_g256: gpu.kernel("swiglu_quant_i8_g256")?,
            gemv_fq4_i8: gpu.kernel("gemv_fq4_i8")?,
            gemm_fq4_i8_mma: gpu.kernel("gemm_fq4_i8_mma")?,
            gemm_fq4_i8_mma_bn64: gpu.kernel("gemm_fq4_i8_mma_bn64")?,
            gemm_fq4_i8_mma_prefill: gpu.kernel("gemm_fq4_i8_mma_prefill")?,
            gemm_fq4_i8_mma_prefill64: gpu.kernel("gemm_fq4_i8_mma_prefill64")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            tp2_publish_df_xq_wc: gpu.kernel("tp2_publish_df_xq_wc")?,
            dflash_init_block_res: gpu.kernel("dflash_init_block_res")?,
            dflash_rmsnorm_bf16: gpu.kernel("dflash_rmsnorm_bf16")?,
            dflash_conv_prepare_quant_i8_g256: gpu.kernel("dflash_conv_prepare_quant_i8_g256")?,
            dflash_conv_finish_add_rmsnorm: gpu.kernel("dflash_conv_finish_add_rmsnorm")?,
            dflash_ctx_kv_write: gpu.kernel("dflash_ctx_kv_write")?,
            dflash_block_qk_norm_rope: gpu.kernel("dflash_block_qk_norm_rope")?,
            dflash_bidir_attn_tc_s1: gpu.kernel("dflash_bidir_attn_tc_s1")?,
            dflash_attn_merge_quant_i8_g256: gpu.kernel("dflash_attn_merge_quant_i8_g256")?,
            dflash_merge_two_halves_top16: gpu.kernel("dflash_merge_two_halves_top16")?,
            dflash_selector_scores: gpu.kernel("dflash_selector_scores")?,
        })
    }
}

struct DFlashG1Kernels {
    tp2_pull_df_xq_to_vram: Kernel,
    q2_prep_x_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    topk64_stage2: Kernel,
}

impl DFlashG1Kernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            tp2_pull_df_xq_to_vram: gpu.kernel("tp2_pull_df_xq_to_vram")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
        })
    }
}

struct DFlashLayer {
    in_norm: Buf,
    post_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    attn_base: Buf,  // [2, 2, H] bf16
    attn_kproj: Buf, // [1664, H] bf16
    mlp_base: Buf,   // [2, 2, H] bf16
    mlp_kproj: Buf,  // [1664, H] bf16
    qkv_proj: Fq4Matrix,
    kv_sc_off_gm: Buf, // [H/256, 2*KV] half2 group-major slice for context K/V commit!
    o_proj: Fq4Matrix,
    mlp_gu: Fq4Matrix,
    mlp_dn: Fq4Matrix,
    k_ring: Buf, // [SWA_RING_CAP, 8, 128] fp16
    v_ring: Buf, // [SWA_RING_CAP, 8, 128] fp16
}

pub struct DFlash2Engine {
    pub cfg: DFlash2Config,
    pub vram_bytes: usize,
    k: DFlashKernels,
    k_g1: Option<DFlashG1Kernels>,
    fc: Fq4Matrix,
    hidden_norm: Buf,
    norm: Buf,
    sel_hproj: Buf, // [256, H] bf16
    sel_pred: Buf,  // [V, 256] bf16
    sel_succ: Buf,  // [V, 256] bf16
    layers: Vec<DFlashLayer>,
    // Pre-uploaded MASK embedding + single-anchor device buffer (13 KB H2D/step!)
    mask_emb_dev: Buf,
    anchor_emb_dev: Buf,
    host_anchor_emb: HostBuf,
    // Events for speculative overlapped commit_context inside GPU0 M=16 verify graph!
    pub ev_taps_ready: Event,
    pub ev_ctx_done: Event,
    // Separate scratch for context commit (100% disjoint from draft block buffers!)
    ctx_xq: Buf,
    ctx_x_scale: Buf,
    ctx_x_gsum: Buf,
    ctx_h: Buf,
    ctx_kv: Buf,
    // Scratch buffers for 16-token draft block on GPU0
    pos_dev: Buf,
    anchor_dev: Buf,
    xq: Buf,        // [16, max(H, I)] i8
    x_scale: Buf,   // [16] f32
    x_gsum: Buf,    // [16, max(H, I)/256] f32
    res: Buf,       // [16, H] bf16
    x_norm: Buf,    // [16, H] bf16
    conv_coeff: Buf,// [16, 1664] f32
    qkv_blk: Buf,   // [16, 6144] bf16
    q_rot: Buf,     // [16, 32, 128] fp16
    k_blk: Buf,     // [16, 8, 128] fp16
    v_blk: Buf,     // [16, 8, 128] fp16
    df_part_o: Buf, // [16, 32, DFLASH_ATTN_SPLITS, 128] f32
    df_part_ml: Buf,// [16, 32, DFLASH_ATTN_SPLITS, 2] f32
    sub_out: Buf,   // [16, H] bf16
    mlp_gu_out: Buf,// [16, 2 * I] bf16
    // Q2 proxy scratch + fallback FQ4 logits on GPU0
    q2_gsum32: Buf,
    q2_cand_val: Buf,
    q2_cand_id: Buf,
    tk_part_v: Buf,
    tk_part_i: Buf,
    tk_v0: Buf,
    tk_i0: Buf,
    cand_v: Buf,
    cand_i: Buf,
    proj_h: Buf,
    scores: Buf,
    // Pinned host output buffers populated via async D2H inside the draft CUDA graph!
    host_cand_i: HostBuf, // [15, 16] i32
    host_scores: HostBuf, // [15, 16, 16] f32
    // GPU1 VRAM staging + Q2/FQ4 scratch for 2-GPU split draft lm_head (zero PCIe thrashing!)
    g1_xq: Option<Buf>,
    g1_x_scale: Option<Buf>,
    g1_x_gsum: Option<Buf>,
    g1_q2_gsum32: Option<Buf>,
    g1_q2_cand_val: Option<Buf>,
    g1_q2_cand_id: Option<Buf>,
    g1_tk_part_v: Option<Buf>,
    g1_tk_part_i: Option<Buf>,
    // Captured Dual-GPU CUDA Graphs for the full draft step!
    draft_graph_g0: Option<GraphExec>,
    draft_graph_g1: Option<GraphExec>,
    // Wave-4 Host Ring Log: stores quantized/BF16 `ctx_h` per position for instant multi-turn ring restore!
    pub ring_log_ctx_h: Vec<u16>, // [pos * H] BF16 (compact ring history for >512 rollback restore)
    pub ring_log_len: usize,
}

fn load_bf16_buf(gpu: &Gpu, mgx: &MgxFile, name: &str) -> Result<Buf> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::BF16 {
        bail!("{name}: expected BF16, got {:?}", meta.dtype);
    }
    gpu.upload(raw)
}

impl DFlash2Engine {
    pub fn load(
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        draft_mgx: &MgxFile,
        _tp_size: usize,
    ) -> Result<Self> {
        let cfg: DFlash2Config = serde_json::from_value(draft_mgx.header.config.clone())?;
        let h = cfg.hidden_size;
        let i_full = cfg.intermediate_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let k = DFlashKernels::load(gpu0)?;
        let k_g1 = match gpu1 {
            Some(g1) => Some(DFlashG1Kernels::load(g1)?),
            None => None,
        };

        gpu0.bind();
        let (qw_fc, so_fc) = repack_fq4_slice(draft_mgx, "fc.weight", 0, h, 0, 5 * h)?;
        let fc = upload_fq4(gpu0, &qw_fc, &so_fc, h, 5 * h)?;
        let hidden_norm = load_f32_buf(gpu0, draft_mgx, "hidden_norm.weight")?;
        let norm = load_f32_buf(gpu0, draft_mgx, "norm.weight")?;
        let sel_hproj = load_bf16_buf(gpu0, draft_mgx, "candidate_selector.hidden_projection.weight")?;
        let sel_pred = load_bf16_buf(gpu0, draft_mgx, "candidate_selector.predecessor_codebook")?;
        let sel_succ = load_bf16_buf(gpu0, draft_mgx, "candidate_selector.successor_codebook")?;

        // Pre-upload static MASK token embedding once (eliminates 15/16 of per-draft H2D!)
        let mut mask_host = vec![0u16; h];
        embed.gather_into(&[DFLASH_MASK_TOKEN_ID], &mut mask_host);
        let mask_emb_dev = gpu0.upload(&mask_host)?;
        let anchor_emb_dev = gpu0.alloc_zeroed(h * 2)?;
        let host_anchor_emb = HostBuf::new(h * 2, false)?;

        let mut vram_bytes = fc.qw.bytes
            + fc.sc_off.bytes
            + hidden_norm.bytes
            + norm.bytes
            + sel_hproj.bytes
            + sel_pred.bytes
            + sel_succ.bytes
            + mask_emb_dev.bytes;

        let ring_bytes = SWA_RING_CAP * cfg.num_key_value_heads * cfg.head_dim * 2;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let in_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.input_layernorm.weight"))?;
            let post_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let q_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.self_attn.q_norm.weight"))?;
            let k_norm = load_f32_buf(gpu0, draft_mgx, &format!("{lp}.self_attn.k_norm.weight"))?;
            let attn_base = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.attention_conv.base_kernel"))?;
            let attn_kproj = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.attention_conv.kernel_projection.weight"))?;
            let mlp_base = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.mlp_conv.base_kernel"))?;
            let mlp_kproj = load_bf16_buf(gpu0, draft_mgx, &format!("{lp}.mlp_conv.kernel_projection.weight"))?;

            let (qw_q, so_q) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.q_proj.weight"), 0, q_full, 0, h)?;
            let (qw_k, so_k) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.k_proj.weight"), 0, kv_full, 0, h)?;
            let (qw_v, so_v) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.v_proj.weight"), 0, kv_full, 0, h)?;
            let mut qw_qkv = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len());
            qw_qkv.extend_from_slice(&qw_q);
            qw_qkv.extend_from_slice(&qw_k);
            qw_qkv.extend_from_slice(&qw_v);
            let mut so_qkv = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len());
            so_qkv.extend_from_slice(&so_q);
            so_qkv.extend_from_slice(&so_k);
            so_qkv.extend_from_slice(&so_v);
            let qkv_proj = upload_fq4(gpu0, &qw_qkv, &so_qkv, q_full + 2 * kv_full, h)?;
            let n_grp_h = h / 256;
            let kv_n = 2 * kv_full;
            let mut kv_so_gm_host = vec![0u32; n_grp_h * kv_n];
            for g in 0..n_grp_h {
                for r in 0..kv_n {
                    kv_so_gm_host[g * kv_n + r] = so_qkv[(q_full + r) * n_grp_h + g];
                }
            }
            let kv_sc_off_gm = gpu0.upload(&kv_so_gm_host)?;

            let (qw_o, so_o) = repack_fq4_slice(draft_mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, 0, q_full)?;
            let o_proj = upload_fq4(gpu0, &qw_o, &so_o, h, q_full)?;

            let (qw_mg, so_mg) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.gate_proj.weight"), 0, i_full, 0, h)?;
            let (qw_mu, so_mu) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.up_proj.weight"), 0, i_full, 0, h)?;
            let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
            qw_gu.extend_from_slice(&qw_mg);
            qw_gu.extend_from_slice(&qw_mu);
            let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
            so_gu.extend_from_slice(&so_mg);
            so_gu.extend_from_slice(&so_mu);
            let mlp_gu = upload_fq4(gpu0, &qw_gu, &so_gu, 2 * i_full, h)?;

            let (qw_dn, so_dn) = repack_fq4_slice(draft_mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, 0, i_full)?;
            let mlp_dn = upload_fq4(gpu0, &qw_dn, &so_dn, h, i_full)?;

            let k_ring = gpu0.alloc_zeroed(ring_bytes)?;
            let v_ring = gpu0.alloc_zeroed(ring_bytes)?;

            vram_bytes += in_norm.bytes + post_norm.bytes + q_norm.bytes + k_norm.bytes
                + attn_base.bytes + attn_kproj.bytes + mlp_base.bytes + mlp_kproj.bytes
                + qkv_proj.qw.bytes + qkv_proj.sc_off.bytes
                + o_proj.qw.bytes + o_proj.sc_off.bytes
                + mlp_gu.qw.bytes + mlp_gu.sc_off.bytes
                + mlp_dn.qw.bytes + mlp_dn.sc_off.bytes
                + k_ring.bytes + v_ring.bytes;

            layers.push(DFlashLayer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_base,
                attn_kproj,
                mlp_base,
                mlp_kproj,
                qkv_proj,
                kv_sc_off_gm,
                o_proj,
                mlp_gu,
                mlp_dn,
                k_ring,
                v_ring,
            });
        }

        let n_q = cfg.num_attention_heads;
        let max_blk_k = h.max(i_full);
        let ng_conv = h / 16;

        let (g1_xq, g1_x_scale, g1_x_gsum, g1_q2_gsum32, g1_q2_cand_val, g1_q2_cand_id, g1_tk_part_v, g1_tk_part_i) =
            if let Some(g1) = gpu1 {
                g1.bind();
                (
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * h)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 256) * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?),
                    Some(g1.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?),
                )
            } else {
                (None, None, None, None, None, None, None, None)
            };

        gpu0.bind();
        let ev_taps_ready = gpu0.event()?;
        let ev_ctx_done = gpu0.event()?;

        let s = Self {
            cfg,
            vram_bytes,
            k,
            k_g1,
            fc,
            hidden_norm,
            norm,
            sel_hproj,
            sel_pred,
            sel_succ,
            layers,
            mask_emb_dev,
            anchor_emb_dev,
            host_anchor_emb,
            ev_taps_ready,
            ev_ctx_done,
            ctx_xq: gpu0.alloc_zeroed(MAX_CHUNK_M * 5 * h)?,
            ctx_x_scale: gpu0.alloc_zeroed(MAX_CHUNK_M * 4)?,
            ctx_x_gsum: gpu0.alloc_zeroed(MAX_CHUNK_M * (5 * h / 256) * 4)?,
            ctx_h: gpu0.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            ctx_kv: gpu0.alloc_zeroed(MAX_CHUNK_M * 2 * kv_full * 2)?,
            pos_dev: gpu0.alloc_zeroed(4)?,
            anchor_dev: gpu0.alloc_zeroed(4)?,
            xq: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * max_blk_k)?,
            x_scale: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * 4)?,
            x_gsum: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * (max_blk_k / 256) * 4)?,
            res: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            x_norm: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            conv_coeff: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * 4 * ng_conv * 4)?,
            qkv_blk: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * (q_full + 2 * kv_full) * 2)?,
            q_rot: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * q_full * 2)?,
            k_blk: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * kv_full * 2)?,
            v_blk: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * kv_full * 2)?,
            df_part_o: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * n_q * DFLASH_ATTN_SPLITS * 128 * 4)?,
            df_part_ml: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * n_q * DFLASH_ATTN_SPLITS * 2 * 4)?,
            sub_out: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * h * 2)?,
            mlp_gu_out: gpu0.alloc_zeroed(DFLASH_BLOCK_SIZE * 2 * i_full * 2)?,
            q2_gsum32: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * (h / 32) * 4)?,
            q2_cand_val: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            q2_cand_id: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 2 * 4)?,
            tk_part_v: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_i: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_v0: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            tk_i0: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            cand_v: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            cand_i: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4)?,
            proj_h: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * 256 * 4)?,
            scores: gpu0.alloc_zeroed(DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K * 4)?,
            host_cand_i: HostBuf::new(DFLASH_NUM_SLOTS * DFLASH_TOP_K * 4, false)?,
            host_scores: HostBuf::new(DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K * 4, false)?,
            g1_xq,
            g1_x_scale,
            g1_x_gsum,
            g1_q2_gsum32,
            g1_q2_cand_val,
            g1_q2_cand_id,
            g1_tk_part_v,
            g1_tk_part_i,
            draft_graph_g0: None,
            draft_graph_g1: None,
            ring_log_ctx_h: Vec::new(),
            ring_log_len: 0,
        };
        let head_mode = if std::env::var("MGX_Q2_HEAD").ok().as_deref() == Some("1") { "Q2" } else { "FQ4" };
        eprintln!(
            "[mgx] DFlash-2 drafter loaded: {:.2} GB GPU0 VRAM (TC split-KV attn + 2-GPU {} split lm_head + overlapped ctx commit)",
            s.vram_bytes as f64 / 1e9,
            head_mode
        );
        Ok(s)
    }

    fn launch_fq4_on(
        &self,
        gpu: &Gpu,
        side: bool,
        qw_ptr: u64,
        so_rm_ptr: u64,
        so_gm_ptr: u64,
        xq_ptr: u64,
        xsc_ptr: u64,
        xgs_ptr: u64,
        out_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let do_launch = |kern: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]| -> Result<()> {
            if side {
                gpu.launch_side(kern, grid, block, 0, args)
            } else {
                gpu.launch(kern, grid, block, 0, args)
            }
        };
        if m <= 4 {
            do_launch(
                self.k.gemv_fq4_i8,
                ((n as u32).div_ceil(8), m as u32, 1),
                128,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_rm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m <= 16 {
            let (kern, bn, blk) = if n >= 8192 {
                (self.k.gemm_fq4_i8_mma_bn64, 64u32, 128u32)
            } else {
                (self.k.gemm_fq4_i8_mma, 32u32, 128u32)
            };
            do_launch(
                kern,
                ((n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1),
                blk,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else if m >= 64 {
            do_launch(
                self.k.gemm_fq4_i8_mma_prefill64,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                256,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        } else {
            do_launch(
                self.k.gemm_fq4_i8_mma_prefill,
                ((n as u32).div_ceil(64), (m as u32).div_ceil(32), 1),
                128,
                &[
                    Arg::P(qw_ptr),
                    Arg::P(so_gm_ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(n as i32),
                    Arg::I(k as i32),
                ],
            )
        }
    }

    /// Enqueue speculative context commit on GPU0's `side` stream (CUDA-Graph-capturable!).
    /// Runs completely in parallel with Target layers 49-51 + Target `lm_head`!
    pub fn enqueue_commit_context_side(
        &self,
        gpu: &Gpu,
        taps_ptr: u64,
        pos_dev_ptr: u64,
        n_tokens: usize,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        gpu.launch_side(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            true,
            self.fc.qw.ptr,
            self.fc.sc_off.ptr,
            self.fc.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch_side(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            self.launch_fq4_on(
                gpu,
                true,
                dl.qkv_proj.qw.ptr + kv_qw_off,
                dl.qkv_proj.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch_side(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(pos_dev_ptr),
                    Arg::I(0),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Synchronous context commit on GPU0 main stream (used for prefill & non-16 chunks).
    pub fn commit_context(&mut self, gpu: &Gpu, taps_ptr: u64, n_tokens: usize, start_pos: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        assert!(n_tokens <= MAX_CHUNK_M);
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;

        gpu.launch(
            self.k.quant_bf16_to_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(taps_ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I((5 * h) as i32),
            ],
        )?;
        self.launch_fq4_on(
            gpu,
            false,
            self.fc.qw.ptr,
            self.fc.sc_off.ptr,
            self.fc.sc_off_gm.ptr,
            self.ctx_xq.ptr,
            self.ctx_x_scale.ptr,
            self.ctx_x_gsum.ptr,
            self.ctx_h.ptr,
            n_tokens,
            h,
            5 * h,
        )?;
        gpu.launch(
            self.k.rmsnorm_quant_i8_g256,
            (n_tokens as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.ctx_h.ptr),
                Arg::P(self.hidden_norm.ptr),
                Arg::P(self.ctx_xq.ptr),
                Arg::P(self.ctx_x_scale.ptr),
                Arg::P(self.ctx_x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(self.cfg.rms_norm_eps),
            ],
        )?;

        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];
            self.launch_fq4_on(
                gpu,
                false,
                dl.qkv_proj.qw.ptr + kv_qw_off,
                dl.qkv_proj.sc_off.ptr + kv_so_off,
                dl.kv_sc_off_gm.ptr,
                self.ctx_xq.ptr,
                self.ctx_x_scale.ptr,
                self.ctx_x_gsum.ptr,
                self.ctx_kv.ptr,
                n_tokens,
                2 * kv_full,
                h,
            )?;
            gpu.launch(
                self.k.dflash_ctx_kv_write,
                (n_kv as u32, n_tokens as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.ctx_kv.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(0),
                    Arg::I(start_pos as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::F(500000.0f32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
        }
        Ok(())
    }

    /// Wave-4: Append `n_tokens` of `ctx_h` from GPU0 into the host ring log (for fast >512 rollback restore!).
    pub fn record_ring_log(&mut self, gpu: &Gpu, start_pos: usize, n_tokens: usize) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let end_pos = start_pos + n_tokens;
        let data: Vec<u16> = gpu.download(self.ctx_h.ptr, n_tokens * h)?;
        if self.ring_log_ctx_h.len() < end_pos * h {
            self.ring_log_ctx_h.resize(end_pos * h, 0);
        }
        self.ring_log_ctx_h[start_pos * h..end_pos * h].copy_from_slice(&data);
        self.ring_log_len = end_pos;
        Ok(())
    }

    /// Wave-4: Re-materialize the last `min(target_pos, 2048)` entries of the DFlash-2 SWA KV ring
    /// directly from the host `ctx_h` log in ~2 ms (zero target model re-prefill!).
    pub fn restore_ring_from_log(&mut self, gpu: &Gpu, target_pos: usize) -> Result<bool> {
        if target_pos == 0 {
            return Ok(true);
        }
        if target_pos > self.ring_log_len {
            return Ok(false);
        }
        let h = self.cfg.hidden_size;
        let q_full = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_full = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let n_kv = self.cfg.num_key_value_heads;
        let qw_row_bytes = (h / 8) * 4;
        let so_row_bytes = (h / 256) * 4;
        let kv_qw_off = (q_full * qw_row_bytes) as u64;
        let kv_so_off = (q_full * so_row_bytes) as u64;

        let from = target_pos.saturating_sub(self.cfg.sliding_window);
        let mut p = from;
        while p < target_pos {
            let chunk = (target_pos - p).min(MAX_CHUNK_M);
            let slice = &self.ring_log_ctx_h[p * h..(p + chunk) * h];
            gpu.htod_async(self.ctx_h.ptr, slice)?;
            gpu.launch(
                self.k.rmsnorm_quant_i8_g256,
                (chunk as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.ctx_h.ptr),
                    Arg::P(self.hidden_norm.ptr),
                    Arg::P(self.ctx_xq.ptr),
                    Arg::P(self.ctx_x_scale.ptr),
                    Arg::P(self.ctx_x_gsum.ptr),
                    Arg::I(h as i32),
                    Arg::F(self.cfg.rms_norm_eps),
                ],
            )?;
            for l in 0..self.layers.len() {
                let dl = &self.layers[l];
                self.launch_fq4_on(
                    gpu,
                    false,
                    dl.qkv_proj.qw.ptr + kv_qw_off,
                    dl.qkv_proj.sc_off.ptr + kv_so_off,
                    dl.kv_sc_off_gm.ptr,
                    self.ctx_xq.ptr,
                    self.ctx_x_scale.ptr,
                    self.ctx_x_gsum.ptr,
                    self.ctx_kv.ptr,
                    chunk,
                    2 * kv_full,
                    h,
                )?;
                gpu.launch(
                    self.k.dflash_ctx_kv_write,
                    (n_kv as u32, chunk as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.ctx_kv.ptr),
                        Arg::P(dl.k_norm.ptr),
                        Arg::P(dl.k_ring.ptr),
                        Arg::P(dl.v_ring.ptr),
                        Arg::P(0),
                        Arg::I(p as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::F(500000.0f32),
                        Arg::F(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            p += chunk;
        }
        gpu.sync()?;
        Ok(true)
    }

    pub fn clear_ring_log(&mut self) {
        self.ring_log_len = 0;
    }

    fn enqueue_g0_head_half(
        &self,
        gpu: &Gpu,
        lm_head_lo: &Fq4Matrix,
        q2_lo: Option<&Q2LmHead>,
        out_v: u64,
        out_i: u64,
    ) -> Result<()> {
        if let Some(q2) = q2_lo {
            gpu.launch(
                self.k.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.q2_gsum32.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu.launch(
                self.k.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.q2_cand_val.ptr),
                    Arg::P(self.q2_cand_id.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )
        } else {
            // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO logit HBM write!)
            gpu.launch(
                self.k.lm_head_fq4_i8_mma_bn64_topk,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_lo.qw.ptr),
                    Arg::P(lm_head_lo.sc_off_gm.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_lo.n as i32),
                    Arg::I(lm_head_lo.k as i32),
                    Arg::I(0),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu.launch(
                self.k.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.tk_part_v.ptr),
                    Arg::P(self.tk_part_i.ptr),
                    Arg::P(out_v),
                    Arg::P(out_i),
                    Arg::I((Q2_SCREEN_CTAS * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )
        }
    }

    fn enqueue_g1_draft_head(
        &self,
        gpu1: &Gpu,
        lm_head_hi: &Fq4Matrix,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset: usize,
        ex: &Tp2Exchange,
        flag_val: u32,
    ) -> Result<()> {
        let k1 = self.k_g1.as_ref().unwrap();
        let xq1 = self.g1_xq.as_ref().unwrap();
        let xsc1 = self.g1_x_scale.as_ref().unwrap();
        let xgs1 = self.g1_x_gsum.as_ref().unwrap();
        let h = self.cfg.hidden_size;
        gpu1.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;
        // Pull 101 KB xq ONCE from mapped host memory into GPU1 HBM (~30 us) so lm_head stays 100% L2-resident!
        let n_vec = ((DFLASH_NUM_SLOTS * h) / 16) as u32;
        gpu1.launch(
            k1.tp2_pull_df_xq_to_vram,
            (n_vec.div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(ex.df_xq_g0_to_g1()),
                Arg::P(ex.df_xsc_g0_to_g1()),
                Arg::P(ex.df_xgs_g0_to_g1()),
                Arg::P(xq1.ptr),
                Arg::P(xsc1.ptr),
                Arg::P(xgs1.ptr),
                Arg::I(DFLASH_NUM_SLOTS as i32),
                Arg::I(h as i32),
            ],
        )?;
        if let Some(q2) = q2_hi {
            let gs32 = self.g1_q2_gsum32.as_ref().unwrap();
            let cv = self.g1_q2_cand_val.as_ref().unwrap();
            let ci = self.g1_q2_cand_id.as_ref().unwrap();
            gpu1.launch(
                k1.q2_prep_x_gsum32,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_q2_screen_i8_mma,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(q2.data.ptr),
                    Arg::P(q2.scale.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(gs32.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(q2.n as i32),
                    Arg::I(q2.k as i32),
                ],
            )?;
            gpu1.launch(
                k1.lm_head_fq4_rescore_top128,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(cv.ptr),
                    Arg::P(ci.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
        } else {
            let pv = self.g1_tk_part_v.as_ref().unwrap();
            let pi = self.g1_tk_part_i.as_ref().unwrap();
            gpu1.launch(
                k1.lm_head_fq4_i8_mma_bn64_topk,
                (Q2_SCREEN_CTAS as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(lm_head_hi.qw.ptr),
                    Arg::P(lm_head_hi.sc_off_gm.ptr),
                    Arg::P(xq1.ptr),
                    Arg::P(xsc1.ptr),
                    Arg::P(xgs1.ptr),
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(lm_head_hi.n as i32),
                    Arg::I(lm_head_hi.k as i32),
                    Arg::I(vocab_offset as i32),
                    Arg::F(1.0f32),
                    Arg::F(0.0f32),
                ],
            )?;
            gpu1.launch(
                k1.topk64_stage2,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(pv.ptr),
                    Arg::P(pi.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::I((Q2_SCREEN_CTAS * 4) as i32),
                    Arg::I(DFLASH_TOP_K as i32),
                ],
            )?;
        }
        gpu1.write_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)
    }

    /// Enqueue the full 16-token DFlash-2 forward + 2-GPU split Q2 `lm_head` + top-16 + `CandidateSelector`
    /// lattice + async D2H to pinned host memory on GPU0 (capturable as a single CUDA Graph!).
    fn enqueue_draft_core_g0(
        &self,
        gpu0: &Gpu,
        lm_head_lo: &Fq4Matrix,
        q2_lo: Option<&Q2LmHead>,
        ex: Option<&Tp2Exchange>,
        flag_val: u32,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let i_full = self.cfg.intermediate_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let q_full = n_q * self.cfg.head_dim;
        let kv_full = n_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let kproj_out = 4 * (h / 16); // 1664
        let base_side1_off = (2 * h * 2) as u64;

        // 0. Init res[0] = anchor_emb, res[1..15] = static mask_emb (zero 213 KB H2D!)
        gpu0.launch(
            self.k.dflash_init_block_res,
            (DFLASH_BLOCK_SIZE as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.anchor_emb_dev.ptr),
                Arg::P(self.mask_emb_dev.ptr),
                Arg::P(self.res.ptr),
                Arg::I(h as i32),
            ],
        )?;

        // Layer 0 input_layernorm
        gpu0.launch(
            self.k.dflash_rmsnorm_bf16,
            (DFLASH_BLOCK_SIZE as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.res.ptr),
                Arg::P(self.layers[0].in_norm.ptr),
                Arg::P(self.x_norm.ptr),
                Arg::I(h as i32),
                Arg::F(eps),
            ],
        )?;

        for l in 0..self.layers.len() {
            let dl = &self.layers[l];

            // 1. Attention DFlashGroupedConv prepare + INT8 quant
            gpu0.gemm_bf16(
                self.x_norm.ptr,
                dl.attn_kproj.ptr,
                self.conv_coeff.ptr,
                DFLASH_BLOCK_SIZE,
                h,
                kproj_out,
                kproj_out,
            )?;
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr),
                    Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.attn_base.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::I(h as i32),
                ],
            )?;

            // 2. QKV proj -> QK-norm + RoPE -> SM86 TC Split-KV Bidirectional Attention + Fused INT8 Quant -> o_proj
            self.launch_fq4_on(
                gpu0,
                false,
                dl.qkv_proj.qw.ptr,
                dl.qkv_proj.sc_off.ptr,
                dl.qkv_proj.sc_off_gm.ptr,
                self.xq.ptr,
                self.x_scale.ptr,
                self.x_gsum.ptr,
                self.qkv_blk.ptr,
                DFLASH_BLOCK_SIZE,
                q_full + 2 * kv_full,
                h,
            )?;
            gpu0.launch(
                self.k.dflash_block_qk_norm_rope,
                ((n_q + n_kv) as u32, DFLASH_BLOCK_SIZE as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.qkv_blk.ptr),
                    Arg::P(dl.q_norm.ptr),
                    Arg::P(dl.k_norm.ptr),
                    Arg::P(self.q_rot.ptr),
                    Arg::P(self.k_blk.ptr),
                    Arg::P(self.v_blk.ptr),
                    Arg::P(self.pos_dev.ptr),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::F(500000.0f32),
                    Arg::F(eps),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_bidir_attn_tc_s1,
                (n_kv as u32, 4, DFLASH_ATTN_SPLITS as u32),
                128,
                0,
                &[
                    Arg::P(self.q_rot.ptr),
                    Arg::P(dl.k_ring.ptr),
                    Arg::P(dl.v_ring.ptr),
                    Arg::P(self.k_blk.ptr),
                    Arg::P(self.v_blk.ptr),
                    Arg::P(self.df_part_o.ptr),
                    Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.pos_dev.ptr),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::I(self.cfg.sliding_window as i32),
                    Arg::F(scale),
                ],
            )?;
            gpu0.launch(
                self.k.dflash_attn_merge_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.df_part_o.ptr),
                    Arg::P(self.df_part_ml.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::I(n_q as i32),
                    Arg::I(DFLASH_ATTN_SPLITS as i32),
                ],
            )?;
            self.launch_fq4_on(
                gpu0,
                false,
                dl.o_proj.qw.ptr,
                dl.o_proj.sc_off.ptr,
                dl.o_proj.sc_off_gm.ptr,
                self.xq.ptr,
                self.x_scale.ptr,
                self.x_gsum.ptr,
                self.sub_out.ptr,
                DFLASH_BLOCK_SIZE,
                h,
                q_full,
            )?;

            // 3. Attention conv finish + residual add + post_attention_layernorm -> x_norm
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr),
                    Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.attn_base.ptr + base_side1_off),
                    Arg::P(self.res.ptr),
                    Arg::P(dl.post_norm.ptr),
                    Arg::P(self.x_norm.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::I(h as i32),
                    Arg::F(eps),
                    Arg::I(0),
                ],
            )?;

            // 4. MLP DFlashGroupedConv prepare + INT8 quant -> gate_up -> SwiGLU+INT8 -> down_proj
            gpu0.gemm_bf16(
                self.x_norm.ptr,
                dl.mlp_kproj.ptr,
                self.conv_coeff.ptr,
                DFLASH_BLOCK_SIZE,
                h,
                kproj_out,
                kproj_out,
            )?;
            gpu0.launch(
                self.k.dflash_conv_prepare_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.x_norm.ptr),
                    Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.mlp_base.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::I(h as i32),
                ],
            )?;
            self.launch_fq4_on(
                gpu0,
                false,
                dl.mlp_gu.qw.ptr,
                dl.mlp_gu.sc_off.ptr,
                dl.mlp_gu.sc_off_gm.ptr,
                self.xq.ptr,
                self.x_scale.ptr,
                self.x_gsum.ptr,
                self.mlp_gu_out.ptr,
                DFLASH_BLOCK_SIZE,
                2 * i_full,
                h,
            )?;
            gpu0.launch(
                self.k.swiglu_quant_i8_g256,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.mlp_gu_out.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::I(i_full as i32),
                ],
            )?;
            self.launch_fq4_on(
                gpu0,
                false,
                dl.mlp_dn.qw.ptr,
                dl.mlp_dn.sc_off.ptr,
                dl.mlp_dn.sc_off_gm.ptr,
                self.xq.ptr,
                self.x_scale.ptr,
                self.x_gsum.ptr,
                self.sub_out.ptr,
                DFLASH_BLOCK_SIZE,
                h,
                i_full,
            )?;

            // 5. MLP conv finish + residual add + NEXT input_layernorm (or final norm + quant slots 1..15!)
            let is_last = l + 1 == self.layers.len();
            let next_norm_ptr = if is_last { self.norm.ptr } else { self.layers[l + 1].in_norm.ptr };
            gpu0.launch(
                self.k.dflash_conv_finish_add_rmsnorm,
                (DFLASH_BLOCK_SIZE as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sub_out.ptr),
                    Arg::P(self.conv_coeff.ptr),
                    Arg::P(dl.mlp_base.ptr + base_side1_off),
                    Arg::P(self.res.ptr),
                    Arg::P(next_norm_ptr),
                    Arg::P(self.x_norm.ptr),
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::I(h as i32),
                    Arg::F(eps),
                    Arg::I(is_last as i32),
                ],
            )?;
        }

        // 6. 2-GPU Split Q2/FQ4 lm_head + CandidateSelector hidden_proj!
        if let Some(ex) = ex {
            let n_vec = ((DFLASH_NUM_SLOTS * h) / 16) as u32;
            gpu0.launch(
                self.k.tp2_publish_df_xq_wc,
                (n_vec.div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.xq.ptr),
                    Arg::P(self.x_scale.ptr),
                    Arg::P(self.x_gsum.ptr),
                    Arg::P(ex.df_xq_g0_to_g1()),
                    Arg::P(ex.df_xsc_g0_to_g1()),
                    Arg::P(ex.df_xgs_g0_to_g1()),
                    Arg::I(DFLASH_NUM_SLOTS as i32),
                    Arg::I(h as i32),
                ],
            )?;
            gpu0.write_value(ex.flag_g0_to_g1(SYNC_SLOT_DF_XQ), flag_val)?;

            // Run GPU0 half + sel_hproj while GPU1 runs lm_head_hi in parallel!
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.tk_v0.ptr, self.tk_i0.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;

            gpu0.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_DF_TOPK), flag_val)?;
            gpu0.launch(
                self.k.dflash_merge_two_halves_top16,
                (DFLASH_NUM_SLOTS as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(self.tk_v0.ptr),
                    Arg::P(self.tk_i0.ptr),
                    Arg::P(ex.df_topk_val_g1()),
                    Arg::P(ex.df_topk_id_g1()),
                    Arg::P(self.cand_v.ptr),
                    Arg::P(self.cand_i.ptr),
                ],
            )?;
        } else {
            self.enqueue_g0_head_half(gpu0, lm_head_lo, q2_lo, self.cand_v.ptr, self.cand_i.ptr)?;
            gpu0.gemm_bf16(
                self.x_norm.ptr + (h * 2) as u64,
                self.sel_hproj.ptr,
                self.proj_h.ptr,
                DFLASH_NUM_SLOTS,
                h,
                256,
                256,
            )?;
        }

        // 7. CandidateSelector 15x16x16 bilinear transition lattice + in-graph async D2H!
        gpu0.launch(
            self.k.dflash_selector_scores,
            (DFLASH_NUM_SLOTS as u32, DFLASH_TOP_K as u32, 1),
            256,
            0,
            &[
                Arg::P(self.sel_pred.ptr),
                Arg::P(self.sel_succ.ptr),
                Arg::P(self.proj_h.ptr),
                Arg::P(self.cand_i.ptr),
                Arg::P(self.cand_v.ptr),
                Arg::P(self.anchor_dev.ptr),
                Arg::P(self.scores.ptr),
            ],
        )?;
        let cand_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_cand_i.host_ptr() as *mut i32,
                DFLASH_NUM_SLOTS * DFLASH_TOP_K,
            )
        };
        let score_slice = unsafe {
            std::slice::from_raw_parts_mut(
                self.host_scores.host_ptr() as *mut f32,
                DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K,
            )
        };
        gpu0.dtoh_async(cand_slice, self.cand_i.ptr)?;
        gpu0.dtoh_async(score_slice, self.scores.ptr)?;
        Ok(())
    }

    /// Draft 15 tokens + full 15x16x16 CandidateSelector lattice starting after `anchor_id` at `block_pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        embed: &HostEmbedTable,
        lm_head_lo: &Fq4Matrix,
        q2_lo: Option<&Q2LmHead>,
        lm_head_hi: Option<&Fq4Matrix>,
        q2_hi: Option<&Q2LmHead>,
        vocab_offset_hi: usize,
        mut ex: Option<&mut Tp2Exchange>,
        anchor_id: u32,
        block_pos: usize,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
        use_graphs: bool,
    ) -> Result<DraftBlockResult> {
        let h = self.cfg.hidden_size;
        {
            let dst: &mut [u16] = self.host_anchor_emb.as_mut_slice();
            embed.gather_into(&[anchor_id], &mut dst[..h]);
        }
        let pos_i32 = block_pos as i32;
        let anchor_i32 = anchor_id as i32;
        gpu0.htod_ptr(self.anchor_emb_dev.ptr, self.host_anchor_emb.host_ptr(), h * 2)?;
        gpu0.htod_async(self.pos_dev.ptr, &[pos_i32])?;
        gpu0.htod_async(self.anchor_dev.ptr, &[anchor_i32])?;

        if use_graphs {
            if self.draft_graph_g0.is_none() {
                gpu0.begin_capture()?;
                self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), 1)?;
                self.draft_graph_g0 = Some(gpu0.end_capture()?);

                if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                    g1.begin_capture()?;
                    self.enqueue_g1_draft_head(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, 1)?;
                    self.draft_graph_g1 = Some(g1.end_capture()?);
                }
            }
            if let Some(ex_mut) = ex.as_deref_mut() {
                unsafe {
                    let f0 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G0_TO_G1 + SYNC_SLOT_DF_XQ * 64) as *mut u32;
                    let f1 = ex_mut.flags_buf.host_ptr().add(crate::handoff::OFF_FLAGS_G1_TO_G0 + SYNC_SLOT_DF_TOPK * 64) as *mut u32;
                    std::ptr::write_volatile(f0, 0);
                    std::ptr::write_volatile(f1, 0);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            // Launch GPU1 draft head first (spins on SYNC_SLOT_DF_XQ), then GPU0!
            if let (Some(g1), Some(gr1)) = (gpu1, self.draft_graph_g1.as_ref()) {
                g1.launch_graph(gr1)?;
            }
            gpu0.launch_graph(self.draft_graph_g0.as_ref().unwrap())?;
        } else {
            let flag_val = ex.as_deref_mut().map(|e| e.next_epoch()).unwrap_or(1);
            if let (Some(g1), Some(lm_hi), Some(ex_ref)) = (gpu1, lm_head_hi, ex.as_deref()) {
                self.enqueue_g1_draft_head(g1, lm_hi, q2_hi, vocab_offset_hi, ex_ref, flag_val)?;
            }
            self.enqueue_draft_core_g0(gpu0, lm_head_lo, q2_lo, ex.as_deref(), flag_val)?;
        }

        gpu0.sync()?;

        let cands_raw: &[i32] = self.host_cand_i.as_slice();
        let scores_raw: &[f32] = self.host_scores.as_slice();

        let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        for e in 0..DFLASH_NUM_SLOTS {
            for c in 0..DFLASH_TOP_K {
                cand_ids[e][c] = cands_raw[e * DFLASH_TOP_K + c] as u32;
            }
            for p in 0..DFLASH_TOP_K {
                let base = (e * DFLASH_TOP_K + p) * DFLASH_TOP_K;
                scores[e][p].copy_from_slice(&scores_raw[base..base + DFLASH_TOP_K]);
            }
        }
        let (draft_ids, q_probs) = selector_markov_walk(&cand_ids, &scores, temperature, uniforms);
        Ok(DraftBlockResult {
            draft_ids,
            cand_ids,
            q_probs,
            scores,
        })
    }

    pub fn debug_ctx_h8(&self, gpu: &Gpu, tok_idx: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let raw: Vec<u16> = gpu.download(self.ctx_h.ptr + (tok_idx * h * 2) as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    pub fn debug_slot0_top8(&self, gpu: &Gpu) -> Result<Vec<(u32, f32)>> {
        let ids: Vec<i32> = gpu.download(self.cand_i.ptr, 8)?;
        let vals: Vec<f32> = gpu.download(self.cand_v.ptr, 8)?;
        Ok(ids.into_iter().zip(vals).map(|(i, v)| (i as u32, v)).collect())
    }
}
