//! Native Dual-RTX-3090 (TP=2 & Single-GPU) Muse-Glimmer-1.5-30B inference runtime.
//!
//! Wave-2 Features:
//! - Exact Meta QAD `FRAC_Q4_G256` x dynamic symmetric INT8 (`W4A8`) kernels:
//!   - 2-row/warp `__dp4a` GEMV for `M <= 4` (~755 GB/s HBM)
//!   - 2-stage `cp.async` bank-conflict-free SM86 INT8 Tensor Core GEMM (`BM=16, BN=32`) for `M=5..32`
//!   - 2-stage `cp.async` bank-conflict-free SM86 INT8 Tensor Core GEMM (`BM=32, BN=64`) for `M>32`
//! - Grouped-Head (`G=16`) SM86 FP16 Tensor Core FlashAttention & FlashDecoding + fused gate+INT8 quant
//! - NCCL-free TP=2 via coalesced `uint4` WC mapped host memory + fused `AllReduce + PostNorm + Res + Next PreNorm + INT8 Quant`
//! - Hybrid KV cache: 39 SWA-2048 BF16 ring layers (`52 MB/GPU`) + 13 Global NoPE INT8 layers
//! - Dual-GPU CUDA Graph capture for `M = 1` and `M = 16`

use anyhow::{bail, Result};
use mgx_core::{HostEmbedTable, MgxFile, MuseGlimmerConfig};
use std::collections::HashMap;

use crate::dflash2::{DFlash2Engine, DraftBlockResult, DFLASH_NUM_SLOTS, DFLASH_TAPS};
use crate::gpu::{Arg, Buf, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{
    Topology, Tp2Exchange, SLOT_SC_OFFSET, SYNC_SLOT_LM_HEAD, SYNC_SLOT_PP_FINAL_XQ,
    SYNC_SLOT_PP_MB0, TOPK_EXCHANGE,
};
use crate::weights::{Fq4Matrix, RankWeights, Q2_SCREEN_CTAS};

pub const SWA_RING_CAP: usize = 2592;
pub const MAX_CHUNK_M: usize = 512;
pub const MAX_ATTN_SPLITS: usize = 16;

struct RankKernels {
    embed_norm_bf16: Kernel,
    rmsnorm_quant_i8_g256: Kernel,
    swiglu_quant_i8_g256: Kernel,
    gemv_fq4_i8: Kernel,
    gemm_fq4_i8_mma: Kernel,
    gemm_fq4_i8_mma_bn64: Kernel,
    gemm_fq4_i8_mma_prefill: Kernel,
    gemm_fq4_i8_mma_prefill64: Kernel,
    lm_head_fq4_i8_f32: Kernel,
    lm_head_fq4_i8_mma_bn64_topk: Kernel,
    topk64_stage1: Kernel,
    topk64_stage2: Kernel,
    q2_prep_x_gsum32: Kernel,
    lm_head_q2_screen_i8_mma: Kernel,
    lm_head_fq4_rescore_top128: Kernel,
    qk_norm_rope_kv_write: Kernel,
    attn_gqa16_tc_stage1: Kernel,
    attn_gqa16_tc_prefill2: Kernel,
    attn_merge_gate_quant_i8_g256: Kernel,
    compact_tree_kv: Kernel,
    compact_tree_taps: Kernel,
    tp2_publish_bf16_wc: Kernel,
    tp2_publish_q8_wc: Kernel,
    tp2_publish_q4_wc: Kernel,
    tp2_reduce_postnorm_res_fused: Kernel,
    tp2_pull_bf16_rmsnorm_quant: Kernel,
    tp2_publish_df_xq_wc: Kernel,
    tp2_pull_df_xq_to_vram: Kernel,
    capture_tap_bf16: Kernel,
    capture_tap_compact2_bf16: Kernel,
    scatter_taps_34_bf16: Kernel,
}

impl RankKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            embed_norm_bf16: gpu.kernel("embed_norm_bf16")?,
            rmsnorm_quant_i8_g256: gpu.kernel("rmsnorm_quant_i8_g256")?,
            swiglu_quant_i8_g256: gpu.kernel("swiglu_quant_i8_g256")?,
            gemv_fq4_i8: gpu.kernel("gemv_fq4_i8")?,
            gemm_fq4_i8_mma: gpu.kernel("gemm_fq4_i8_mma")?,
            gemm_fq4_i8_mma_bn64: gpu.kernel("gemm_fq4_i8_mma_bn64")?,
            gemm_fq4_i8_mma_prefill: gpu.kernel("gemm_fq4_i8_mma_prefill")?,
            gemm_fq4_i8_mma_prefill64: gpu.kernel("gemm_fq4_i8_mma_prefill64")?,
            lm_head_fq4_i8_f32: gpu.kernel("lm_head_fq4_i8_f32")?,
            lm_head_fq4_i8_mma_bn64_topk: gpu.kernel("lm_head_fq4_i8_mma_bn64_topk")?,
            topk64_stage1: gpu.kernel("topk64_stage1")?,
            topk64_stage2: gpu.kernel("topk64_stage2")?,
            q2_prep_x_gsum32: gpu.kernel("q2_prep_x_gsum32")?,
            lm_head_q2_screen_i8_mma: gpu.kernel("lm_head_q2_screen_i8_mma")?,
            lm_head_fq4_rescore_top128: gpu.kernel("lm_head_fq4_rescore_top128")?,
            qk_norm_rope_kv_write: gpu.kernel("qk_norm_rope_kv_write")?,
            attn_gqa16_tc_stage1: gpu.kernel("attn_gqa16_tc_stage1")?,
            attn_gqa16_tc_prefill2: gpu.kernel("attn_gqa16_tc_prefill2")?,
            attn_merge_gate_quant_i8_g256: gpu.kernel("attn_merge_gate_quant_i8_g256")?,
            compact_tree_kv: gpu.kernel("compact_tree_kv")?,
            compact_tree_taps: gpu.kernel("compact_tree_taps")?,
            tp2_publish_bf16_wc: gpu.kernel("tp2_publish_bf16_wc")?,
            tp2_publish_q8_wc: gpu.kernel("tp2_publish_q8_wc")?,
            tp2_publish_q4_wc: gpu.kernel("tp2_publish_q4_wc")?,
            tp2_reduce_postnorm_res_fused: gpu.kernel("tp2_reduce_postnorm_res_fused")?,
            tp2_pull_bf16_rmsnorm_quant: gpu.kernel("tp2_pull_bf16_rmsnorm_quant")?,
            tp2_publish_df_xq_wc: gpu.kernel("tp2_publish_df_xq_wc")?,
            tp2_pull_df_xq_to_vram: gpu.kernel("tp2_pull_df_xq_to_vram")?,
            capture_tap_bf16: gpu.kernel("capture_tap_bf16")?,
            capture_tap_compact2_bf16: gpu.kernel("capture_tap_compact2_bf16")?,
            scatter_taps_34_bf16: gpu.kernel("scatter_taps_34_bf16")?,
        })
    }
}

struct RankKv {
    swa_k: Vec<Buf>,
    swa_v: Vec<Buf>,
    glob_k: Vec<Buf>,
    glob_v: Vec<Buf>,
    glob_ks: Vec<Buf>,
    glob_vs: Vec<Buf>,
    vram_bytes: usize,
}

impl RankKv {
    fn alloc_counts(
        gpu: &Gpu,
        cfg: &MuseGlimmerConfig,
        max_ctx: usize,
        tp_size: usize,
        n_swa: usize,
        n_glob: usize,
    ) -> Result<Self> {
        let n_kv = cfg.num_key_value_heads / tp_size;
        let hd = cfg.head_dim;

        let swa_bytes = SWA_RING_CAP * n_kv * hd * 2;
        let glob_bytes = max_ctx * n_kv * hd;
        let sc_bytes = max_ctx * n_kv * 2;

        let mut swa_k = Vec::with_capacity(n_swa);
        let mut swa_v = Vec::with_capacity(n_swa);
        for _ in 0..n_swa {
            swa_k.push(gpu.alloc_zeroed(swa_bytes)?);
            swa_v.push(gpu.alloc_zeroed(swa_bytes)?);
        }

        let mut glob_k = Vec::with_capacity(n_glob);
        let mut glob_v = Vec::with_capacity(n_glob);
        let mut glob_ks = Vec::with_capacity(n_glob);
        let mut glob_vs = Vec::with_capacity(n_glob);
        for _ in 0..n_glob {
            glob_k.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_v.push(gpu.alloc_zeroed(glob_bytes)?);
            glob_ks.push(gpu.alloc_zeroed(sc_bytes)?);
            glob_vs.push(gpu.alloc_zeroed(sc_bytes)?);
        }

        let vram_bytes = n_swa * 2 * swa_bytes + n_glob * (2 * glob_bytes + 2 * sc_bytes);
        Ok(Self {
            swa_k,
            swa_v,
            glob_k,
            glob_v,
            glob_ks,
            glob_vs,
            vram_bytes,
        })
    }

    fn alloc(gpu: &Gpu, cfg: &MuseGlimmerConfig, max_ctx: usize, tp_size: usize) -> Result<Self> {
        Self::alloc_counts(
            gpu,
            cfg,
            max_ctx,
            tp_size,
            cfg.num_sliding_layers(),
            cfg.num_global_layers(),
        )
    }
}

struct RankScratch {
    pos_dev: Buf,
    pos_dev_arr: Buf, // [32] i32 for concurrent PP=2 micro-batches
    h: Buf,
    xq: Buf,
    x_scale: Buf,
    x_gsum: Buf,
    xq_sub: Buf,      // [128, max_k] i8 for PP=2 sub-layer quant without clobbering xq
    x_scale_sub: Buf, // [128] f32
    x_gsum_sub: Buf,  // [128, max_k/256] f32
    qkvg: Buf,
    q_rot: Buf,
    part_o: Buf,
    part_ml: Buf,
    mlp_gu: Buf,
    partial_h: Buf,
    partial_peer: Buf, // [128, H] bf16 for PP=2 local complement-half output
    logits: Buf,
    tk_part_val: Buf,
    tk_part_id: Buf,
    tk_val: Buf,
    tk_id: Buf,
    q2_gsum32: Buf,
    q2_cand_val: Buf,
    q2_cand_id: Buf,
    tree_pos_off: Buf, // [16] i32
    tree_mask: Buf,    // [16] u16
    tree_path: Buf,    // [16] i32
    tap_buf: Buf,      // [MAX_CHUNK_M, 5 * H] bf16 (rank 0 only)
    tap_buf2: Buf,     // [MAX_CHUNK_M, 2 * H] bf16 (PP=2 compact taps 37 & 49 exchange)
}

impl RankScratch {
    fn alloc(gpu: &Gpu, cfg: &MuseGlimmerConfig, rank: usize, tp_size: usize, has_pp: bool) -> Result<Self> {
        let h = cfg.hidden_size;
        let n_q = cfg.num_attention_heads / tp_size;
        let q_loc = n_q * cfg.head_dim;
        let kv_loc = (cfg.num_key_value_heads / tp_size) * cfg.head_dim;
        let i_loc = cfg.intermediate_size / tp_size;
        let v_loc = cfg.vocab_size / tp_size;
        let max_k = h.max(i_loc);
        let pp_mb_max = 256usize;

        Ok(Self {
            pos_dev: gpu.alloc_zeroed(4)?,
            pos_dev_arr: gpu.alloc_zeroed(32 * 4)?,
            h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            xq: gpu.alloc_zeroed(MAX_CHUNK_M * max_k)?,
            x_scale: gpu.alloc_zeroed(MAX_CHUNK_M * 4)?,
            x_gsum: gpu.alloc_zeroed(MAX_CHUNK_M * (max_k / 256) * 4)?,
            xq_sub: if has_pp { gpu.alloc_zeroed(pp_mb_max * max_k)? } else { Buf::empty(gpu.ctx) },
            x_scale_sub: if has_pp { gpu.alloc_zeroed(pp_mb_max * 4)? } else { Buf::empty(gpu.ctx) },
            x_gsum_sub: if has_pp { gpu.alloc_zeroed(pp_mb_max * (max_k / 256) * 4)? } else { Buf::empty(gpu.ctx) },
            qkvg: gpu.alloc_zeroed(MAX_CHUNK_M * (2 * q_loc + 2 * kv_loc) * 2)?,
            q_rot: gpu.alloc_zeroed(MAX_CHUNK_M * q_loc * 2)?,
            part_o: gpu.alloc_zeroed(MAX_CHUNK_M * n_q * MAX_ATTN_SPLITS * 128 * 4)?,
            part_ml: gpu.alloc_zeroed(MAX_CHUNK_M * n_q * MAX_ATTN_SPLITS * 2 * 4)?,
            mlp_gu: gpu.alloc_zeroed(MAX_CHUNK_M * 2 * i_loc * 2)?,
            partial_h: gpu.alloc_zeroed(MAX_CHUNK_M * h * 2)?,
            partial_peer: if has_pp { gpu.alloc_zeroed(pp_mb_max * h * 2)? } else { Buf::empty(gpu.ctx) },
            logits: gpu.alloc_zeroed(16 * v_loc * 4)?,
            tk_part_val: gpu.alloc_zeroed(32 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_part_id: gpu.alloc_zeroed(32 * Q2_SCREEN_CTAS * 4 * 4)?,
            tk_val: gpu.alloc_zeroed(32 * TOPK_EXCHANGE * 4)?,
            tk_id: gpu.alloc_zeroed(32 * TOPK_EXCHANGE * 4)?,
            q2_gsum32: gpu.alloc_zeroed(32 * (h / 32) * 4)?,
            q2_cand_val: gpu.alloc_zeroed(32 * Q2_SCREEN_CTAS * 2 * 4)?,
            q2_cand_id: gpu.alloc_zeroed(32 * Q2_SCREEN_CTAS * 2 * 4)?,
            tree_pos_off: gpu.alloc_zeroed(16 * 4)?,
            tree_mask: gpu.alloc_zeroed(16 * 2)?,
            tree_path: gpu.alloc_zeroed(16 * 4)?,
            tap_buf: if rank == 0 {
                gpu.alloc_zeroed(MAX_CHUNK_M * 5 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
            tap_buf2: if has_pp {
                gpu.alloc_zeroed(MAX_CHUNK_M * 2 * h * 2)?
            } else {
                Buf::empty(gpu.ctx)
            },
        })
    }
}

struct RankState {
    gpu: Gpu,
    k: RankKernels,
    w: RankWeights,
    kv: RankKv,
    pp_peer_kv: Option<RankKv>,
    s: RankScratch,
}

pub struct MgxEngine {
    pub cfg: MuseGlimmerConfig,
    pub topology: Topology,
    pub max_ctx: usize,
    pub pos: usize,
    pub use_graphs: bool,
    embed: HostEmbedTable,
    host_emb_stage: HostBuf,
    host_pp_kv: Option<HostBuf>,
    ranks: Vec<RankState>,
    exchange: Option<Tp2Exchange>,
    graphs: HashMap<(usize, usize, bool), Vec<GraphExec>>,
    pub dflash: Option<DFlash2Engine>,
    spec_committed_block_start: Option<usize>,
}

impl MgxEngine {
    pub fn load(mgx: &MgxFile, topology: Topology, max_ctx: usize) -> Result<Self> {
        let cfg: MuseGlimmerConfig = serde_json::from_value(mgx.header.config.clone())?;
        let embed = HostEmbedTable::from_mgx(mgx)?;
        let tp_size = match topology {
            Topology::Tp2 => 2,
            Topology::SingleGpu => 1,
        };
        let n_gpus = Gpu::count()? as usize;
        if n_gpus < tp_size {
            bail!("topology {:?} requires {} GPUs, found {}", topology, tp_size, n_gpus);
        }

        let mut ranks = Vec::with_capacity(tp_size);
        let mut any_pp = false;
        for r in 0..tp_size {
            let gpu = Gpu::new(r as i32)?;
            let k = RankKernels::load(&gpu)?;
            let w = RankWeights::load(&gpu, mgx, &cfg, r, tp_size)?;
            let kv = RankKv::alloc(&gpu, &cfg, max_ctx, tp_size)?;
            let has_pp = !w.pp_peer.is_empty();
            any_pp |= has_pp;
            let pp_peer_kv = if has_pp {
                let (l0, l1) = if r == 0 { (0, w.pp_split) } else { (w.pp_split, cfg.num_hidden_layers) };
                let n_swa_own = (l0..l1).filter(|&l| cfg.is_sliding(l)).count();
                let n_glob_own = (l1 - l0) - n_swa_own;
                Some(RankKv::alloc_counts(&gpu, &cfg, max_ctx, tp_size, n_swa_own, n_glob_own)?)
            } else {
                None
            };
            let s = RankScratch::alloc(&gpu, &cfg, r, tp_size, has_pp)?;
            let kv_tot = kv.vram_bytes + pp_peer_kv.as_ref().map(|x| x.vram_bytes).unwrap_or(0);
            eprintln!(
                "[mgx] GPU{} ({}): weights {:.2} GB{} + KV(ctx={}) {:.2} GB = {:.2} GB",
                r,
                gpu.name,
                w.vram_bytes as f64 / 1e9,
                if has_pp { " (TP=2+PP=2)" } else { "" },
                max_ctx,
                kv_tot as f64 / 1e9,
                (w.vram_bytes + kv_tot) as f64 / 1e9
            );
            ranks.push(RankState { gpu, k, w, kv, pp_peer_kv, s });
        }

        ranks[0].gpu.bind();
        let host_emb_stage = HostBuf::new(crate::handoff::MAX_EXCHANGE_TOKENS * cfg.hidden_size * 2, false)?;
        let host_pp_kv = if any_pp {
            // 32 MB coherent pinned host staging for DMA KV sync + compact taps 37/49 transfer
            Some(HostBuf::new(32 * 1024 * 1024, false)?)
        } else {
            None
        };
        let exchange = if tp_size == 2 {
            Some(Tp2Exchange::new()?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            topology,
            max_ctx,
            pos: 0,
            use_graphs: true,
            embed,
            host_emb_stage,
            host_pp_kv,
            ranks,
            exchange,
            graphs: HashMap::new(),
            dflash: None,
            spec_committed_block_start: None,
        })
    }

    /// Load and attach the 5-layer GPU0 DFlash-2 block-16 speculative drafter (2-GPU split Q2 lm_head!).
    pub fn attach_dflash2(&mut self, _target_mgx: &MgxFile, draft_mgx: &MgxFile) -> Result<()> {
        let tp_size = self.ranks.len();
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let df = DFlash2Engine::load(&self.ranks[0].gpu, gpu1, &self.embed, draft_mgx, tp_size)?;
        self.dflash = Some(df);
        // Clear any previously captured graphs so tap capture & speculative commit are included
        self.graphs.clear();
        self.spec_committed_block_start = None;
        Ok(())
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    fn launch_fq4_linear(rs: &RankState, mat: &Fq4Matrix, out_ptr: u64, m: usize) -> Result<()> {
        Self::launch_fq4_linear_from(rs, mat, rs.s.xq.ptr, rs.s.x_scale.ptr, rs.s.x_gsum.ptr, out_ptr, m)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fq4_linear_from(
        rs: &RankState,
        mat: &Fq4Matrix,
        xq_ptr: u64,
        xsc_ptr: u64,
        xgs_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        if m <= 4 {
            let grid = ((mat.n as u32).div_ceil(8), m as u32, 1);
            rs.gpu.launch(
                rs.k.gemv_fq4_i8,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m <= 16 {
            // Wave-5A verified optimal SM86 3-stage cp.async + coalesced sc_off_gm dispatch:
            // BN=64 for wide mlp_gu (N>=8192: 4.80ms = 743 GB/s), BN=32 for qkvg/o_proj/mlp_dn (2.67ms)!
            // Wave-5D: m == 32 falls through to BM=32 BN=64 `gemm_fq4_i8_mma_prefill` (single weight read!)
            let (kern, bn, blk) = if mat.n >= 8192 {
                (rs.k.gemm_fq4_i8_mma_bn64, 64u32, 128u32)
            } else {
                (rs.k.gemm_fq4_i8_mma, 32u32, 128u32)
            };
            let grid = ((mat.n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1);
            rs.gpu.launch(
                kern,
                grid,
                blk,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else if m >= 64 {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(64), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill64,
                grid,
                256,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        } else {
            let grid = ((mat.n as u32).div_ceil(64), (m as u32).div_ceil(32), 1);
            rs.gpu.launch(
                rs.k.gemm_fq4_i8_mma_prefill,
                grid,
                128,
                0,
                &[
                    Arg::P(mat.qw.ptr),
                    Arg::P(mat.sc_off_gm.ptr),
                    Arg::P(xq_ptr),
                    Arg::P(xsc_ptr),
                    Arg::P(xgs_ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(mat.n as i32),
                    Arg::I(mat.k as i32),
                ],
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_rank_step(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        ex: Option<&Tp2Exchange>,
        dflash: Option<&DFlash2Engine>,
        m: usize,
        n_splits: usize,
        compute_logits: bool,
        capture_taps: bool,
        tree_mode: bool,
        flag_val: u32,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        // Wave-5C: MGX_TP2_Q4=0 (Q8_0 default for m>=4), 1 (Q4_0 attn+MLP), 2 (Q8_0 attn + Q4_0 MLP)
        let tp2_q4_mode: u8 = std::env::var("MGX_TP2_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let attn_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q4_mode == 1 {
            4
        } else {
            2
        };
        let mlp_wc_mode: u8 = if m < 4 {
            1
        } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 {
            4
        } else {
            2
        };
        let n_layers = cfg.num_hidden_layers;

        // 1. Parameter-free embedding RMSNorm + Layer 0 input_norm + INT8 quant
        rs.gpu.launch(
            rs.k.embed_norm_bf16,
            (m as u32, 1, 1),
            256,
            0,
            &[Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
        )?;
        rs.gpu.launch(
            rs.k.rmsnorm_quant_i8_g256,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(rs.s.h.ptr),
                Arg::P(rs.w.layers[0].input_norm.ptr),
                Arg::P(rs.s.xq.ptr),
                Arg::P(rs.s.x_scale.ptr),
                Arg::P(rs.s.x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(cfg.rms_norm_eps),
            ],
        )?;

        let mut swa_idx = 0usize;
        let mut glob_idx = 0usize;

        let spec_commit = capture_taps && rs.w.rank == 0 && (m == 16 || m == 32) && dflash.is_some();

        for l in 0..n_layers {
            if capture_taps && rs.w.rank == 0 {
                if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                    rs.gpu.launch(
                        rs.k.capture_tap_bf16,
                        (((h / 8) as u32).div_ceil(256), m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs.s.h.ptr),
                            Arg::P(rs.s.tap_buf.ptr),
                            Arg::I(h as i32),
                            Arg::I(tap_idx as i32),
                        ],
                    )?;
                    // Speculative Overlapped Context Commit!
                    // Right after tap 4 (layer 49), fire DFlash-2 fc + 5-layer K/V commit on GPU0 `side` stream
                    // IN PARALLEL with Target layers 49-51 + Target lm_head!
                    if tap_idx == DFLASH_TAPS.len() - 1 && spec_commit {
                        let df = dflash.unwrap();
                        rs.gpu.record(df.ev_taps_ready, false)?;
                        rs.gpu.wait_event(df.ev_taps_ready, true)?;
                        df.enqueue_commit_context_side(&rs.gpu, rs.s.tap_buf.ptr, rs.s.pos_dev.ptr, m)?;
                        rs.gpu.record(df.ev_ctx_done, true)?;
                    }
                }
            }
            let lw = &rs.w.layers[l];
            let is_sliding = cfg.is_sliding(l);
            let theta = cfg.rope_theta(l);

            // Fused QKV + Gate linear (reads xq prepared by layer l-1's fused TP2 epilogue!)
            Self::launch_fq4_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;

            // QK-norm + RoPE (if sliding) + KV write
            let (kc_ptr, vc_ptr, ks_ptr, vs_ptr) = if is_sliding {
                let idx = swa_idx;
                swa_idx += 1;
                (rs.kv.swa_k[idx].ptr, rs.kv.swa_v[idx].ptr, 0u64, 0u64)
            } else {
                let idx = glob_idx;
                glob_idx += 1;
                (
                    rs.kv.glob_k[idx].ptr,
                    rs.kv.glob_v[idx].ptr,
                    rs.kv.glob_ks[idx].ptr,
                    rs.kv.glob_vs[idx].ptr,
                )
            };

            let tree_off_ptr = if tree_mode { rs.s.tree_pos_off.ptr } else { 0u64 };
            let tree_mask_ptr = if tree_mode { rs.s.tree_mask.ptr } else { 0u64 };

            rs.gpu.launch(
                rs.k.qk_norm_rope_kv_write,
                ((n_q + n_kv) as u32, m as u32, 1),
                128,
                0,
                &[
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.q_rot.ptr),
                    Arg::P(kc_ptr),
                    Arg::P(vc_ptr),
                    Arg::P(ks_ptr),
                    Arg::P(vs_ptr),
                    Arg::P(rs.s.pos_dev.ptr),
                    Arg::P(tree_off_ptr),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::I(is_sliding as i32),
                    Arg::F(theta),
                    Arg::F(cfg.rms_norm_eps),
                ],
            )?;

            // Grouped-Head (G=16) SM86 Tensor Core Attention + Fused Merge/Gate/INT8-Quant!
            // For prefill (m >= 32, n_splits == 1, !tree_mode), use 2-token-per-CTA prefill2 (2x less KV reads + longest-first)!
            let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
            if m >= 32 && layer_splits == 1 && !tree_mode {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (m as u32).div_ceil(2), 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, m as u32, layer_splits as u32),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc_ptr),
                        Arg::P(vc_ptr),
                        Arg::P(ks_ptr),
                        Arg::P(vs_ptr),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(tree_off_ptr),
                        Arg::P(tree_mask_ptr),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            }

            rs.gpu.launch(
                rs.k.attn_merge_gate_quant_i8_g256,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(rs.s.part_o.ptr),
                    Arg::P(rs.s.part_ml.ptr),
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr),
                    Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(layer_splits as i32),
                ],
            )?;

            // Row-parallel o_proj -> Fused AllReduce + PostAttnNorm + Residual + PreFFNNorm + INT8 Quant!
            Self::launch_fq4_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, m)?;
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_attn_norm.ptr,
                lw.pre_ffn_norm.ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2,
                flag_val,
                attn_wc_mode,
                false,
            )?;

            // Fused MLP gate+up -> single-pass smem SwiGLU + INT8 quant -> row-parallel down_proj
            Self::launch_fq4_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
            rs.gpu.launch(
                rs.k.swiglu_quant_i8_g256,
                (m as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(rs.s.mlp_gu.ptr),
                    Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr),
                    Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(i_loc as i32),
                ],
            )?;
            Self::launch_fq4_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, m)?;

            // Fused AllReduce + PostFFNNorm + Residual + NEXT Layer input_norm (or final_norm!) + INT8 Quant!
            let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                (rs.w.layers[l + 1].input_norm.ptr, false)
            } else if compute_logits {
                (rs.w.final_norm.ptr, m > 32)
            } else {
                (0u64, false)
            };
            Self::tp2_allreduce_postnorm_fused(
                rs,
                ex,
                lw.post_ffn_norm.ptr,
                next_norm_ptr,
                m,
                h,
                cfg.post_norm_eps,
                cfg.rms_norm_eps,
                l * 2 + 1,
                flag_val,
                mlp_wc_mode,
                quant_last_only,
            )?;
        }

        if compute_logits {
            // final_norm + INT8 quant was ALREADY fused into layer 51's epilogue!
            let lm_m = if m <= 32 { m } else { 1 };
            let out_val_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_val_g1()
            } else {
                rs.s.tk_val.ptr
            };
            let out_id_ptr = if rs.w.rank == 1 {
                ex.unwrap().topk_id_g1()
            } else {
                rs.s.tk_id.ptr
            };

            if let Some(q2) = &rs.w.q2_head {
                // Basalt 2-Bit Q2 Proxy Screen (m16n8k32.u8.s8) + 100% Exact FRAC_Q4_G256 Top-128 Rescore!
                rs.gpu.launch(
                    rs.k.q2_prep_x_gsum32,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.q2_gsum32.ptr),
                        Arg::I(q2.k as i32),
                    ],
                )?;
                for chunk_off in (0..lm_m).step_by(16) {
                    let cm = (lm_m - chunk_off).min(16);
                    rs.gpu.launch(
                        rs.k.lm_head_q2_screen_i8_mma,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q2.data.ptr),
                            Arg::P(q2.scale.ptr),
                            Arg::P(rs.s.xq.ptr + (chunk_off * q2.k) as u64),
                            Arg::P(rs.s.q2_gsum32.ptr + (chunk_off * (q2.k / 32) * 4) as u64),
                            Arg::P(rs.s.q2_cand_val.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::P(rs.s.q2_cand_id.ptr + (chunk_off * Q2_SCREEN_CTAS * 2 * 4) as u64),
                            Arg::I(cm as i32),
                            Arg::I(q2.n as i32),
                            Arg::I(q2.k as i32),
                        ],
                    )?;
                }
                rs.gpu.launch(
                    rs.k.lm_head_fq4_rescore_top128,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.w.lm_head.qw.ptr),
                        Arg::P(rs.w.lm_head.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.q2_cand_val.ptr),
                        Arg::P(rs.s.q2_cand_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((Q2_SCREEN_CTAS * 2) as i32),
                        Arg::I(rs.w.lm_head.k as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
            } else if lm_m <= 4 {
                rs.gpu.launch(
                    rs.k.lm_head_fq4_i8_f32,
                    ((rs.w.lm_head.n as u32).div_ceil(8), lm_m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.w.lm_head.qw.ptr),
                        Arg::P(rs.w.lm_head.sc_off.ptr),
                        Arg::P(rs.s.xq.ptr),
                        Arg::P(rs.s.x_scale.ptr),
                        Arg::P(rs.s.x_gsum.ptr),
                        Arg::P(rs.s.logits.ptr),
                        Arg::I(rs.w.lm_head.n as i32),
                        Arg::I(rs.w.lm_head.k as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage1,
                    (64, lm_m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.logits.ptr),
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::I(rs.w.lm_head.n as i32),
                        Arg::I(rs.w.vocab_offset as i32),
                    ],
                )?;
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            } else {
                // Exact FRAC_Q4_G256 2-stage cp.async BN=64 fused Top-4/CTA (ZERO 6.5MB logit HBM write!)
                // Supports both M=16 (1 call) and Wave-5D M=32 (2x16-token slices -> single topk64_stage2!)
                for chunk_off in (0..lm_m).step_by(16) {
                    let cm = (lm_m - chunk_off).min(16);
                    rs.gpu.launch(
                        rs.k.lm_head_fq4_i8_mma_bn64_topk,
                        (Q2_SCREEN_CTAS as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(rs.w.lm_head.qw.ptr),
                            Arg::P(rs.w.lm_head.sc_off_gm.ptr),
                            Arg::P(rs.s.xq.ptr + (chunk_off * h) as u64),
                            Arg::P(rs.s.x_scale.ptr + (chunk_off * 4) as u64),
                            Arg::P(rs.s.x_gsum.ptr + (chunk_off * (h / 256) * 4) as u64),
                            Arg::P(rs.s.tk_part_val.ptr + (chunk_off * Q2_SCREEN_CTAS * 4 * 4) as u64),
                            Arg::P(rs.s.tk_part_id.ptr + (chunk_off * Q2_SCREEN_CTAS * 4 * 4) as u64),
                            Arg::I(cm as i32),
                            Arg::I(rs.w.lm_head.n as i32),
                            Arg::I(rs.w.lm_head.k as i32),
                            Arg::I(rs.w.vocab_offset as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                }
                rs.gpu.launch(
                    rs.k.topk64_stage2,
                    (lm_m as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.tk_part_val.ptr),
                        Arg::P(rs.s.tk_part_id.ptr),
                        Arg::P(out_val_ptr),
                        Arg::P(out_id_ptr),
                        Arg::I((Q2_SCREEN_CTAS * 4) as i32),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
            }
            if let Some(ex) = ex {
                if rs.w.rank == 1 {
                    rs.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                } else {
                    rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
            }
        }
        if spec_commit {
            rs.gpu.wait_event(dflash.unwrap().ev_ctx_done, false)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tp2_allreduce_postnorm_fused(
        rs: &RankState,
        ex: Option<&Tp2Exchange>,
        post_norm_ptr: u64,
        next_pre_norm_ptr: u64,
        m: usize,
        h: usize,
        post_eps: f32,
        next_eps: f32,
        sync_slot: usize,
        flag_val: u32,
        wc_mode: u8, // 1 = BF16 WC, 2 = Q8_0 WC, 4 = Q4_0 WC
        quant_last_only: bool,
    ) -> Result<()> {
        let (peer_bf16, peer_qs, peer_sc, peer_mode) = if let Some(ex) = ex {
            let ping = sync_slot & 1;
            let slot_0 = sync_slot * 4;
            let (my_buf, peer_buf, my_flag, peer_flag) = if rs.w.rank == 0 {
                (
                    ex.buf_g0_to_g1(ping),
                    ex.buf_g1_to_g0(ping),
                    ex.flag_g0_to_g1(slot_0),
                    ex.flag_g1_to_g0(slot_0),
                )
            } else {
                (
                    ex.buf_g1_to_g0(ping),
                    ex.buf_g0_to_g1(ping),
                    ex.flag_g1_to_g0(slot_0),
                    ex.flag_g0_to_g1(slot_0),
                )
            };

            if wc_mode == 4 {
                rs.gpu.launch(
                    rs.k.tp2_publish_q4_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else if wc_mode == 2 {
                rs.gpu.launch(
                    rs.k.tp2_publish_q8_wc,
                    ((h as u32).div_ceil(256), m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs.s.partial_h.ptr),
                        Arg::P(my_buf),
                        Arg::P(my_buf + SLOT_SC_OFFSET as u64),
                        Arg::I(h as i32),
                    ],
                )?;
            } else {
                let total = m * h;
                let n_vec = (total / 8) as u32;
                rs.gpu.launch(
                    rs.k.tp2_publish_bf16_wc,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(rs.s.partial_h.ptr), Arg::P(my_buf), Arg::I(total as i32)],
                )?;
            }
            rs.gpu.write_value(my_flag, flag_val)?;
            rs.gpu.wait_value(peer_flag, flag_val)?;
            if wc_mode == 4 {
                (0u64, peer_buf, peer_buf + SLOT_SC_OFFSET as u64, 4i32)
            } else if wc_mode == 2 {
                (0u64, peer_buf, peer_buf + SLOT_SC_OFFSET as u64, 2i32)
            } else {
                (peer_buf, 0u64, 0u64, 1i32)
            }
        } else {
            (0u64, 0u64, 0u64, 0i32)
        };

        rs.gpu.launch(
            rs.k.tp2_reduce_postnorm_res_fused,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(rs.s.h.ptr),
                Arg::P(rs.s.partial_h.ptr),
                Arg::P(peer_bf16),
                Arg::P(peer_qs),
                Arg::P(peer_sc),
                Arg::P(post_norm_ptr),
                Arg::P(next_pre_norm_ptr),
                Arg::P(rs.s.xq.ptr),
                Arg::P(rs.s.x_scale.ptr),
                Arg::P(rs.s.x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(post_eps),
                Arg::F(next_eps),
                Arg::I(peer_mode),
                Arg::I(quant_last_only as i32),
            ],
        )
    }

    fn choose_splits(seq_len: usize, m: usize) -> usize {
        if m > 32 {
            return 1;
        }
        if m == 32 {
            return if seq_len < 1024 { 1 } else { 4 };
        }
        if m == 16 {
            return if seq_len < 512 { 1 } else { 4 };
        }
        if seq_len < 128 {
            1
        } else if seq_len < 512 {
            4
        } else if seq_len < 2048 {
            8
        } else {
            MAX_ATTN_SPLITS
        }
    }

    /// Forward a slice of tokens starting at `self.pos`, advancing `self.pos += tokens.len()`.
    /// Returns top-64 `(token_id, logit)` pairs for the last token (or all tokens if `tokens.len() <= 32`).
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let max_chunk = if self.dflash.is_none()
            && self.ranks.len() == 2
            && !self.ranks[0].w.pp_peer.is_empty()
            && tokens.len() >= 128
        {
            crate::handoff::MAX_EXCHANGE_TOKENS
        } else {
            MAX_CHUNK_M
        };
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = &tokens[off..(off + max_chunk).min(tokens.len())];
            let is_last_chunk = off + chunk.len() == tokens.len();
            let chunk_start = self.pos;
            let res = self.forward_chunk(chunk, is_last_chunk)?;
            // If DFlash-2 is attached and this is a prefill (not a 16/32-token verify block
            // where caller commits only accepted tokens), commit all tokens' taps immediately!
            if self.dflash.is_some() && !is_last_chunk {
                self.commit_dflash_context(chunk.len(), chunk_start)?;
            }
            if is_last_chunk {
                out = res;
            }
            off += chunk.len();
        }
        Ok(out)
    }

    /// Prefill prompt tokens AND commit relevant prompt taps (last 2048 tokens for SWA-2048)
    /// into DFlash-2's KV cache! Skips early chunks outside DFlash-2's 2048-token sliding window.
    pub fn prefill_with_dflash(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let total_end = self.pos + tokens.len();
        let df_keep_from = total_end.saturating_sub(2048);
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = &tokens[off..(off + MAX_CHUNK_M).min(tokens.len())];
            let is_last_chunk = off + chunk.len() == tokens.len();
            let chunk_start = self.pos;
            let chunk_end = chunk_start + chunk.len();
            let res = self.forward_chunk(chunk, is_last_chunk)?;
            if self.dflash.is_some() && chunk_end > df_keep_from {
                self.commit_dflash_context(chunk.len(), chunk_start)?;
            }
            if is_last_chunk {
                out = res;
            }
            off += chunk.len();
        }
        Ok(out)
    }

    /// Commit the first `n_tokens` captured taps from the most recent `forward_chunk`
    /// into GPU0 DFlash-2's SWA-2048 KV cache starting at `start_pos`.
    pub fn commit_dflash_context(&mut self, n_tokens: usize, start_pos: usize) -> Result<()> {
        if let Some(df) = &mut self.dflash {
            df.commit_context(&self.ranks[0].gpu, self.ranks[0].s.tap_buf.ptr, n_tokens, start_pos)?;
            self.ranks[0].gpu.sync()?;
        }
        Ok(())
    }

    /// Roll back target `self.pos` after speculative verify and commit only the `n_commit` accepted tokens to DFlash-2.
    /// When `forward_chunk(m=16)` already ran speculative overlapped `commit_context` on GPU0 `side` stream
    /// inside the M=16 verify CUDA Graph, this does ZERO GPU work!
    pub fn commit_verified_dflash(&mut self, block_start: usize, n_commit: usize) -> Result<()> {
        self.pos = block_start + n_commit;
        if self.spec_committed_block_start == Some(block_start) {
            self.spec_committed_block_start = None;
            return Ok(());
        }
        self.spec_committed_block_start = None;
        self.commit_dflash_context(n_commit, block_start)
    }

    /// Draft 15 speculative tokens + full 15x16x16 lattice starting after `anchor_id` at current `self.pos`.
    pub fn draft_block(
        &mut self,
        anchor_id: u32,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        let df = self
            .dflash
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DFlash-2 drafter not attached"))?;
        let gpu0 = &self.ranks[0].gpu;
        let gpu1 = self.ranks.get(1).map(|r| &r.gpu);
        let lm_lo = &self.ranks[0].w.lm_head;
        let q2_lo = self.ranks[0].w.q2_head.as_ref();
        let (lm_hi, q2_hi, voff_hi) = if let Some(r1) = self.ranks.get(1) {
            (Some(&r1.w.lm_head), r1.w.q2_head.as_ref(), r1.w.vocab_offset)
        } else {
            (None, None, 0)
        };
        df.draft_block(
            gpu0,
            gpu1,
            &self.embed,
            lm_lo,
            q2_lo,
            lm_hi,
            q2_hi,
            voff_hi,
            self.exchange.as_mut(),
            anchor_id,
            self.pos,
            temperature,
            uniforms,
            self.use_graphs,
        )
    }

    /// Wave-5D: Verify a 32-token linear speculative burst (`tokens[0] = anchor`, `tokens[1..32] = 31 draft tokens`)
    /// inside a dedicated `M=32` Dual-GPU CUDA Graph using `BM=32, BN=64` single-weight-read Tensor Core GEMMs
    /// + overlapped GPU0 side-stream DFlash-2 context commit!
    pub fn forward_linear32(&mut self, tokens: &[u32; 32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, true, false)
    }

    /// Verify a 16-node speculative draft tree (`tokens[0] = anchor`, `tokens[1..16]` in topological
    /// order `parent < node`) inside the exact same `M=16` Dual-GPU CUDA Graph!
    pub fn forward_tree16(
        &mut self,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.tree_pos_off.ptr, depths)?;
            rs.gpu.htod_async(rs.s.tree_mask.ptr, masks)?;
        }
        self.forward_chunk_impl(tokens, true, true)
    }

    /// Compact accepted Verify-16 Tree path KV + DFlash-2 context!
    /// When the accepted path is contiguous (`path[i] == i`, e.g. trunk accepted), this does ZERO GPU work!
    pub fn commit_verified_tree_dflash(
        &mut self,
        block_start: usize,
        accepted_path: &[usize],
    ) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 16 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        self.pos = block_start + path_len;
        let was_spec = self.spec_committed_block_start == Some(block_start);
        self.spec_committed_block_start = None;

        if contiguous {
            if !was_spec {
                self.commit_dflash_context(path_len, block_start)?;
            }
            return Ok(());
        }

        // Side branch accepted: compact Target KV in-place (~15 us) + compact tap_buf & commit DFlash-2!
        let mut path_i32 = [0i32; 16];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let n_layers = self.cfg.num_hidden_layers;
        let h = self.cfg.hidden_size;
        for rs in &self.ranks {
            let n_kv = self.cfg.num_key_value_heads / rs.w.tp_size;
            rs.gpu.htod_async(rs.s.tree_path.ptr, &path_i32[..path_len])?;
            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let is_sliding = self.cfg.is_sliding(l);
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx;
                    swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx;
                    glob_idx += 1;
                    (
                        rs.kv.glob_k[i].ptr,
                        rs.kv.glob_v[i].ptr,
                        rs.kv.glob_ks[i].ptr,
                        rs.kv.glob_vs[i].ptr,
                    )
                };
                rs.gpu.launch(
                    rs.k.compact_tree_kv,
                    (n_kv as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.tree_path.ptr),
                        Arg::I(block_start as i32),
                        Arg::I(path_len as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(is_sliding as i32),
                    ],
                )?;
            }
        }
        if let Some(df) = &mut self.dflash {
            let rs0 = &self.ranks[0];
            rs0.gpu.launch(
                rs0.k.compact_tree_taps,
                ((((5 * h) / 8) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(rs0.s.tap_buf.ptr),
                    Arg::P(rs0.s.tree_path.ptr),
                    Arg::I(h as i32),
                    Arg::I(path_len as i32),
                ],
            )?;
            df.commit_context(&rs0.gpu, rs0.s.tap_buf.ptr, path_len, block_start)?;
        }
        for rs in &self.ranks {
            rs.gpu.sync()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_pp_layer(
        rs: &RankState,
        cfg: &MuseGlimmerConfig,
        l: usize,
        peer_idx: usize,
        own_swa_idx: usize,
        own_glob_idx: usize,
        peer_swa_idx: usize,
        peer_glob_idx: usize,
        h_ptr: u64,
        pos_ptr: u64,
        mb_len: usize,
        next_norm_ptr: u64,
        quant_last_only: bool,
    ) -> Result<()> {
        let h = cfg.hidden_size;
        let tp = rs.w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let lw = &rs.w.layers[l];
        let pw = &rs.w.pp_peer[peer_idx];
        let peer_kv = rs.pp_peer_kv.as_ref().unwrap();
        let is_sliding = cfg.is_sliding(l);
        let theta = cfg.rope_theta(l);

        let run_attn_half = |qkvg_w: &Fq4Matrix,
                             o_w: &Fq4Matrix,
                             kv_ref: &RankKv,
                             swa_i: usize,
                             glob_i: usize,
                             out_h_ptr: u64|
         -> Result<()> {
            Self::launch_fq4_linear_from(rs, qkvg_w, rs.s.xq.ptr, rs.s.x_scale.ptr, rs.s.x_gsum.ptr, rs.s.qkvg.ptr, mb_len)?;
            let (kc, vc, ks, vs) = if is_sliding {
                (kv_ref.swa_k[swa_i].ptr, kv_ref.swa_v[swa_i].ptr, 0u64, 0u64)
            } else {
                (kv_ref.glob_k[glob_i].ptr, kv_ref.glob_v[glob_i].ptr, kv_ref.glob_ks[glob_i].ptr, kv_ref.glob_vs[glob_i].ptr)
            };
            rs.gpu.launch(
                rs.k.qk_norm_rope_kv_write,
                ((n_q + n_kv) as u32, mb_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.q_rot.ptr),
                    Arg::P(kc),
                    Arg::P(vc),
                    Arg::P(ks),
                    Arg::P(vs),
                    Arg::P(pos_ptr),
                    Arg::P(0),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(SWA_RING_CAP as i32),
                    Arg::I(is_sliding as i32),
                    Arg::F(theta),
                    Arg::F(cfg.rms_norm_eps),
                ],
            )?;
            if mb_len >= 32 {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_prefill2,
                    (n_kv as u32, (mb_len as u32).div_ceil(2), 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(pos_ptr),
                        Arg::I(mb_len as i32),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            } else {
                rs.gpu.launch(
                    rs.k.attn_gqa16_tc_stage1,
                    (n_kv as u32, mb_len as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs.s.q_rot.ptr),
                        Arg::P(kc),
                        Arg::P(vc),
                        Arg::P(ks),
                        Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr),
                        Arg::P(rs.s.part_ml.ptr),
                        Arg::P(pos_ptr),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(n_q as i32),
                        Arg::I(n_kv as i32),
                        Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32),
                        Arg::I(is_sliding as i32),
                        Arg::F(scale),
                    ],
                )?;
            }
            rs.gpu.launch(
                rs.k.attn_merge_gate_quant_i8_g256,
                (mb_len as u32, 1, 1),
                512,
                0,
                &[
                    Arg::P(rs.s.part_o.ptr),
                    Arg::P(rs.s.part_ml.ptr),
                    Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.xq_sub.ptr),
                    Arg::P(rs.s.x_scale_sub.ptr),
                    Arg::P(rs.s.x_gsum_sub.ptr),
                    Arg::I(n_q as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(1),
                ],
            )?;
            Self::launch_fq4_linear_from(rs, o_w, rs.s.xq_sub.ptr, rs.s.x_scale_sub.ptr, rs.s.x_gsum_sub.ptr, out_h_ptr, mb_len)
        };

        // Attention half A (own KV) + half B (peer KV) -> local VRAM BF16 fused PostAttnNorm + Res + PreFFNNorm!
        run_attn_half(&lw.qkvg, &lw.o_proj, &rs.kv, own_swa_idx, own_glob_idx, rs.s.partial_h.ptr)?;
        run_attn_half(&pw.qkvg, &pw.o_proj, peer_kv, peer_swa_idx, peer_glob_idx, rs.s.partial_peer.ptr)?;
        rs.gpu.launch(
            rs.k.tp2_reduce_postnorm_res_fused,
            (mb_len as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(h_ptr),
                Arg::P(rs.s.partial_h.ptr),
                Arg::P(rs.s.partial_peer.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::P(lw.post_attn_norm.ptr),
                Arg::P(lw.pre_ffn_norm.ptr),
                Arg::P(rs.s.xq.ptr),
                Arg::P(rs.s.x_scale.ptr),
                Arg::P(rs.s.x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(cfg.post_norm_eps),
                Arg::F(cfg.rms_norm_eps),
                Arg::I(3),
                Arg::I(0),
            ],
        )?;

        // MLP half A + half B -> local VRAM BF16 fused PostFFNNorm + Res + Next InputNorm!
        Self::launch_fq4_linear_from(rs, &lw.mlp_gu, rs.s.xq.ptr, rs.s.x_scale.ptr, rs.s.x_gsum.ptr, rs.s.mlp_gu.ptr, mb_len)?;
        rs.gpu.launch(
            rs.k.swiglu_quant_i8_g256,
            (mb_len as u32, 1, 1),
            512,
            0,
            &[
                Arg::P(rs.s.mlp_gu.ptr),
                Arg::P(rs.s.xq_sub.ptr),
                Arg::P(rs.s.x_scale_sub.ptr),
                Arg::P(rs.s.x_gsum_sub.ptr),
                Arg::I(i_loc as i32),
            ],
        )?;
        Self::launch_fq4_linear_from(rs, &lw.mlp_dn, rs.s.xq_sub.ptr, rs.s.x_scale_sub.ptr, rs.s.x_gsum_sub.ptr, rs.s.partial_h.ptr, mb_len)?;

        Self::launch_fq4_linear_from(rs, &pw.mlp_gu, rs.s.xq.ptr, rs.s.x_scale.ptr, rs.s.x_gsum.ptr, rs.s.mlp_gu.ptr, mb_len)?;
        rs.gpu.launch(
            rs.k.swiglu_quant_i8_g256,
            (mb_len as u32, 1, 1),
            512,
            0,
            &[
                Arg::P(rs.s.mlp_gu.ptr),
                Arg::P(rs.s.xq_sub.ptr),
                Arg::P(rs.s.x_scale_sub.ptr),
                Arg::P(rs.s.x_gsum_sub.ptr),
                Arg::I(i_loc as i32),
            ],
        )?;
        Self::launch_fq4_linear_from(rs, &pw.mlp_dn, rs.s.xq_sub.ptr, rs.s.x_scale_sub.ptr, rs.s.x_gsum_sub.ptr, rs.s.partial_peer.ptr, mb_len)?;

        rs.gpu.launch(
            rs.k.tp2_reduce_postnorm_res_fused,
            (mb_len as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(h_ptr),
                Arg::P(rs.s.partial_h.ptr),
                Arg::P(rs.s.partial_peer.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::P(lw.post_ffn_norm.ptr),
                Arg::P(next_norm_ptr),
                Arg::P(rs.s.xq.ptr),
                Arg::P(rs.s.x_scale.ptr),
                Arg::P(rs.s.x_gsum.ptr),
                Arg::I(h as i32),
                Arg::F(cfg.post_norm_eps),
                Arg::F(cfg.rms_norm_eps),
                Arg::I(3),
                Arg::I(if quant_last_only { 1 } else { 0 }),
            ],
        )
    }

    /// Bidirectional DMA KV sync between GPU0 and GPU1 for PP=2 prefill!
    /// If `peer_to_main == true`:
    ///   - GPU0 `pp_peer_kv` (layers `0..split`, kv_head=1) -> GPU1 `kv` (layers `0..split`)
    ///   - GPU1 `pp_peer_kv` (layers `split..L`, kv_head=0) -> GPU0 `kv` (layers `split..L`)
    /// If `peer_to_main == false` (continuation prefill `pos > 0` warm-up):
    ///   - GPU1 `kv` (layers `0..split`) -> GPU0 `pp_peer_kv` (layers `0..split`)
    ///   - GPU0 `kv` (layers `split..L`) -> GPU1 `pp_peer_kv` (layers `split..L`)
    fn sync_pp_kv_bidir(&mut self, pos_start: usize, count: usize, peer_to_main: bool) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        let n_kv = self.cfg.num_key_value_heads / 2;
        let hd = self.cfg.head_dim;
        let swa_row_b = n_kv * hd * 2;
        let glob_row_b = n_kv * hd;
        let sc_row_b = n_kv * 2;
        let host_base = self.host_pp_kv.as_ref().unwrap().host_ptr();
        let half_cap = 16 * 1024 * 1024usize;

        // Process in slices of <= 512 tokens so each direction fits in <= 6 MB (well under 16 MB)!
        let mut off = 0usize;
        while off < count {
            let cur_pos = pos_start + off;
            let cur_cnt = (count - off).min(512);
            let copy_dir = |src_rank: usize, dst_rank: usize, l0: usize, l1: usize, h_off: usize, do_d2h: bool| -> Result<()> {
                let mut swa_full = 0usize;
                let mut glob_full = 0usize;
                for l in 0..l0 {
                    if self.cfg.is_sliding(l) { swa_full += 1; } else { glob_full += 1; }
                }
                let mut swa_sub = 0usize;
                let mut glob_sub = 0usize;
                let mut ptr_off = h_off;

                let rs = if do_d2h { &self.ranks[src_rank] } else { &self.ranks[dst_rank] };
                let use_subset = if do_d2h { peer_to_main } else { !peer_to_main };
                let kv = if use_subset { rs.pp_peer_kv.as_ref().unwrap() } else { &rs.kv };

                for l in l0..l1 {
                    if self.cfg.is_sliding(l) {
                        let idx = if use_subset { swa_sub } else { swa_full };
                        swa_sub += 1;
                        swa_full += 1;
                        let r0 = cur_pos % SWA_RING_CAP;
                        let len1 = cur_cnt.min(SWA_RING_CAP - r0);
                        let len2 = cur_cnt - len1;
                        for buf in [&kv.swa_k[idx], &kv.swa_v[idx]] {
                            let b1 = len1 * swa_row_b;
                            let p1 = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p1, buf.ptr + (r0 * swa_row_b) as u64, b1)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (r0 * swa_row_b) as u64, p1, b1)?;
                            }
                            ptr_off += b1;
                            if len2 > 0 {
                                let b2 = len2 * swa_row_b;
                                let p2 = unsafe { host_base.add(ptr_off) };
                                if do_d2h {
                                    rs.gpu.dtoh_ptr(p2, buf.ptr, b2)?;
                                } else {
                                    rs.gpu.htod_ptr(buf.ptr, p2, b2)?;
                                }
                                ptr_off += b2;
                            }
                        }
                    } else {
                        let idx = if use_subset { glob_sub } else { glob_full };
                        glob_sub += 1;
                        glob_full += 1;
                        let bk = cur_cnt * glob_row_b;
                        let bs = cur_cnt * sc_row_b;
                        for (buf, rb, bytes) in [
                            (&kv.glob_k[idx], glob_row_b, bk),
                            (&kv.glob_v[idx], glob_row_b, bk),
                            (&kv.glob_ks[idx], sc_row_b, bs),
                            (&kv.glob_vs[idx], sc_row_b, bs),
                        ] {
                            let p = unsafe { host_base.add(ptr_off) };
                            if do_d2h {
                                rs.gpu.dtoh_ptr(p, buf.ptr + (cur_pos * rb) as u64, bytes)?;
                            } else {
                                rs.gpu.htod_ptr(buf.ptr + (cur_pos * rb) as u64, p, bytes)?;
                            }
                            ptr_off += bytes;
                        }
                    }
                }
                debug_assert!(ptr_off - h_off <= half_cap);
                Ok(())
            };

            if peer_to_main {
                // D2H concurrently: GPU0 (0..split) -> host[0..], GPU1 (split..L) -> host[half_cap..]
                copy_dir(0, 1, 0, split, 0, true)?;
                copy_dir(1, 0, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                // H2D concurrently: host[0..] -> GPU1 (0..split), host[half_cap..] -> GPU0 (split..L)
                copy_dir(0, 1, 0, split, 0, false)?;
                copy_dir(1, 0, split, n_layers, half_cap, false)?;
            } else {
                // Continuation warm-up: GPU1 (0..split) -> GPU0 peer, GPU0 (split..L) -> GPU1 peer
                copy_dir(1, 0, 0, split, 0, true)?;
                copy_dir(0, 1, split, n_layers, half_cap, true)?;
                self.ranks[0].gpu.sync()?;
                self.ranks[1].gpu.sync()?;
                copy_dir(1, 0, 0, split, 0, false)?;
                copy_dir(0, 1, split, n_layers, half_cap, false)?;
            }
            self.ranks[0].gpu.sync()?;
            self.ranks[1].gpu.sync()?;
            off += cur_cnt;
        }
        Ok(())
    }

    /// Wave-5B Hybrid Dual-Resident Micro-Batched PP=2 Prefill!
    /// Pipelines `PP_MB = 64` (or `MGX_PP2_MB`) micro-batches across GPU0 (full layers 0..25)
    /// and GPU1 (full layers 26..51) with ZERO TP=2 all-reduces, then syncs the 1-KV-head
    /// shadow slices via DMA (~3-4 ms for 512 tokens) so subsequent TP=2 decode/verify is 100% seamless!
    fn forward_pp2_prefill(
        &mut self,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let split = self.ranks[0].w.pp_split;
        let n_layers = self.cfg.num_hidden_layers;
        let capture_taps = self.dflash.is_some();

        // If continuing from an existing prefix (`pos > 0`), bring shadow peer KVs up to date!
        if start_pos > 0 {
            self.sync_pp_kv_bidir(0, start_pos, false)?;
        }

        // Gather token embeddings on CPU once into pinned staging buffer
        {
            let dst: &mut [u16] = self.host_emb_stage.as_mut_slice();
            self.embed.gather_into(tokens, &mut dst[..m * h]);
        }
        let host_emb_base = self.host_emb_stage.host_ptr();

        let pp_mb: usize = std::env::var("MGX_PP2_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v == 64 || v == 128 || v == 256)
            .unwrap_or(128);
        let n_mb = m.div_ceil(pp_mb);
        assert!(n_mb <= 32);
        let mut pos_arr = [0i32; 32];
        for mb in 0..n_mb {
            pos_arr[mb] = (start_pos + mb * pp_mb) as i32;
        }
        for rs in &self.ranks {
            rs.gpu.htod_async(rs.s.pos_dev_arr.ptr, &pos_arr[..n_mb])?;
        }

        let flag_val = self.exchange.as_mut().unwrap().next_epoch();
        let cfg = &self.cfg;
        let ex = self.exchange.as_ref().unwrap();

        // Precompute SWA / Global base offsets for rank 1 (layers split..n_layers)
        let n_swa_lo = (0..split).filter(|&l| cfg.is_sliding(l)).count();
        let n_glob_lo = split - n_swa_lo;

        let (r0, r1) = self.ranks.split_at_mut(1);
        let rs0 = &mut r0[0];
        let rs1 = &mut r1[0];

        std::thread::scope(|s| -> Result<()> {
            let h1 = s.spawn(move || -> Result<()> {
                rs1.gpu.force_bind();
                for mb in 0..n_mb {
                    let mb_off = mb * pp_mb;
                    let mb_len = (m - mb_off).min(pp_mb);
                    let is_last_mb = mb + 1 == n_mb;
                    let pos_ptr = rs1.s.pos_dev_arr.ptr + (mb * 4) as u64;
                    let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;

                    // Wait for GPU0 to publish micro-batch `mb` after Layer 25, then pull + Layer 26 input_norm + quant!
                    rs1.gpu.wait_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
                    rs1.gpu.launch(
                        rs1.k.tp2_pull_bf16_rmsnorm_quant,
                        (mb_len as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(host_mb_ptr),
                            Arg::P(rs1.s.h.ptr),
                            Arg::P(rs1.w.layers[split].input_norm.ptr),
                            Arg::P(rs1.s.xq.ptr),
                            Arg::P(rs1.s.x_scale.ptr),
                            Arg::P(rs1.s.x_gsum.ptr),
                            Arg::I(h as i32),
                            Arg::F(cfg.rms_norm_eps),
                        ],
                    )?;

                    let mut own_swa = n_swa_lo;
                    let mut own_glob = n_glob_lo;
                    let mut peer_swa = 0usize;
                    let mut peer_glob = 0usize;
                    for l in split..n_layers {
                        if capture_taps {
                            if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                                let slot2 = tap_idx - 3; // layers 37 -> 0, 49 -> 1
                                let tap_dst = rs1.s.tap_buf2.ptr + (mb_off * 2 * h * 2) as u64;
                                rs1.gpu.launch(
                                    rs1.k.capture_tap_compact2_bf16,
                                    (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                    256,
                                    0,
                                    &[
                                        Arg::P(rs1.s.h.ptr),
                                        Arg::P(tap_dst),
                                        Arg::I(h as i32),
                                        Arg::I(slot2 as i32),
                                    ],
                                )?;
                            }
                        }
                        let is_last_layer = l + 1 == n_layers;
                        let (next_norm, quant_last_only) = if !is_last_layer {
                            (rs1.w.layers[l + 1].input_norm.ptr, false)
                        } else if is_last_mb && compute_logits {
                            (rs1.w.final_norm.ptr, true)
                        } else {
                            (0u64, false)
                        };
                        Self::enqueue_pp_layer(
                            rs1,
                            cfg,
                            l,
                            l - split,
                            own_swa,
                            own_glob,
                            peer_swa,
                            peer_glob,
                            rs1.s.h.ptr,
                            pos_ptr,
                            mb_len,
                            next_norm,
                            quant_last_only,
                        )?;
                        if cfg.is_sliding(l) {
                            own_swa += 1;
                            peer_swa += 1;
                        } else {
                            own_glob += 1;
                            peer_glob += 1;
                        }
                    }
                }

                // Final 1-token lm_head shard 1 on GPU1 + publish xq[0] to GPU0!
                if compute_logits {
                    let n_vec = (h / 16) as u32;
                    rs1.gpu.launch(
                        rs1.k.tp2_publish_df_xq_wc,
                        (n_vec.div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.xq.ptr),
                            Arg::P(rs1.s.x_scale.ptr),
                            Arg::P(rs1.s.x_gsum.ptr),
                            Arg::P(ex.df_xq_g0_to_g1()),
                            Arg::P(ex.df_xsc_g0_to_g1()),
                            Arg::P(ex.df_xgs_g0_to_g1()),
                            Arg::I(1),
                            Arg::I(h as i32),
                        ],
                    )?;
                    rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;

                    rs1.gpu.launch(
                        rs1.k.lm_head_fq4_i8_f32,
                        ((rs1.w.lm_head.n as u32).div_ceil(8), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(rs1.w.lm_head.qw.ptr),
                            Arg::P(rs1.w.lm_head.sc_off.ptr),
                            Arg::P(rs1.s.xq.ptr),
                            Arg::P(rs1.s.x_scale.ptr),
                            Arg::P(rs1.s.x_gsum.ptr),
                            Arg::P(rs1.s.logits.ptr),
                            Arg::I(rs1.w.lm_head.n as i32),
                            Arg::I(rs1.w.lm_head.k as i32),
                            Arg::F(cfg.output_multiplier),
                            Arg::F(cfg.final_logit_softcapping),
                        ],
                    )?;
                    rs1.gpu.launch(
                        rs1.k.topk64_stage1,
                        (64, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.logits.ptr),
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::I(rs1.w.lm_head.n as i32),
                            Arg::I(rs1.w.vocab_offset as i32),
                        ],
                    )?;
                    rs1.gpu.launch(
                        rs1.k.topk64_stage2,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(rs1.s.tk_part_val.ptr),
                            Arg::P(rs1.s.tk_part_id.ptr),
                            Arg::P(ex.topk_val_g1()),
                            Arg::P(ex.topk_id_g1()),
                            Arg::I(64 * 16),
                            Arg::I(TOPK_EXCHANGE as i32),
                        ],
                    )?;
                    rs1.gpu.write_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
                }
                Ok(())
            });

            // GPU0 stream: run all micro-batches `0..n_mb` through full layers `0..split`!
            rs0.gpu.force_bind();
            for mb in 0..n_mb {
                let mb_off = mb * pp_mb;
                let mb_len = (m - mb_off).min(pp_mb);
                let h_ptr = rs0.s.h.ptr;
                let pos_ptr = rs0.s.pos_dev_arr.ptr + (mb * 4) as u64;
                let host_mb_ptr = ex.buf_g0_to_g1(0) + (mb_off * h * 2) as u64;
                let emb_src = unsafe { host_emb_base.add(mb_off * h * 2) };
                rs0.gpu.htod_ptr(h_ptr, emb_src, mb_len * h * 2)?;

                rs0.gpu.launch(
                    rs0.k.embed_norm_bf16,
                    (mb_len as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps)],
                )?;
                rs0.gpu.launch(
                    rs0.k.rmsnorm_quant_i8_g256,
                    (mb_len as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(h_ptr),
                        Arg::P(rs0.w.layers[0].input_norm.ptr),
                        Arg::P(rs0.s.xq.ptr),
                        Arg::P(rs0.s.x_scale.ptr),
                        Arg::P(rs0.s.x_gsum.ptr),
                        Arg::I(h as i32),
                        Arg::F(cfg.rms_norm_eps),
                    ],
                )?;

                let mut swa_i = 0usize;
                let mut glob_i = 0usize;
                for l in 0..split {
                    if capture_taps {
                        if let Some(tap_idx) = DFLASH_TAPS.iter().position(|&tl| tl == l) {
                            let tap_dst = rs0.s.tap_buf.ptr + (mb_off * 5 * h * 2) as u64;
                            rs0.gpu.launch(
                                rs0.k.capture_tap_bf16,
                                (((h / 8) as u32).div_ceil(256), mb_len as u32, 1),
                                256,
                                0,
                                &[
                                    Arg::P(h_ptr),
                                    Arg::P(tap_dst),
                                    Arg::I(h as i32),
                                    Arg::I(tap_idx as i32),
                                ],
                            )?;
                        }
                    }
                    let next_norm = if l + 1 < split {
                        rs0.w.layers[l + 1].input_norm.ptr
                    } else {
                        0u64
                    };
                    Self::enqueue_pp_layer(
                        rs0,
                        cfg,
                        l,
                        l,
                        swa_i,
                        glob_i,
                        swa_i,
                        glob_i,
                        h_ptr,
                        pos_ptr,
                        mb_len,
                        next_norm,
                        false,
                    )?;
                    if cfg.is_sliding(l) { swa_i += 1; } else { glob_i += 1; }
                }

                // Publish [mb_len, H] BF16 to mapped host memory & signal GPU1!
                let n8 = ((mb_len * h) / 8) as u32;
                rs0.gpu.launch(
                    rs0.k.tp2_publish_bf16_wc,
                    (n8.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(h_ptr), Arg::P(host_mb_ptr), Arg::I((mb_len * h) as i32)],
                )?;
                rs0.gpu.write_value(ex.flag_g0_to_g1(SYNC_SLOT_PP_MB0 + mb), flag_val)?;
            }

            if compute_logits {
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_PP_FINAL_XQ), flag_val)?;
                let n_vec = (h / 16) as u32;
                rs0.gpu.launch(
                    rs0.k.tp2_pull_df_xq_to_vram,
                    (n_vec.div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(ex.df_xq_g0_to_g1()),
                        Arg::P(ex.df_xsc_g0_to_g1()),
                        Arg::P(ex.df_xgs_g0_to_g1()),
                        Arg::P(rs0.s.xq.ptr),
                        Arg::P(rs0.s.x_scale.ptr),
                        Arg::P(rs0.s.x_gsum.ptr),
                        Arg::I(1),
                        Arg::I(h as i32),
                    ],
                )?;
                rs0.gpu.launch(
                    rs0.k.lm_head_fq4_i8_f32,
                    ((rs0.w.lm_head.n as u32).div_ceil(8), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(rs0.w.lm_head.qw.ptr),
                        Arg::P(rs0.w.lm_head.sc_off.ptr),
                        Arg::P(rs0.s.xq.ptr),
                        Arg::P(rs0.s.x_scale.ptr),
                        Arg::P(rs0.s.x_gsum.ptr),
                        Arg::P(rs0.s.logits.ptr),
                        Arg::I(rs0.w.lm_head.n as i32),
                        Arg::I(rs0.w.lm_head.k as i32),
                        Arg::F(cfg.output_multiplier),
                        Arg::F(cfg.final_logit_softcapping),
                    ],
                )?;
                rs0.gpu.launch(
                    rs0.k.topk64_stage1,
                    (64, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.logits.ptr),
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::I(rs0.w.lm_head.n as i32),
                        Arg::I(rs0.w.vocab_offset as i32),
                    ],
                )?;
                rs0.gpu.launch(
                    rs0.k.topk64_stage2,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rs0.s.tk_part_val.ptr),
                        Arg::P(rs0.s.tk_part_id.ptr),
                        Arg::P(rs0.s.tk_val.ptr),
                        Arg::P(rs0.s.tk_id.ptr),
                        Arg::I(64 * 16),
                        Arg::I(TOPK_EXCHANGE as i32),
                    ],
                )?;
                rs0.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }

            h1.join().unwrap()?;
            Ok(())
        })?;

        self.ranks[0].gpu.sync()?;
        self.ranks[1].gpu.sync()?;

        // Sync the newly written complement KV heads (`~6 MB/dir` for 512 tok -> ~3 ms DMA!)
        self.sync_pp_kv_bidir(start_pos, m, true)?;

        // If DFlash-2 is attached, copy GPU1's compact taps 37 & 49 (`[m, 2, H]` <= 13.6 MB) to GPU0!
        if capture_taps {
            let tap_bytes = m * 2 * h * 2;
            let host_p = self.host_pp_kv.as_ref().unwrap().host_ptr();
            self.ranks[1].gpu.dtoh_ptr(host_p, self.ranks[1].s.tap_buf2.ptr, tap_bytes)?;
            self.ranks[1].gpu.sync()?;
            self.ranks[0].gpu.htod_ptr(self.ranks[0].s.tap_buf2.ptr, host_p, tap_bytes)?;
            self.ranks[0].gpu.launch(
                self.ranks[0].k.scatter_taps_34_bf16,
                (((h / 8) as u32).div_ceil(256), m as u32, 2),
                256,
                0,
                &[
                    Arg::P(self.ranks[0].s.tap_buf2.ptr),
                    Arg::P(self.ranks[0].s.tap_buf.ptr),
                    Arg::I(h as i32),
                ],
            )?;
            self.ranks[0].gpu.sync()?;
        }

        self.pos += m;
        self.spec_committed_block_start = None;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let g0_val: Vec<f32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_val.ptr, TOPK_EXCHANGE)?;
        let g0_id: Vec<i32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_id.ptr, TOPK_EXCHANGE)?;
        let ex = self.exchange.as_ref().unwrap();
        let g1_val: &[f32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                TOPK_EXCHANGE,
            )
        };
        let g1_id: &[i32] = unsafe {
            std::slice::from_raw_parts(
                ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                TOPK_EXCHANGE,
            )
        };
        let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
        for k in 0..TOPK_EXCHANGE {
            if g0_id[k] >= 0 { merged.push((g0_id[k] as u32, g0_val[k])); }
            if g1_id[k] >= 0 { merged.push((g1_id[k] as u32, g1_val[k])); }
        }
        merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(TOPK_EXCHANGE);
        Ok(vec![merged])
    }

    fn forward_chunk(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, compute_logits, false)
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        compute_logits: bool,
        tree_mode: bool,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        if start_pos + m > self.max_ctx {
            bail!("context overflow: {} + {} > {}", start_pos, m, self.max_ctx);
        }

        // Wave-5B Hybrid Dual-Resident Micro-Batched PP=2 Prefill!
        // Eliminates 104 Q8 TP=2 PCIe all-reduces (753 MB -> ~19 MB total over 1 pipeline hop + DMA KV sync!)
        if self.ranks.len() == 2
            && !self.ranks[0].w.pp_peer.is_empty()
            && !tree_mode
            && m >= 128
            && (start_pos == 0 || m >= 256)
        {
            return self.forward_pp2_prefill(tokens, compute_logits);
        }

        {
            let dst: &mut [u16] = self.host_emb_stage.as_mut_slice();
            self.embed.gather_into(tokens, &mut dst[..m * h]);
        }
        let emb_bytes = m * h * 2;
        let pos_i32 = start_pos as i32;

        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_emb_stage.host_ptr(), emb_bytes)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
        }

        let n_splits = Self::choose_splits(start_pos + m, m);
        let can_graph = self.use_graphs && compute_logits && (m == 1 || m == 16 || m == 32);
        let capture_taps = self.dflash.is_some();
        let did_spec_commit = capture_taps && (m == 16 || m == 32);

        if can_graph {
            let key = (m, n_splits, tree_mode);
            if !self.graphs.contains_key(&key) {
                let mut gexecs = Vec::with_capacity(self.ranks.len());
                for rs in &self.ranks {
                    let df_ref = if rs.w.rank == 0 { self.dflash.as_ref() } else { None };
                    rs.gpu.begin_capture()?;
                    Self::enqueue_rank_step(rs, &self.cfg, self.exchange.as_ref(), df_ref, m, n_splits, true, capture_taps, tree_mode, 1)?;
                    gexecs.push(rs.gpu.end_capture()?);
                }
                self.graphs.insert(key, gexecs);
            }
            if let Some(ex) = &mut self.exchange {
                unsafe {
                    std::ptr::write_bytes(ex.flags_buf.host_ptr(), 0, crate::handoff::FLAGS_CLEAR_BYTES);
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                }
            }
            let gexecs = &self.graphs[&key];
            for r in (0..self.ranks.len()).rev() {
                self.ranks[r].gpu.launch_graph(&gexecs[r])?;
            }
        } else {
            let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);
            let cfg = &self.cfg;
            let ex = self.exchange.as_ref();
            let df_ref = self.dflash.as_ref();
            if self.ranks.len() == 2 {
                let (r0, r1) = self.ranks.split_at_mut(1);
                let rs0 = &mut r0[0];
                let rs1 = &mut r1[0];
                std::thread::scope(|s| -> Result<()> {
                    let h1 = s.spawn(move || {
                        rs1.gpu.force_bind();
                        Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, compute_logits, false, tree_mode, flag_val)
                    });
                    rs0.gpu.force_bind();
                    Self::enqueue_rank_step(rs0, cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val)?;
                    h1.join().unwrap()?;
                    Ok(())
                })?;
            } else {
                Self::enqueue_rank_step(&self.ranks[0], cfg, ex, df_ref, m, n_splits, compute_logits, capture_taps, tree_mode, flag_val)?;
            }
        }

        self.ranks[0].gpu.sync()?;
        if self.ranks.len() > 1 && !compute_logits {
            self.ranks[1].gpu.sync()?;
        }
        self.pos += m;
        self.spec_committed_block_start = if did_spec_commit { Some(start_pos) } else { None };

        if !compute_logits {
            return Ok(Vec::new());
        }

        let lm_m = if m <= 32 { m } else { 1 };
        let g0_val: Vec<f32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_val.ptr, lm_m * TOPK_EXCHANGE)?;
        let g0_id: Vec<i32> = self.ranks[0].gpu.download(self.ranks[0].s.tk_id.ptr, lm_m * TOPK_EXCHANGE)?;

        let mut results = Vec::with_capacity(lm_m);
        if let Some(ex) = &self.exchange {
            let g1_val: &[f32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_VAL_G1) as *const f32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            let g1_id: &[i32] = unsafe {
                std::slice::from_raw_parts(
                    ex.flags_buf.host_ptr().add(crate::handoff::OFF_TOPK_ID_G1) as *const i32,
                    lm_m * TOPK_EXCHANGE,
                )
            };
            for t in 0..lm_m {
                let mut merged = Vec::with_capacity(TOPK_EXCHANGE * 2);
                for k in 0..TOPK_EXCHANGE {
                    merged.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                    merged.push((g1_id[t * TOPK_EXCHANGE + k] as u32, g1_val[t * TOPK_EXCHANGE + k]));
                }
                merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                merged.truncate(TOPK_EXCHANGE);
                results.push(merged);
            }
        } else {
            for t in 0..lm_m {
                let mut row = Vec::with_capacity(TOPK_EXCHANGE);
                for k in 0..TOPK_EXCHANGE {
                    row.push((g0_id[t * TOPK_EXCHANGE + k] as u32, g0_val[t * TOPK_EXCHANGE + k]));
                }
                results.push(row);
            }
        }
        Ok(results)
    }

    pub fn debug_last_h8(&self, m: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let off = (m - 1) * h * 2;
        let raw: Vec<u16> = self.ranks[0].gpu.download(self.ranks[0].s.h.ptr + off as u64, 8)?;
        Ok(raw.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect())
    }

    /// Per-stage GPU0 CUDA-event timing breakdown over all 52 layers + lm_head (no graphs).
    pub fn profile_breakdown(&mut self, m: usize) -> Result<Vec<(String, f32)>> {
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        let tokens = vec![1000u32; m];
        {
            let dst: &mut [u16] = self.host_emb_stage.as_mut_slice();
            self.embed.gather_into(&tokens, &mut dst[..m * h]);
        }
        let pos_i32 = start_pos as i32;
        for rs in &self.ranks {
            rs.gpu.htod_ptr(rs.s.h.ptr, self.host_emb_stage.host_ptr(), m * h * 2)?;
            rs.gpu.htod_async(rs.s.pos_dev.ptr, &[pos_i32])?;
        }
        let n_splits = Self::choose_splits(start_pos + m, m);
        let flag_val = self.exchange.as_mut().map(|e| e.next_epoch()).unwrap_or(1);

        let n_layers = self.cfg.num_hidden_layers;
        // 10 stages per layer + emb+in0 + lm_head + topk
        let n_ev = 2 + n_layers * 10 + 2;
        let mut evs = Vec::with_capacity(n_ev);
        for _ in 0..n_ev {
            evs.push(self.ranks[0].gpu.timed_event()?);
        }

        let cfg = &self.cfg;
        let ex = self.exchange.as_ref();
        let tp = self.ranks[0].w.tp_size;
        let n_q = cfg.num_attention_heads / tp;
        let n_kv = cfg.num_key_value_heads / tp;
        let i_loc = cfg.intermediate_size / tp;
        let scale = cfg.attn_scale();
        let swa = cfg.sliding_window;
        let tp2_q4_mode: u8 = std::env::var("MGX_TP2_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let attn_wc_mode: u8 = if m < 4 { 1 } else if tp2_q4_mode == 1 { 4 } else { 2 };
        let mlp_wc_mode: u8 = if m < 4 { 1 } else if tp2_q4_mode == 1 || tp2_q4_mode == 2 { 4 } else { 2 };

        let run_r0 = |rs: &RankState, evs: &[crate::gpu::Event]| -> Result<()> {
            let mut ei = 0usize;
            let rec = |idx: &mut usize| -> Result<()> {
                rs.gpu.record(evs[*idx], false)?;
                *idx += 1;
                Ok(())
            };
            rec(&mut ei)?;
            rs.gpu.launch(rs.k.embed_norm_bf16, (m as u32, 1, 1), 256, 0, &[
                Arg::P(rs.s.h.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
            ])?;
            rs.gpu.launch(rs.k.rmsnorm_quant_i8_g256, (m as u32, 1, 1), 256, 0, &[
                Arg::P(rs.s.h.ptr), Arg::P(rs.w.layers[0].input_norm.ptr), Arg::P(rs.s.xq.ptr),
                Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::I(h as i32), Arg::F(cfg.rms_norm_eps),
            ])?;
            rec(&mut ei)?;

            let mut swa_idx = 0usize;
            let mut glob_idx = 0usize;
            for l in 0..n_layers {
                let lw = &rs.w.layers[l];
                let is_sliding = cfg.is_sliding(l);
                let theta = cfg.rope_theta(l);
                Self::launch_fq4_linear(rs, &lw.qkvg, rs.s.qkvg.ptr, m)?;
                rec(&mut ei)?; // 0: qkvg
                let (kc, vc, ks, vs) = if is_sliding {
                    let i = swa_idx; swa_idx += 1;
                    (rs.kv.swa_k[i].ptr, rs.kv.swa_v[i].ptr, 0u64, 0u64)
                } else {
                    let i = glob_idx; glob_idx += 1;
                    (rs.kv.glob_k[i].ptr, rs.kv.glob_v[i].ptr, rs.kv.glob_ks[i].ptr, rs.kv.glob_vs[i].ptr)
                };
                rs.gpu.launch(rs.k.qk_norm_rope_kv_write, ((n_q + n_kv) as u32, m as u32, 1), 128, 0, &[
                    Arg::P(rs.s.qkvg.ptr), Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc),
                    Arg::P(ks), Arg::P(vs), Arg::P(rs.s.pos_dev.ptr), Arg::P(0), Arg::I(n_q as i32),
                    Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32), Arg::I(is_sliding as i32),
                    Arg::F(theta), Arg::F(cfg.rms_norm_eps),
                ])?;
                rec(&mut ei)?; // 1: qk_rope
                let layer_splits = if is_sliding { n_splits.min(8) } else { n_splits };
                if m >= 32 && layer_splits == 1 {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_prefill2, (n_kv as u32, (m as u32).div_ceil(2), 1), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::I(m as i32), Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                } else {
                    rs.gpu.launch(rs.k.attn_gqa16_tc_stage1, (n_kv as u32, m as u32, layer_splits as u32), 128, 0, &[
                        Arg::P(rs.s.q_rot.ptr), Arg::P(kc), Arg::P(vc), Arg::P(ks), Arg::P(vs),
                        Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.pos_dev.ptr),
                        Arg::P(0), Arg::P(0),
                        Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(SWA_RING_CAP as i32),
                        Arg::I(swa as i32), Arg::I(is_sliding as i32), Arg::F(scale),
                    ])?;
                }
                rec(&mut ei)?; // 2: attn_s1
                rs.gpu.launch(rs.k.attn_merge_gate_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                    Arg::P(rs.s.part_o.ptr), Arg::P(rs.s.part_ml.ptr), Arg::P(rs.s.qkvg.ptr),
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::I(n_q as i32), Arg::I(n_kv as i32), Arg::I(layer_splits as i32),
                ])?;
                rec(&mut ei)?; // 3: attn_merge_q
                Self::launch_fq4_linear(rs, &lw.o_proj, rs.s.partial_h.ptr, m)?;
                rec(&mut ei)?; // 4: o_proj
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_attn_norm.ptr, lw.pre_ffn_norm.ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2, flag_val, attn_wc_mode, false,
                )?;
                rec(&mut ei)?; // 5: tp2_attn_fused
                Self::launch_fq4_linear(rs, &lw.mlp_gu, rs.s.mlp_gu.ptr, m)?;
                rec(&mut ei)?; // 6: mlp_gu
                rs.gpu.launch(rs.k.swiglu_quant_i8_g256, (m as u32, 1, 1), 512, 0, &[
                    Arg::P(rs.s.mlp_gu.ptr), Arg::P(rs.s.xq.ptr), Arg::P(rs.s.x_scale.ptr),
                    Arg::P(rs.s.x_gsum.ptr), Arg::I(i_loc as i32),
                ])?;
                rec(&mut ei)?; // 7: swiglu
                Self::launch_fq4_linear(rs, &lw.mlp_dn, rs.s.partial_h.ptr, m)?;
                rec(&mut ei)?; // 8: mlp_dn
                let (next_norm_ptr, quant_last_only) = if l + 1 < n_layers {
                    (rs.w.layers[l + 1].input_norm.ptr, false)
                } else {
                    (rs.w.final_norm.ptr, m > 32)
                };
                Self::tp2_allreduce_postnorm_fused(
                    rs, ex, lw.post_ffn_norm.ptr, next_norm_ptr, m, h,
                    cfg.post_norm_eps, cfg.rms_norm_eps, l * 2 + 1, flag_val, mlp_wc_mode, quant_last_only,
                )?;
                rec(&mut ei)?; // 9: tp2_mlp_fused
            }
            let lm_m = if m <= 32 { m } else { 1 };
            if let Some(q2) = &rs.w.q2_head {
                rs.gpu.launch(rs.k.q2_prep_x_gsum32, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.xq.ptr), Arg::P(rs.s.q2_gsum32.ptr), Arg::I(q2.k as i32),
                ])?;
                rs.gpu.launch(rs.k.lm_head_q2_screen_i8_mma, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                    Arg::P(q2.data.ptr), Arg::P(q2.scale.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.q2_gsum32.ptr), Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::I(lm_m as i32), Arg::I(q2.n as i32), Arg::I(q2.k as i32),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.lm_head_fq4_rescore_top128, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.w.lm_head.qw.ptr), Arg::P(rs.w.lm_head.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr),
                    Arg::P(rs.s.q2_cand_val.ptr), Arg::P(rs.s.q2_cand_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((Q2_SCREEN_CTAS * 2) as i32), Arg::I(rs.w.lm_head.k as i32),
                    Arg::I(rs.w.vocab_offset as i32), Arg::I(TOPK_EXCHANGE as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
            } else if lm_m <= 4 {
                rs.gpu.launch(rs.k.lm_head_fq4_i8_f32, ((rs.w.lm_head.n as u32).div_ceil(8), lm_m as u32, 1), 128, 0, &[
                    Arg::P(rs.w.lm_head.qw.ptr), Arg::P(rs.w.lm_head.sc_off.ptr), Arg::P(rs.s.xq.ptr),
                    Arg::P(rs.s.x_scale.ptr), Arg::P(rs.s.x_gsum.ptr), Arg::P(rs.s.logits.ptr),
                    Arg::I(rs.w.lm_head.n as i32), Arg::I(rs.w.lm_head.k as i32),
                    Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                ])?;
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage1, (64, lm_m as u32, 1), 256, 0, &[
                    Arg::P(rs.s.logits.ptr), Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::I(rs.w.lm_head.n as i32), Arg::I(rs.w.vocab_offset as i32),
                ])?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I(64 * 16), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            } else {
                for chunk_off in (0..lm_m).step_by(16) {
                    let cm = (lm_m - chunk_off).min(16);
                    rs.gpu.launch(rs.k.lm_head_fq4_i8_mma_bn64_topk, (Q2_SCREEN_CTAS as u32, 1, 1), 128, 0, &[
                        Arg::P(rs.w.lm_head.qw.ptr), Arg::P(rs.w.lm_head.sc_off_gm.ptr),
                        Arg::P(rs.s.xq.ptr + (chunk_off * h) as u64),
                        Arg::P(rs.s.x_scale.ptr + (chunk_off * 4) as u64),
                        Arg::P(rs.s.x_gsum.ptr + (chunk_off * (h / 256) * 4) as u64),
                        Arg::P(rs.s.tk_part_val.ptr + (chunk_off * Q2_SCREEN_CTAS * 4 * 4) as u64),
                        Arg::P(rs.s.tk_part_id.ptr + (chunk_off * Q2_SCREEN_CTAS * 4 * 4) as u64),
                        Arg::I(cm as i32), Arg::I(rs.w.lm_head.n as i32), Arg::I(rs.w.lm_head.k as i32),
                        Arg::I(rs.w.vocab_offset as i32), Arg::F(cfg.output_multiplier), Arg::F(cfg.final_logit_softcapping),
                    ])?;
                }
                rec(&mut ei)?;
                rs.gpu.launch(rs.k.topk64_stage2, (lm_m as u32, 1, 1), 256, 0, &[
                    Arg::P(rs.s.tk_part_val.ptr), Arg::P(rs.s.tk_part_id.ptr),
                    Arg::P(rs.s.tk_val.ptr), Arg::P(rs.s.tk_id.ptr),
                    Arg::I((Q2_SCREEN_CTAS * 4) as i32), Arg::I(TOPK_EXCHANGE as i32),
                ])?;
            }
            if let Some(ex) = ex {
                rs.gpu.wait_value(ex.flag_g1_to_g0(SYNC_SLOT_LM_HEAD), flag_val)?;
            }
            rec(&mut ei)?;
            Ok(())
        };

        if self.ranks.len() == 2 {
            let (r0, r1) = self.ranks.split_at_mut(1);
            let rs0 = &mut r0[0];
            let rs1 = &mut r1[0];
            let ev_ref = &evs;
            std::thread::scope(|s| -> Result<()> {
                let h1 = s.spawn(move || {
                    rs1.gpu.force_bind();
                    Self::enqueue_rank_step(rs1, cfg, ex, None, m, n_splits, true, false, false, flag_val)
                });
                rs0.gpu.force_bind();
                run_r0(rs0, ev_ref)?;
                h1.join().unwrap()?;
                Ok(())
            })?;
        } else {
            run_r0(&self.ranks[0], &evs)?;
        }
        self.ranks[0].gpu.sync()?;

        let names = [
            "qkvg", "qk_rope", "attn_s1", "attn_merge_q",
            "o_proj", "tp2_attn_fused", "mlp_gu", "swiglu", "mlp_dn", "tp2_mlp_fused",
        ];
        let mut sums = [0.0f32; 10];
        let mut swa_s1 = 0.0f32;
        let mut glob_s1 = 0.0f32;
        let emb_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[1])?;
        for l in 0..n_layers {
            let base = 1 + l * 10;
            for j in 0..10 {
                let dt = self.ranks[0].gpu.elapsed_ms(evs[base + j], evs[base + j + 1])?;
                sums[j] += dt;
                if j == 2 {
                    if self.cfg.is_sliding(l) { swa_s1 += dt; } else { glob_s1 += dt; }
                }
            }
        }
        let end_l = 1 + n_layers * 10;
        let lm_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l], evs[end_l + 1])?;
        let tk_ms = self.ranks[0].gpu.elapsed_ms(evs[end_l + 1], evs[end_l + 2])?;
        let tot_ms = self.ranks[0].gpu.elapsed_ms(evs[0], evs[end_l + 2])?;
        for e in evs {
            self.ranks[0].gpu.destroy_event(e);
        }

        let mut out = vec![("emb_norm_in0".to_string(), emb_ms)];
        for (j, name) in names.iter().enumerate() {
            out.push(((*name).to_string(), sums[j]));
        }
        out.push(("  (attn_s1_swa39)".to_string(), swa_s1));
        out.push(("  (attn_s1_glob13)".to_string(), glob_s1));
        out.push(("lm_head".to_string(), lm_ms));
        out.push(("topk_sync".to_string(), tk_ms));
        out.push(("TOTAL".to_string(), tot_ms));
        Ok(out)
    }

    pub fn supports_vision(&self) -> bool {
        false
    }

    pub fn attach_vision(&mut self, _vision_mgx: &MgxFile) -> Result<()> {
        bail!("vision tower is currently implemented on the Metal 4.1 backend (--features metal)")
    }

    pub fn attach_engram_graft(
        &mut self,
        _adapter_path: &std::path::Path,
        _tables_dir: &std::path::Path,
        _alpha: f32,
        _recipient_tok_json: &str,
    ) -> Result<()> {
        bail!("Layer-1 Engram graft is currently implemented on the Metal 4.1 backend (--features metal)")
    }

    pub fn set_engram_alpha(&mut self, _alpha: f32) {}
    pub fn has_engram_graft(&self) -> bool {
        false
    }
    pub fn attach_cvec(&mut self, _cvec_path: &std::path::Path, _scale: f32) -> Result<()> {
        bail!("control vector projection is currently implemented on the Metal 4.1 backend (--features metal)")
    }
    pub fn set_cvec_scale(&mut self, _scale: f32) {}
    pub fn has_cvec(&self) -> bool {
        false
    }
    pub fn sync_prefix_tokens(&mut self, _prefix: &[u32]) {}

    pub fn encode_patches_raw(
        &self,
        _patches_bf16: &[u16],
        _grid_h: usize,
        _grid_w: usize,
    ) -> Result<mgx_core::vision::EncodedImage> {
        bail!("vision tower is not attached")
    }

    pub fn encode_image_raw(
        &self,
        _raw_bytes: &[u8],
    ) -> Result<std::sync::Arc<mgx_core::vision::EncodedImage>> {
        bail!("vision tower is not attached")
    }

    pub fn prefill_multimodal_with_dflash(
        &mut self,
        tokens: &[u32],
        img_spans: &[(usize, std::sync::Arc<mgx_core::vision::EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        if !img_spans.is_empty() {
            bail!("vision prefill is not enabled on this backend");
        }
        self.prefill_with_dflash(tokens)
    }
}
