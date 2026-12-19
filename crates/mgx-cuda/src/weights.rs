//! Weight loader & offline SM86 repacker for `Muse-Glimmer-1.5-30B` `.mgx` files.
//!
//! Repacks Meta's `FRAC_Q4_G256` tensors ONCE in parallel on CPU:
//!   - Meta byte `j`: `q[2j] | (q[2j+1] << 4)`
//!   - Repacked u32 `w`: low nibbles = `[q0,q1,q2,q3]`, high nibbles = `[q4,q5,q6,q7]`
//!     so `w & 0x0F0F0F0F` and `(w>>4) & 0x0F0F0F0F` feed directly into SM86 `__dp4a`
//!     AND `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with ZERO shuffles!
//!   - Scales + offsets interleaved as `half2` (`u32`: low 16 = scale f16, high 16 = offset f16).
//!
//! Slices cleanly for TP=2 on exact group-256 boundaries (zero padding, zero rescaling!):
//!   - Fused `qkvg_proj`: `[Q/tp + KV/tp + KV/tp + Q/tp, H]`
//!   - Row-parallel `o_proj`: `[H, Q/tp]`
//!   - Fused `mlp_gu_proj`: `[2 * I/tp, H]`
//!   - Row-parallel `mlp_down_proj`: `[H, I/tp]`
//!   - Vocab-sharded `lm_head`: `[V/tp, H]`

use anyhow::{bail, Result};
use mgx_core::{DType, MgxFile, MuseGlimmerConfig};
use rayon::prelude::*;

use crate::gpu::{Arg, Buf, Gpu};

pub const Q2_SCREEN_CTAS: usize = 328;

pub struct Fq4Matrix {
    pub qw: Buf,        // [n, k/8] u32
    pub sc_off: Buf,    // [n, k/256] half2 (u32) — row-major for M<=4 GEMV
    pub sc_off_gm: Buf, // [k/256, n] half2 (u32) — group-major 16B-coalesced for MMA GEMM cp.async!
    pub n: usize,
    pub k: usize,
}

pub struct Q2LmHead {
    pub data: Buf,  // [n_tiles, k/64, 32] uint4
    pub scale: Buf, // [n_tiles, k/64, 32] half2
    pub n: usize,
    pub k: usize,
}

impl Q2LmHead {
    pub fn pack_from_fq4(gpu: &Gpu, fq: &Fq4Matrix) -> Result<Self> {
        let n_tiles = fq.n.div_ceil(32);
        let nw4 = fq.k / 64;
        let data_bytes = n_tiles * nw4 * 32 * 16;
        let scale_bytes = n_tiles * nw4 * 32 * 4;
        let data = gpu.alloc(data_bytes)?;
        let scale = gpu.alloc(scale_bytes)?;
        let k_pack = gpu.kernel("q2_pack_fq4_to_q2")?;
        gpu.launch(
            k_pack,
            (n_tiles as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(fq.qw.ptr),
                Arg::P(fq.sc_off.ptr),
                Arg::P(data.ptr),
                Arg::P(scale.ptr),
                Arg::I(fq.n as i32),
                Arg::I(fq.k as i32),
            ],
        )?;
        gpu.sync()?;
        Ok(Self {
            data,
            scale,
            n: fq.n,
            k: fq.k,
        })
    }
}

pub struct LayerWeights {
    pub input_norm: Buf,     // [H] f32 (pre-offset 1+w)
    pub post_attn_norm: Buf, // [H] f32 (pre-offset 1+w)
    pub pre_ffn_norm: Buf,   // [H] f32 (pre-offset 1+w)
    pub post_ffn_norm: Buf,  // [H] f32 (pre-offset 1+w)
    pub qkvg: Fq4Matrix,     // fused [Q_local + 2*KV_local + Q_local, H]
    pub o_proj: Fq4Matrix,   // [H, Q_local]
    pub mlp_gu: Fq4Matrix,   // fused [2 * I_local, H]
    pub mlp_dn: Fq4Matrix,   // [H, I_local]
}

pub struct PeerLayerWeights {
    pub qkvg: Fq4Matrix,
    pub o_proj: Fq4Matrix,
    pub mlp_gu: Fq4Matrix,
    pub mlp_dn: Fq4Matrix,
}

pub struct RankWeights {
    pub rank: usize,
    pub tp_size: usize,
    pub layers: Vec<LayerWeights>,
    /// Wave-5B Hybrid PP=2 Prefill complement-half weights:
    /// rank 0 holds rank-1 slices for layers `0..pp_split`;
    /// rank 1 holds rank-0 slices for layers `pp_split..n_layers` (+3.28 GB/GPU!).
    pub pp_split: usize,
    pub pp_peer: Vec<PeerLayerWeights>,
    pub final_norm: Buf, // [H] f32 (plain scale)
    pub lm_head: Fq4Matrix,
    pub q2_head: Option<Q2LmHead>,
    pub vocab_offset: usize,
    pub vram_bytes: usize,
}

/// Repack a contiguous slice of rows `[row_start..row_end)` and columns `[col_start..col_end)`
/// (both col_start and col_end must be multiples of 256!) from Meta's FRAC_Q4_G256 tensor.
pub(crate) fn repack_fq4_slice(
    mgx: &MgxFile,
    name: &str,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::FracQ4G256 {
        bail!("{name}: expected FRAC_Q4_G256, got {:?}", meta.dtype);
    }
    let full_n = meta.shape[0];
    let full_k = meta.shape[1];
    assert!(row_start + row_count <= full_n);
    assert!(col_start + col_count <= full_k);
    assert!(col_start % 256 == 0 && col_count % 256 == 0);

    let sc_off_b = meta.meta_u64("sc_off")? as usize;
    let off_off_b = meta.meta_u64("off_off")? as usize;
    let full_groups = full_k / 256;
    let g_start = col_start / 256;
    let g_count = col_count / 256;
    let k_words = col_count / 8;

    let qw_src = &raw[..full_n * (full_k / 2)];
    let sc_src = bytemuck::cast_slice::<u8, u16>(&raw[sc_off_b..sc_off_b + full_n * full_groups * 2]);
    let of_src = bytemuck::cast_slice::<u8, u16>(&raw[off_off_b..off_off_b + full_n * full_groups * 2]);

    let mut qw_out = vec![0u32; row_count * k_words];
    let mut so_out = vec![0u32; row_count * g_count];

    qw_out
        .par_chunks_mut(k_words)
        .zip(so_out.par_chunks_mut(g_count))
        .enumerate()
        .for_each(|(r_rel, (w_dst, so_dst))| {
            let r = row_start + r_rel;
            let row_bytes = &qw_src[r * (full_k / 2) + col_start / 2..r * (full_k / 2) + (col_start + col_count) / 2];
            // Every 4 input bytes = 8 consecutive nibbles (q0..q7):
            //   b0 = q0 | (q1<<4), b1 = q2 | (q3<<4), b2 = q4 | (q5<<4), b3 = q6 | (q7<<4)
            // Target u32:
            //   byte 0 = q0 | (q4<<4), byte 1 = q1 | (q5<<4), byte 2 = q2 | (q6<<4), byte 3 = q3 | (q7<<4)
            for w in 0..k_words {
                let b0 = row_bytes[w * 4];
                let b1 = row_bytes[w * 4 + 1];
                let b2 = row_bytes[w * 4 + 2];
                let b3 = row_bytes[w * 4 + 3];
                let q0 = b0 & 0x0F;
                let q1 = b0 >> 4;
                let q2 = b1 & 0x0F;
                let q3 = b1 >> 4;
                let q4 = b2 & 0x0F;
                let q5 = b2 >> 4;
                let q6 = b3 & 0x0F;
                let q7 = b3 >> 4;
                let o0 = (q0 | (q4 << 4)) as u32;
                let o1 = (q1 | (q5 << 4)) as u32;
                let o2 = (q2 | (q6 << 4)) as u32;
                let o3 = (q3 | (q7 << 4)) as u32;
                w_dst[w] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            }
            let s_row = &sc_src[r * full_groups + g_start..r * full_groups + g_start + g_count];
            let o_row = &of_src[r * full_groups + g_start..r * full_groups + g_start + g_count];
            for g in 0..g_count {
                so_dst[g] = (s_row[g] as u32) | ((o_row[g] as u32) << 16);
            }
        });

    Ok((qw_out, so_out))
}

pub(crate) fn upload_fq4(gpu: &Gpu, qw: &[u32], so: &[u32], n: usize, k: usize) -> Result<Fq4Matrix> {
    let n_groups = k / 256;
    let mut so_gm = vec![0u32; n_groups * n];
    so_gm.par_chunks_mut(n).enumerate().for_each(|(g, dst)| {
        for r in 0..n {
            dst[r] = so[r * n_groups + g];
        }
    });
    let b_qw = gpu.upload(qw)?;
    let b_so = gpu.upload(so)?;
    let b_so_gm = gpu.upload(&so_gm)?;
    Ok(Fq4Matrix {
        qw: b_qw,
        sc_off: b_so,
        sc_off_gm: b_so_gm,
        n,
        k,
    })
}

pub(crate) fn load_f32_buf(gpu: &Gpu, mgx: &MgxFile, name: &str) -> Result<Buf> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::F32 {
        bail!("{name}: expected F32, got {:?}", meta.dtype);
    }
    gpu.upload(raw)
}

impl RankWeights {
    pub fn load(gpu: &Gpu, mgx: &MgxFile, cfg: &MuseGlimmerConfig, rank: usize, tp_size: usize) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let i_full = cfg.intermediate_size;
        let v_full = cfg.vocab_size;

        assert!(q_full % tp_size == 0 && kv_full % tp_size == 0 && i_full % tp_size == 0 && v_full % tp_size == 0);
        let q_loc = q_full / tp_size;
        let kv_loc = kv_full / tp_size;
        let i_loc = i_full / tp_size;
        let v_loc = v_full / tp_size;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut vram_bytes = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let input_norm = load_f32_buf(gpu, mgx, &format!("{lp}.input_layernorm.weight"))?;
            let post_attn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let pre_ffn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let post_ffn_norm = load_f32_buf(gpu, mgx, &format!("{lp}.post_feedforward_layernorm.weight"))?;

            // Fused QKV+Gate: [q_loc + kv_loc + kv_loc + q_loc, H]
            let (qw_q, so_q) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.q_proj.weight"), rank * q_loc, q_loc, 0, h)?;
            let (qw_k, so_k) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.k_proj.weight"), rank * kv_loc, kv_loc, 0, h)?;
            let (qw_v, so_v) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.v_proj.weight"), rank * kv_loc, kv_loc, 0, h)?;
            let (qw_g, so_g) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.gate_proj.weight"), rank * q_loc, q_loc, 0, h)?;
            let mut qw_qkvg = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len() + qw_g.len());
            qw_qkvg.extend_from_slice(&qw_q);
            qw_qkvg.extend_from_slice(&qw_k);
            qw_qkvg.extend_from_slice(&qw_v);
            qw_qkvg.extend_from_slice(&qw_g);
            let mut so_qkvg = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len() + so_g.len());
            so_qkvg.extend_from_slice(&so_q);
            so_qkvg.extend_from_slice(&so_k);
            so_qkvg.extend_from_slice(&so_v);
            so_qkvg.extend_from_slice(&so_g);
            let qkvg = upload_fq4(gpu, &qw_qkvg, &so_qkvg, 2 * q_loc + 2 * kv_loc, h)?;

            // Row-parallel o_proj: [H, q_loc]
            let (qw_o, so_o) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, rank * q_loc, q_loc)?;
            let o_proj = upload_fq4(gpu, &qw_o, &so_o, h, q_loc)?;

            // Fused MLP gate+up: [2 * i_loc, H]
            let (qw_mg, so_mg) = repack_fq4_slice(mgx, &format!("{lp}.mlp.gate_proj.weight"), rank * i_loc, i_loc, 0, h)?;
            let (qw_mu, so_mu) = repack_fq4_slice(mgx, &format!("{lp}.mlp.up_proj.weight"), rank * i_loc, i_loc, 0, h)?;
            let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
            qw_gu.extend_from_slice(&qw_mg);
            qw_gu.extend_from_slice(&qw_mu);
            let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
            so_gu.extend_from_slice(&so_mg);
            so_gu.extend_from_slice(&so_mu);
            let mlp_gu = upload_fq4(gpu, &qw_gu, &so_gu, 2 * i_loc, h)?;

            // Row-parallel MLP down_proj: [H, i_loc]
            let (qw_dn, so_dn) = repack_fq4_slice(mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, rank * i_loc, i_loc)?;
            let mlp_dn = upload_fq4(gpu, &qw_dn, &so_dn, h, i_loc)?;

            vram_bytes += input_norm.bytes + post_attn_norm.bytes + pre_ffn_norm.bytes + post_ffn_norm.bytes
                + qkvg.qw.bytes + qkvg.sc_off.bytes + qkvg.sc_off_gm.bytes
                + o_proj.qw.bytes + o_proj.sc_off.bytes + o_proj.sc_off_gm.bytes
                + mlp_gu.qw.bytes + mlp_gu.sc_off.bytes + mlp_gu.sc_off_gm.bytes
                + mlp_dn.qw.bytes + mlp_dn.sc_off.bytes + mlp_dn.sc_off_gm.bytes;

            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                qkvg,
                o_proj,
                mlp_gu,
                mlp_dn,
            });
        }

        let pp_split = cfg.num_hidden_layers / 2;
        let enable_pp2 = tp_size == 2
            && std::env::var("MGX_PP2_PREFILL").ok().as_deref() != Some("0");
        let mut pp_peer = Vec::new();
        if enable_pp2 {
            let peer_rank = 1 - rank;
            let (l_start, l_end) = if rank == 0 {
                (0, pp_split)
            } else {
                (pp_split, cfg.num_hidden_layers)
            };
            pp_peer.reserve(l_end - l_start);
            for l in l_start..l_end {
                let lp = format!("layers.{l}");
                let (qw_q, so_q) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.q_proj.weight"), peer_rank * q_loc, q_loc, 0, h)?;
                let (qw_k, so_k) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.k_proj.weight"), peer_rank * kv_loc, kv_loc, 0, h)?;
                let (qw_v, so_v) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.v_proj.weight"), peer_rank * kv_loc, kv_loc, 0, h)?;
                let (qw_g, so_g) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.gate_proj.weight"), peer_rank * q_loc, q_loc, 0, h)?;
                let mut qw_qkvg = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len() + qw_g.len());
                qw_qkvg.extend_from_slice(&qw_q);
                qw_qkvg.extend_from_slice(&qw_k);
                qw_qkvg.extend_from_slice(&qw_v);
                qw_qkvg.extend_from_slice(&qw_g);
                let mut so_qkvg = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len() + so_g.len());
                so_qkvg.extend_from_slice(&so_q);
                so_qkvg.extend_from_slice(&so_k);
                so_qkvg.extend_from_slice(&so_v);
                so_qkvg.extend_from_slice(&so_g);
                let qkvg = upload_fq4(gpu, &qw_qkvg, &so_qkvg, 2 * q_loc + 2 * kv_loc, h)?;

                let (qw_o, so_o) = repack_fq4_slice(mgx, &format!("{lp}.self_attn.o_proj.weight"), 0, h, peer_rank * q_loc, q_loc)?;
                let o_proj = upload_fq4(gpu, &qw_o, &so_o, h, q_loc)?;

                let (qw_mg, so_mg) = repack_fq4_slice(mgx, &format!("{lp}.mlp.gate_proj.weight"), peer_rank * i_loc, i_loc, 0, h)?;
                let (qw_mu, so_mu) = repack_fq4_slice(mgx, &format!("{lp}.mlp.up_proj.weight"), peer_rank * i_loc, i_loc, 0, h)?;
                let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
                qw_gu.extend_from_slice(&qw_mg);
                qw_gu.extend_from_slice(&qw_mu);
                let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
                so_gu.extend_from_slice(&so_mg);
                so_gu.extend_from_slice(&so_mu);
                let mlp_gu = upload_fq4(gpu, &qw_gu, &so_gu, 2 * i_loc, h)?;

                let (qw_dn, so_dn) = repack_fq4_slice(mgx, &format!("{lp}.mlp.down_proj.weight"), 0, h, peer_rank * i_loc, i_loc)?;
                let mlp_dn = upload_fq4(gpu, &qw_dn, &so_dn, h, i_loc)?;

                vram_bytes += qkvg.qw.bytes + qkvg.sc_off.bytes + qkvg.sc_off_gm.bytes
                    + o_proj.qw.bytes + o_proj.sc_off.bytes + o_proj.sc_off_gm.bytes
                    + mlp_gu.qw.bytes + mlp_gu.sc_off.bytes + mlp_gu.sc_off_gm.bytes
                    + mlp_dn.qw.bytes + mlp_dn.sc_off.bytes + mlp_dn.sc_off_gm.bytes;
                pp_peer.push(PeerLayerWeights { qkvg, o_proj, mlp_gu, mlp_dn });
            }
        }

        let final_norm = load_f32_buf(gpu, mgx, "norm.weight")?;
        let (qw_lm, so_lm) = repack_fq4_slice(mgx, "lm_head.weight", rank * v_loc, v_loc, 0, h)?;
        let lm_head = upload_fq4(gpu, &qw_lm, &so_lm, v_loc, h)?;
        let use_q2 = std::env::var("MGX_Q2_HEAD")
            .map(|v| v == "1")
            .unwrap_or(false);
        let q2_head = if use_q2 {
            Some(Q2LmHead::pack_from_fq4(gpu, &lm_head)?)
        } else {
            None
        };
        vram_bytes += final_norm.bytes
            + lm_head.qw.bytes
            + lm_head.sc_off.bytes
            + lm_head.sc_off_gm.bytes
            + q2_head.as_ref().map(|q| q.data.bytes + q.scale.bytes).unwrap_or(0);

        Ok(Self {
            rank,
            tp_size,
            layers,
            pp_split,
            pp_peer,
            final_norm,
            lm_head,
            q2_head,
            vocab_offset: rank * v_loc,
            vram_bytes,
        })
    }
}
