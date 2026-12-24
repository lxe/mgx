//! Native Apple Silicon Metal 4.1 NAX backend for `Muse-Glimmer-1.5-30B` + `DFlash-2`.
//!
//! Exposes the exact same `MgxEngine` / `Topology` / `DraftBlockResult` interface as `mgx-cuda`,
//! allowing `mgx-server` (OpenAI/Anthropic API, embedded llama.cpp WebUI, ZE/MZE tree verification,
//! SuffixDrafterV5, and wide BurstEdit) to run natively on Apple M5 Ultra with zero duplication!

use anyhow::{bail, Result};
use mgx_core::cvec::ControlVector;
use mgx_core::engram::{EngramAdapterWeights, EngramL1Reader, ENGRAM_DIM};
use mgx_core::vision::{
    compute_vision_geometry, hash_image_bytes, preprocess_image_bytes, EncodedImage, VisAttnTile,
    VIS_MAX_IMAGE_TOKENS,
};
use mgx_core::{DType, HostEmbedTable, MgxFile, MuseGlimmerConfig};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const DFLASH_BLOCK_SIZE: usize = 16;
pub const DFLASH_NUM_SLOTS: usize = 15;
pub const DFLASH_TOP_K: usize = 16;
pub const DFLASH_MASK_TOKEN_ID: u32 = 201818;
pub const MAX_CHUNK_M: usize = 512;
pub const SWA_RING_CAP: usize = 2592;
pub const TOPK_EXCHANGE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Topology {
    Tp2,
    SingleGpu,
}

impl Default for Topology {
    fn default() -> Self {
        Self::SingleGpu
    }
}

impl Topology {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "metal" | "single" | "single-gpu" | "tp1" | "gpu0" | "m5" => Some(Self::SingleGpu),
            "tp2" | "tp" | "dual" => Some(Self::SingleGpu), // Apple Silicon uses unified memory
            _ => None,
        }
    }
}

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

#[cfg(feature = "metal")]
mod ffi {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct MgxMetalHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct MgxTargetDesc {
        pub hidden_size: i32,
        pub intermediate_size: i32,
        pub num_hidden_layers: i32,
        pub num_attention_heads: i32,
        pub num_key_value_heads: i32,
        pub head_dim: i32,
        pub vocab_size: i32,
        pub sliding_window: i32,
        pub max_ctx: i32,
        pub swa_ring_cap: i32,
        pub rms_norm_eps: f32,
        pub post_norm_eps: f32,
        pub output_multiplier: f32,
        pub final_logit_softcapping: f32,
        pub attn_scale: f32,
        pub is_sliding: *const u8,
        pub rope_theta: *const f32,
    }

    #[repr(C)]
    pub struct MgxDFlashDesc {
        pub hidden_size: i32,
        pub intermediate_size: i32,
        pub num_hidden_layers: i32,
        pub num_attention_heads: i32,
        pub num_key_value_heads: i32,
        pub head_dim: i32,
        pub vocab_size: i32,
        pub sliding_window: i32,
        pub swa_ring_cap: i32,
        pub rms_norm_eps: f32,
        pub attn_scale: f32,
    }

    extern "C" {
        pub fn mgx_metal_create(
            shader_src: *const c_char,
            cache_dir: *const c_char,
            desc: *const MgxTargetDesc,
            gpu_name_out: *mut c_char,
            gpu_name_cap: usize,
        ) -> *mut MgxMetalHandle;
        pub fn mgx_metal_destroy(h: *mut MgxMetalHandle);
        pub fn mgx_metal_set_layer_norms(
            h: *mut MgxMetalHandle,
            layer: i32,
            input_norm: *const f32,
            post_attn_norm: *const f32,
            pre_ffn_norm: *const f32,
            post_ffn_norm: *const f32,
        ) -> i32;
        pub fn mgx_metal_set_layer_fq4(
            h: *mut MgxMetalHandle,
            layer: i32,
            kind: i32,
            qw: *const u32,
            sc_off: *const u32,
            sc_off_gm: *const u32,
            n: i32,
            k: i32,
        ) -> i32;
        pub fn mgx_metal_set_final_weights(
            h: *mut MgxMetalHandle,
            final_norm: *const f32,
            lm_qw: *const u32,
            lm_so: *const u32,
            lm_so_gm: *const u32,
            vocab_size: i32,
            hidden_size: i32,
        ) -> i32;
        pub fn mgx_metal_commit_residency(h: *mut MgxMetalHandle) -> i32;
        pub fn mgx_metal_vram_bytes(h: *const MgxMetalHandle) -> u64;
        pub fn mgx_metal_kv_bytes(h: *const MgxMetalHandle) -> u64;
        pub fn mgx_metal_forward(
            h: *mut MgxMetalHandle,
            emb_bf16: *const u16,
            m: i32,
            start_pos: i32,
            compute_logits: i32,
            capture_taps: i32,
            overlap_dflash: i32,
            tree_mode: i32,
            tree_depths: *const i32,
            tree_masks: *const u16,
            out_val: *mut f32,
            out_id: *mut i32,
        ) -> i32;
        pub fn mgx_metal_compact_tree(
            h: *mut MgxMetalHandle,
            block_start: i32,
            path_nodes: *const i32,
            path_len: i32,
        ) -> i32;
        pub fn mgx_metal_debug_last_h8(h: *mut MgxMetalHandle, m: i32, out8: *mut f32) -> i32;
        pub fn mgx_metal_profile(
            h: *mut MgxMetalHandle,
            emb_bf16: *const u16,
            m: i32,
            start_pos: i32,
            out_ms: *mut f32,
        ) -> i32;
        pub fn mgx_metal_dflash_init(
            h: *mut MgxMetalHandle,
            desc: *const MgxDFlashDesc,
            fc_qw: *const u32,
            fc_so: *const u32,
            fc_so_gm: *const u32,
            hidden_norm: *const f32,
            final_norm: *const f32,
            sel_hproj_bf16: *const u16,
            sel_pred_bf16: *const u16,
            sel_succ_bf16: *const u16,
            mask_emb_bf16: *const u16,
        ) -> i32;
        pub fn mgx_metal_dflash_set_layer(
            h: *mut MgxMetalHandle,
            layer: i32,
            in_norm: *const f32,
            post_norm: *const f32,
            q_norm: *const f32,
            k_norm: *const f32,
            attn_base_bf16: *const u16,
            attn_kproj_bf16: *const u16,
            mlp_base_bf16: *const u16,
            mlp_kproj_bf16: *const u16,
            qkv_qw: *const u32,
            qkv_so: *const u32,
            qkv_so_gm: *const u32,
            kv_so_gm: *const u32,
            o_qw: *const u32,
            o_so: *const u32,
            o_so_gm: *const u32,
            gu_qw: *const u32,
            gu_so: *const u32,
            gu_so_gm: *const u32,
            dn_qw: *const u32,
            dn_so: *const u32,
            dn_so_gm: *const u32,
        ) -> i32;
        pub fn mgx_metal_dflash_vram_bytes(h: *const MgxMetalHandle) -> u64;
        pub fn mgx_metal_dflash_commit_ctx(h: *mut MgxMetalHandle, n_tokens: i32, start_pos: i32) -> i32;
        pub fn mgx_metal_dflash_draft(
            h: *mut MgxMetalHandle,
            anchor_emb_bf16: *const u16,
            anchor_id: i32,
            ctx_len: i32,
            out_cand_ids: *mut i32,
            out_scores: *mut f32,
        ) -> i32;
        pub fn mgx_metal_vision_init(
            h: *mut MgxMetalHandle,
            desc: *const MgxVisionDesc,
            patch_img_bf16: *const u16,
            pos_embed_bf16: *const u16,
            ln_pre_w: *const f32,
            ln_pre_b: *const f32,
            ln_post_w: *const f32,
            ln_post_b: *const f32,
            adapter_fc1_bf16: *const u16,
            adapter_fc2_bf16: *const u16,
            proj_bf16: *const u16,
        ) -> i32;
        pub fn mgx_metal_vision_set_layer(
            h: *mut MgxMetalHandle,
            layer: i32,
            norm1_w: *const f32,
            norm1_b: *const f32,
            qkv_bf16: *const u16,
            qkv_b: *const f32,
            proj_bf16: *const u16,
            proj_b: *const f32,
            norm2_w: *const f32,
            norm2_b: *const f32,
            fc1_bf16: *const u16,
            fc1_b: *const f32,
            fc2_bf16: *const u16,
            fc2_b: *const f32,
        ) -> i32;
        pub fn mgx_metal_vision_vram_bytes(h: *const MgxMetalHandle) -> u64;
        pub fn mgx_metal_vision_encode(
            h: *mut MgxMetalHandle,
            patches_bf16: *const u16,
            grid_h: i32,
            grid_w: i32,
            interp_idx: *const i32,
            interp_wt: *const f32,
            win_idx: *const i32,
            rev_idx: *const i32,
            cos_sin: *const f32,
            win_tiles: *const super::VisAttnTile,
            n_win_tiles: i32,
            full_tiles: *const super::VisAttnTile,
            n_full_tiles: i32,
            out_embeds_bf16: *mut u16,
            out_ms: *mut f64,
        ) -> i32;
        pub fn mgx_metal_engram_init(
            h: *mut MgxMetalHandle,
            d_engram: i32,
            d_model: i32,
            eps: f32,
            tau: f32,
            gamma: f32,
            gate_bias: f32,
            norm_e: *const f32,
            norm_h: *const f32,
            norm_k: *const f32,
            w_key_bf16: *const u16,
            w_val_bf16: *const u16,
        ) -> i32;
        pub fn mgx_metal_engram_set_step(
            h: *mut MgxMetalHandle,
            e_bf16: *const u16,
            valid: *const u8,
            m: i32,
            alpha: f32,
        ) -> i32;
        pub fn mgx_metal_engram_vram_bytes(h: *const MgxMetalHandle) -> u64;
        pub fn mgx_metal_cvec_init(
            h: *mut MgxMetalHandle,
            dirs_f32: *const f32,
            layer_mask: *const u8,
            n_layers: i32,
            hidden_size: i32,
            scale: f32,
        ) -> i32;
        pub fn mgx_metal_cvec_set_scale(h: *mut MgxMetalHandle, scale: f32);
    }

    #[repr(C)]
    pub struct MgxVisionDesc {
        pub hidden_size: i32,
        pub intermediate_size: i32,
        pub num_hidden_layers: i32,
        pub num_attention_heads: i32,
        pub head_dim: i32,
        pub out_hidden_size: i32,
        pub projector_hidden_size: i32,
        pub text_hidden_size: i32,
        pub layer_norm_eps: f32,
        pub text_rms_norm_eps: f32,
        pub is_full_attn: *const u8,
    }
}

#[cfg(feature = "metal")]
fn repack_fq4(mgx: &MgxFile, name: &str) -> Result<(Vec<u32>, Vec<u32>, usize, usize)> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::FracQ4G256 {
        bail!("{name}: expected FRAC_Q4_G256, got {:?}", meta.dtype);
    }
    let n = meta.shape[0];
    let k = meta.shape[1];
    let sc_off_b = meta.meta_u64("sc_off")? as usize;
    let off_off_b = meta.meta_u64("off_off")? as usize;
    let n_groups = k / 256;
    let k_words = k / 8;

    let qw_src = &raw[..n * (k / 2)];
    let sc_src = bytemuck::cast_slice::<u8, u16>(&raw[sc_off_b..sc_off_b + n * n_groups * 2]);
    let of_src = bytemuck::cast_slice::<u8, u16>(&raw[off_off_b..off_off_b + n * n_groups * 2]);

    let mut qw_out = vec![0u32; n * k_words];
    let mut so_out = vec![0u32; n * n_groups];

    qw_out
        .par_chunks_mut(k_words)
        .zip(so_out.par_chunks_mut(n_groups))
        .enumerate()
        .for_each(|(r, (w_dst, so_dst))| {
            let row_bytes = &qw_src[r * (k / 2)..(r + 1) * (k / 2)];
            for w in 0..k_words {
                let b0 = row_bytes[w * 4];
                let b1 = row_bytes[w * 4 + 1];
                let b2 = row_bytes[w * 4 + 2];
                let b3 = row_bytes[w * 4 + 3];
                let o0 = ((b0 & 0x0F) | ((b2 & 0x0F) << 4)) as u32;
                let o1 = ((b0 >> 4) | ((b2 >> 4) << 4)) as u32;
                let o2 = ((b1 & 0x0F) | ((b3 & 0x0F) << 4)) as u32;
                let o3 = ((b1 >> 4) | ((b3 >> 4) << 4)) as u32;
                w_dst[w] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
            }
            let s_row = &sc_src[r * n_groups..(r + 1) * n_groups];
            let o_row = &of_src[r * n_groups..(r + 1) * n_groups];
            for g in 0..n_groups {
                so_dst[g] = (s_row[g] as u32) | ((o_row[g] as u32) << 16);
            }
        });

    Ok((qw_out, so_out, n, k))
}

#[cfg(feature = "metal")]
fn transpose_so_gm(so: &[u32], n: usize, k: usize) -> Vec<u32> {
    let n_groups = k / 256;
    let mut gm = vec![0u32; n_groups * n];
    gm.par_chunks_mut(n).enumerate().for_each(|(g, dst)| {
        for r in 0..n {
            dst[r] = so[r * n_groups + g];
        }
    });
    gm
}

#[cfg(feature = "metal")]
fn tensor_f32<'a>(mgx: &'a MgxFile, name: &str) -> Result<&'a [f32]> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::F32 {
        bail!("{name}: expected F32, got {:?}", meta.dtype);
    }
    Ok(bytemuck::cast_slice(raw))
}

#[cfg(feature = "metal")]
fn tensor_bf16<'a>(mgx: &'a MgxFile, name: &str) -> Result<&'a [u16]> {
    let (meta, raw) = mgx.tensor(name)?;
    if meta.dtype != DType::BF16 {
        bail!("{name}: expected BF16, got {:?}", meta.dtype);
    }
    Ok(bytemuck::cast_slice(raw))
}

#[cfg(feature = "metal")]
struct EngramRuntime {
    reader: EngramL1Reader,
    alpha: f32,
    e_stage: Vec<u16>,
    valid_stage: Vec<u8>,
}

#[cfg(feature = "metal")]
pub struct MgxEngine {
    pub cfg: MuseGlimmerConfig,
    pub topology: Topology,
    pub max_ctx: usize,
    pub pos: usize,
    pub use_graphs: bool,
    embed: HostEmbedTable,
    emb_stage: Vec<u16>,
    handle: *mut ffi::MgxMetalHandle,
    has_dflash: bool,
    has_vision: bool,
    vision_cache: Mutex<VecDeque<(u64, usize, Arc<EncodedImage>)>>,
    spec_committed_block_start: Option<usize>,
    engram: Option<EngramRuntime>,
    engram_history: Vec<u32>,
    last_tree_tokens: [u32; 16],
    has_cvec: bool,
}

#[cfg(feature = "metal")]
unsafe impl Send for MgxEngine {}

#[cfg(feature = "metal")]
impl Drop for MgxEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { ffi::mgx_metal_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "metal")]
impl MgxEngine {
    pub fn load(mgx: &MgxFile, _topology: Topology, max_ctx: usize) -> Result<Self> {
        let cfg: MuseGlimmerConfig = serde_json::from_value(mgx.header.config.clone())?;
        let embed = HostEmbedTable::from_mgx(mgx)?;

        let shader_src = concat!(
            include_str!("../shaders/00_common.metal"),
            "\n",
            include_str!("../shaders/01_fq4_gemm.metal"),
            "\n",
            include_str!("../shaders/02_attention.metal"),
            "\n",
            include_str!("../shaders/03_dflash2.metal"),
            "\n",
            include_str!("../shaders/04_vision.metal"),
            "\n",
            include_str!("../shaders/05_engram.metal"),
            "\n",
        );
        let c_shader = CString::new(shader_src)?;
        let cache_dir = std::env::var("HOME")
            .map(|h| format!("{h}/.cache/mgx"))
            .unwrap_or_else(|_| "/tmp/mgx-cache".into());
        let c_cache = CString::new(cache_dir)?;

        let is_sliding: Vec<u8> = (0..cfg.num_hidden_layers)
            .map(|l| u8::from(cfg.is_sliding(l)))
            .collect();
        let rope_theta: Vec<f32> = (0..cfg.num_hidden_layers)
            .map(|l| cfg.rope_theta(l))
            .collect();

        let desc = ffi::MgxTargetDesc {
            hidden_size: cfg.hidden_size as i32,
            intermediate_size: cfg.intermediate_size as i32,
            num_hidden_layers: cfg.num_hidden_layers as i32,
            num_attention_heads: cfg.num_attention_heads as i32,
            num_key_value_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            vocab_size: cfg.vocab_size as i32,
            sliding_window: cfg.sliding_window as i32,
            max_ctx: max_ctx as i32,
            swa_ring_cap: 4096, // power-of-2 (>= 2048+512) for 1-cycle ring bitmask!
            rms_norm_eps: cfg.rms_norm_eps,
            post_norm_eps: cfg.post_norm_eps,
            output_multiplier: cfg.output_multiplier,
            final_logit_softcapping: cfg.final_logit_softcapping,
            attn_scale: cfg.attn_scale(),
            is_sliding: is_sliding.as_ptr(),
            rope_theta: rope_theta.as_ptr(),
        };

        let mut gpu_name_buf = [0i8; 128];
        let handle = unsafe {
            ffi::mgx_metal_create(
                c_shader.as_ptr(),
                c_cache.as_ptr(),
                &desc,
                gpu_name_buf.as_mut_ptr(),
                gpu_name_buf.len(),
            )
        };
        if handle.is_null() {
            bail!("failed to initialize Metal 4.1 engine");
        }
        let gpu_name = unsafe { CStr::from_ptr(gpu_name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let h = cfg.hidden_size;
        let q_full = cfg.num_attention_heads * cfg.head_dim;
        let kv_full = cfg.num_key_value_heads * cfg.head_dim;
        let i_full = cfg.intermediate_size;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let in_n = tensor_f32(mgx, &format!("{lp}.input_layernorm.weight"))?;
            let pa_n = tensor_f32(mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let pf_n = tensor_f32(mgx, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
            let pp_n = tensor_f32(mgx, &format!("{lp}.post_feedforward_layernorm.weight"))?;
            let rc = unsafe {
                ffi::mgx_metal_set_layer_norms(handle, l as i32, in_n.as_ptr(), pa_n.as_ptr(), pf_n.as_ptr(), pp_n.as_ptr())
            };
            if rc != 0 {
                bail!("failed uploading layer {l} norms");
            }

            // Fused QKV+Gate
            let (qw_q, so_q, _, _) = repack_fq4(mgx, &format!("{lp}.self_attn.q_proj.weight"))?;
            let (qw_k, so_k, _, _) = repack_fq4(mgx, &format!("{lp}.self_attn.k_proj.weight"))?;
            let (qw_v, so_v, _, _) = repack_fq4(mgx, &format!("{lp}.self_attn.v_proj.weight"))?;
            let (qw_g, so_g, _, _) = repack_fq4(mgx, &format!("{lp}.self_attn.gate_proj.weight"))?;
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
            let n_qkvg = 2 * q_full + 2 * kv_full;
            let so_qkvg_gm = transpose_so_gm(&so_qkvg, n_qkvg, h);
            if unsafe {
                ffi::mgx_metal_set_layer_fq4(
                    handle, l as i32, 0, qw_qkvg.as_ptr(), so_qkvg.as_ptr(), so_qkvg_gm.as_ptr(), n_qkvg as i32, h as i32,
                )
            } != 0 {
                bail!("failed uploading layer {l} qkvg");
            }

            // o_proj
            let (qw_o, so_o, _, _) = repack_fq4(mgx, &format!("{lp}.self_attn.o_proj.weight"))?;
            let so_o_gm = transpose_so_gm(&so_o, h, q_full);
            if unsafe {
                ffi::mgx_metal_set_layer_fq4(
                    handle, l as i32, 1, qw_o.as_ptr(), so_o.as_ptr(), so_o_gm.as_ptr(), h as i32, q_full as i32,
                )
            } != 0 {
                bail!("failed uploading layer {l} o_proj");
            }

            // Fused MLP gate+up
            let (qw_mg, so_mg, _, _) = repack_fq4(mgx, &format!("{lp}.mlp.gate_proj.weight"))?;
            let (qw_mu, so_mu, _, _) = repack_fq4(mgx, &format!("{lp}.mlp.up_proj.weight"))?;
            let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
            qw_gu.extend_from_slice(&qw_mg);
            qw_gu.extend_from_slice(&qw_mu);
            let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
            so_gu.extend_from_slice(&so_mg);
            so_gu.extend_from_slice(&so_mu);
            let so_gu_gm = transpose_so_gm(&so_gu, 2 * i_full, h);
            if unsafe {
                ffi::mgx_metal_set_layer_fq4(
                    handle, l as i32, 2, qw_gu.as_ptr(), so_gu.as_ptr(), so_gu_gm.as_ptr(), (2 * i_full) as i32, h as i32,
                )
            } != 0 {
                bail!("failed uploading layer {l} mlp_gu");
            }

            // MLP down_proj
            let (qw_dn, so_dn, _, _) = repack_fq4(mgx, &format!("{lp}.mlp.down_proj.weight"))?;
            let so_dn_gm = transpose_so_gm(&so_dn, h, i_full);
            if unsafe {
                ffi::mgx_metal_set_layer_fq4(
                    handle, l as i32, 3, qw_dn.as_ptr(), so_dn.as_ptr(), so_dn_gm.as_ptr(), h as i32, i_full as i32,
                )
            } != 0 {
                bail!("failed uploading layer {l} mlp_dn");
            }
        }

        let final_norm = tensor_f32(mgx, "norm.weight")?;
        let (lm_qw, lm_so, v_n, v_k) = repack_fq4(mgx, "lm_head.weight")?;
        let lm_so_gm = transpose_so_gm(&lm_so, v_n, v_k);
        if unsafe {
            ffi::mgx_metal_set_final_weights(
                handle, final_norm.as_ptr(), lm_qw.as_ptr(), lm_so.as_ptr(), lm_so_gm.as_ptr(), v_n as i32, v_k as i32,
            )
        } != 0 {
            bail!("failed uploading final_norm / lm_head");
        }

        if unsafe { ffi::mgx_metal_commit_residency(handle) } != 0 {
            bail!("failed committing Metal residency set");
        }

        let w_bytes = unsafe { ffi::mgx_metal_vram_bytes(handle) };
        let kv_bytes = unsafe { ffi::mgx_metal_kv_bytes(handle) };
        eprintln!(
            "[mgx-metal] {} (Metal 4.1 NAX): weights {:.2} GB (W4A16 FRAC_Q4_G256) + BF16 KV(ctx={}) {:.2} GB = {:.2} GB",
            gpu_name,
            w_bytes as f64 / 1e9,
            max_ctx,
            kv_bytes as f64 / 1e9,
            (w_bytes + kv_bytes) as f64 / 1e9
        );

        Ok(Self {
            cfg,
            topology: Topology::SingleGpu,
            max_ctx,
            pos: 0,
            use_graphs: true,
            embed,
            emb_stage: vec![0u16; MAX_CHUNK_M * h],
            handle,
            has_dflash: false,
            has_vision: false,
            vision_cache: Mutex::new(VecDeque::with_capacity(16)),
            spec_committed_block_start: None,
            engram: None,
            engram_history: Vec::with_capacity(4096),
            last_tree_tokens: [0u32; 16],
            has_cvec: false,
        })
    }

    pub fn attach_engram_graft(
        &mut self,
        adapter_path: &Path,
        tables_dir: &Path,
        alpha: f32,
        recipient_tok_json: &str,
    ) -> Result<()> {
        let w = EngramAdapterWeights::load(adapter_path)?;
        if w.d_model != self.cfg.hidden_size {
            bail!(
                "Engram adapter d_model={} does not match Muse hidden_size={}",
                w.d_model,
                self.cfg.hidden_size
            );
        }
        let reader = EngramL1Reader::open(tables_dir, recipient_tok_json)?;
        let rc = unsafe {
            ffi::mgx_metal_engram_init(
                self.handle,
                w.d_engram as i32,
                w.d_model as i32,
                w.eps,
                w.tau,
                w.gamma,
                w.gate_bias,
                w.norm_e.as_ptr(),
                w.norm_h.as_ptr(),
                w.norm_k.as_ptr(),
                w.w_key_bf16.as_ptr(),
                w.w_val_bf16.as_ptr(),
            )
        };
        if rc != 0 {
            bail!("mgx_metal_engram_init failed");
        }
        if unsafe { ffi::mgx_metal_commit_residency(self.handle) } != 0 {
            bail!("failed re-committing Metal residency set after Engram graft load");
        }
        let v_mb = unsafe { ffi::mgx_metal_engram_vram_bytes(self.handle) } as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[mgx-metal] Layer-1 Engram graft loaded: {:.1} MiB adapter (tau={:.3}, gamma={:.4}, alpha={:.2})",
            v_mb, w.tau, w.gamma, alpha
        );
        self.engram = Some(EngramRuntime {
            reader,
            alpha,
            e_stage: vec![0u16; MAX_CHUNK_M * ENGRAM_DIM],
            valid_stage: vec![0u8; MAX_CHUNK_M],
        });
        Ok(())
    }

    pub fn set_engram_alpha(&mut self, alpha: f32) {
        if let Some(ref mut g) = self.engram {
            g.alpha = alpha;
        }
    }

    pub fn has_engram_graft(&self) -> bool {
        self.engram.is_some()
    }

    pub fn attach_cvec(&mut self, cvec_path: &std::path::Path, scale: f32) -> Result<()> {
        let cv = ControlVector::load_gguf(cvec_path, self.cfg.num_hidden_layers, self.cfg.hidden_size)?;
        let rc = unsafe {
            ffi::mgx_metal_cvec_init(
                self.handle,
                cv.dirs_f32.as_ptr(),
                cv.layer_mask.as_ptr(),
                cv.n_layers as i32,
                cv.hidden_size as i32,
                scale,
            )
        };
        if rc != 0 {
            bail!("mgx_metal_cvec_init failed");
        }
        if unsafe { ffi::mgx_metal_commit_residency(self.handle) } != 0 {
            bail!("failed re-committing Metal residency set after cvec load");
        }
        let kb = (cv.dirs_f32.len() * 4) as f64 / 1024.0;
        eprintln!(
            "[mgx-metal] Control vector loaded: {} ({}/{} layers, {:.1} KiB, project scale={:.2})",
            cvec_path.display(),
            cv.n_active,
            cv.n_layers,
            kb,
            scale
        );
        self.has_cvec = true;
        Ok(())
    }

    pub fn set_cvec_scale(&mut self, scale: f32) {
        if self.has_cvec {
            unsafe { ffi::mgx_metal_cvec_set_scale(self.handle, scale) };
        }
    }

    pub fn has_cvec(&self) -> bool {
        self.has_cvec
    }

    pub fn sync_prefix_tokens(&mut self, prefix: &[u32]) {
        self.engram_history.clear();
        self.engram_history.extend_from_slice(prefix);
    }

    pub fn supports_vision(&self) -> bool {
        self.has_vision
    }

    pub fn attach_vision(&mut self, vision_mgx: &MgxFile) -> Result<()> {
        let vc = &vision_mgx.header.config;
        let meta = &vision_mgx.header.metadata;
        let hidden_size = vc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(1536) as i32;
        let intermediate_size = vc.get("intermediate_size").and_then(|v| v.as_u64()).unwrap_or(8960) as i32;
        let num_hidden_layers = vc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(50) as i32;
        let num_attention_heads = vc.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(16) as i32;
        let head_dim = hidden_size / num_attention_heads;
        let layer_norm_eps = vc.get("layer_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
        let out_hidden_size = meta.get("out_hidden_size").and_then(|v| v.as_u64()).unwrap_or(6144) as i32;
        let projector_hidden_size = meta.get("projector_hidden_size").and_then(|v| v.as_u64()).unwrap_or(4096) as i32;
        let text_hidden_size = self.cfg.hidden_size as i32;
        let text_rms_norm_eps = self.cfg.rms_norm_eps;

        let is_full_attn: Vec<u8> = vc
            .get("layer_types")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|x| u8::from(x.as_str() == Some("full_attention")))
                    .collect()
            })
            .unwrap_or_else(|| vec![0u8; num_hidden_layers as usize]);

        let vdesc = ffi::MgxVisionDesc {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            out_hidden_size,
            projector_hidden_size,
            text_hidden_size,
            layer_norm_eps,
            text_rms_norm_eps,
            is_full_attn: is_full_attn.as_ptr(),
        };

        let patch_img = tensor_bf16(vision_mgx, "patch_embed_img.weight")?;
        let pos_embed = tensor_bf16(vision_mgx, "pos_embed.weight")?;
        let ln_pre_w = tensor_f32(vision_mgx, "ln_pre.weight")?;
        let ln_pre_b = tensor_f32(vision_mgx, "ln_pre.bias")?;
        let ln_post_w = tensor_f32(vision_mgx, "ln_post.weight")?;
        let ln_post_b = tensor_f32(vision_mgx, "ln_post.bias")?;
        let ad_fc1 = tensor_bf16(vision_mgx, "adapter.fc1.weight")?;
        let ad_fc2 = tensor_bf16(vision_mgx, "adapter.fc2.weight")?;
        let proj = tensor_bf16(vision_mgx, "projection.weight")?;

        let rc = unsafe {
            ffi::mgx_metal_vision_init(
                self.handle,
                &vdesc,
                patch_img.as_ptr(),
                pos_embed.as_ptr(),
                ln_pre_w.as_ptr(),
                ln_pre_b.as_ptr(),
                ln_post_w.as_ptr(),
                ln_post_b.as_ptr(),
                ad_fc1.as_ptr(),
                ad_fc2.as_ptr(),
                proj.as_ptr(),
            )
        };
        if rc != 0 {
            bail!("mgx_metal_vision_init failed");
        }

        for l in 0..num_hidden_layers as usize {
            let p = format!("layers.{l}");
            let norm1_w = tensor_f32(vision_mgx, &format!("{p}.norm1.weight"))?;
            let norm1_b = tensor_f32(vision_mgx, &format!("{p}.norm1.bias"))?;
            let qkv_w = tensor_bf16(vision_mgx, &format!("{p}.attn.qkv.weight"))?;
            let qkv_b = tensor_f32(vision_mgx, &format!("{p}.attn.qkv.bias"))?;
            let proj_w = tensor_bf16(vision_mgx, &format!("{p}.attn.proj.weight"))?;
            let proj_b = tensor_f32(vision_mgx, &format!("{p}.attn.proj.bias"))?;
            let norm2_w = tensor_f32(vision_mgx, &format!("{p}.norm2.weight"))?;
            let norm2_b = tensor_f32(vision_mgx, &format!("{p}.norm2.bias"))?;
            let fc1_w = tensor_bf16(vision_mgx, &format!("{p}.mlp.fc1.weight"))?;
            let fc1_b = tensor_f32(vision_mgx, &format!("{p}.mlp.fc1.bias"))?;
            let fc2_w = tensor_bf16(vision_mgx, &format!("{p}.mlp.fc2.weight"))?;
            let fc2_b = tensor_f32(vision_mgx, &format!("{p}.mlp.fc2.bias"))?;

            let lrc = unsafe {
                ffi::mgx_metal_vision_set_layer(
                    self.handle,
                    l as i32,
                    norm1_w.as_ptr(),
                    norm1_b.as_ptr(),
                    qkv_w.as_ptr(),
                    qkv_b.as_ptr(),
                    proj_w.as_ptr(),
                    proj_b.as_ptr(),
                    norm2_w.as_ptr(),
                    norm2_b.as_ptr(),
                    fc1_w.as_ptr(),
                    fc1_b.as_ptr(),
                    fc2_w.as_ptr(),
                    fc2_b.as_ptr(),
                )
            };
            if lrc != 0 {
                bail!("mgx_metal_vision_set_layer({l}) failed");
            }
        }

        unsafe { ffi::mgx_metal_commit_residency(self.handle) };
        let v_gb = unsafe { ffi::mgx_metal_vision_vram_bytes(self.handle) } as f64 / 1e9;
        eprintln!(
            "[mgx-metal] Vision tower loaded: {num_hidden_layers}L BF16 ViT-G/14 ({v_gb:.2} GB unified memory, single-CB Metal 4.1 NAX)"
        );
        self.has_vision = true;
        Ok(())
    }

    pub fn encode_patches_raw(
        &self,
        patches_bf16: &[u16],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<EncodedImage> {
        if !self.has_vision {
            bail!("vision tower not attached (pass --vision <path>)");
        }
        let geom = compute_vision_geometry(grid_h, grid_w);
        let mut out_embeds = vec![0u16; geom.n_tokens * self.cfg.hidden_size];
        let mut gpu_ms = 0.0f64;
        let rc = unsafe {
            ffi::mgx_metal_vision_encode(
                self.handle,
                patches_bf16.as_ptr(),
                grid_h as i32,
                grid_w as i32,
                geom.interp_idx.as_ptr(),
                geom.interp_wt.as_ptr(),
                geom.win_idx.as_ptr(),
                geom.rev_idx.as_ptr(),
                geom.cos_sin.as_ptr(),
                geom.win_tiles.as_ptr(),
                geom.win_tiles.len() as i32,
                geom.full_tiles.as_ptr(),
                geom.full_tiles.len() as i32,
                out_embeds.as_mut_ptr(),
                &mut gpu_ms,
            )
        };
        if rc != 0 {
            bail!("mgx_metal_vision_encode failed ({grid_h}x{grid_w})");
        }
        Ok(EncodedImage {
            grid_h,
            grid_w,
            n_tokens: geom.n_tokens,
            embeds_bf16: out_embeds,
            encode_ms: gpu_ms,
        })
    }

    /// Encode (or hit 16-entry LRU cache for) an image from raw PNG/JPEG/WebP/GIF/BMP bytes.
    pub fn encode_image_raw(&self, raw_bytes: &[u8]) -> Result<Arc<EncodedImage>> {
        if !self.has_vision {
            bail!("vision tower not attached (pass --vision <path>)");
        }
        let key = (hash_image_bytes(raw_bytes), raw_bytes.len());
        if let Ok(mut cache) = self.vision_cache.lock() {
            if let Some(pos) = cache.iter().position(|(h, l, _)| (*h, *l) == key) {
                let item = cache.remove(pos).unwrap();
                let res = item.2.clone();
                cache.push_front(item);
                return Ok(res);
            }
        }
        let (patches, grid_h, grid_w) = preprocess_image_bytes(raw_bytes, VIS_MAX_IMAGE_TOKENS)?;
        let enc = Arc::new(self.encode_patches_raw(&patches, grid_h, grid_w)?);
        if let Ok(mut cache) = self.vision_cache.lock() {
            if cache.len() >= 16 {
                cache.pop_back();
            }
            cache.push_front((key.0, key.1, enc.clone()));
        }
        Ok(enc)
    }

    pub fn attach_dflash2(&mut self, _target_mgx: &MgxFile, draft_mgx: &MgxFile) -> Result<()> {
        let dcfg: DFlash2Config = serde_json::from_value(draft_mgx.header.config.clone())?;
        let h = dcfg.hidden_size;
        let q_full = dcfg.num_attention_heads * dcfg.head_dim;
        let kv_full = dcfg.num_key_value_heads * dcfg.head_dim;
        let i_full = dcfg.intermediate_size;

        let (fc_qw, fc_so, _, _) = repack_fq4(draft_mgx, "fc.weight")?;
        let fc_so_gm = transpose_so_gm(&fc_so, h, 5 * h);
        let hidden_norm = tensor_f32(draft_mgx, "hidden_norm.weight")?;
        let final_norm = tensor_f32(draft_mgx, "norm.weight")?;
        let sel_hproj = tensor_bf16(draft_mgx, "candidate_selector.hidden_projection.weight")?;
        let sel_pred = tensor_bf16(draft_mgx, "candidate_selector.predecessor_codebook")?;
        let sel_succ = tensor_bf16(draft_mgx, "candidate_selector.successor_codebook")?;

        let mut mask_emb = vec![0u16; h];
        self.embed.gather_into(&[DFLASH_MASK_TOKEN_ID], &mut mask_emb);

        let ddesc = ffi::MgxDFlashDesc {
            hidden_size: h as i32,
            intermediate_size: i_full as i32,
            num_hidden_layers: dcfg.num_hidden_layers as i32,
            num_attention_heads: dcfg.num_attention_heads as i32,
            num_key_value_heads: dcfg.num_key_value_heads as i32,
            head_dim: dcfg.head_dim as i32,
            vocab_size: dcfg.vocab_size as i32,
            sliding_window: dcfg.sliding_window as i32,
            swa_ring_cap: 4096, // power-of-2 (>= 2048+512) for 1-cycle ring bitmask!
            rms_norm_eps: dcfg.rms_norm_eps,
            attn_scale: 1.0f32 / (dcfg.head_dim as f32).sqrt(),
        };

        if unsafe {
            ffi::mgx_metal_dflash_init(
                self.handle,
                &ddesc,
                fc_qw.as_ptr(),
                fc_so.as_ptr(),
                fc_so_gm.as_ptr(),
                hidden_norm.as_ptr(),
                final_norm.as_ptr(),
                sel_hproj.as_ptr(),
                sel_pred.as_ptr(),
                sel_succ.as_ptr(),
                mask_emb.as_ptr(),
            )
        } != 0 {
            bail!("failed initializing DFlash-2 on Metal");
        }

        for l in 0..dcfg.num_hidden_layers {
            let lp = format!("layers.{l}");
            let in_n = tensor_f32(draft_mgx, &format!("{lp}.input_layernorm.weight"))?;
            let po_n = tensor_f32(draft_mgx, &format!("{lp}.post_attention_layernorm.weight"))?;
            let q_n = tensor_f32(draft_mgx, &format!("{lp}.self_attn.q_norm.weight"))?;
            let k_n = tensor_f32(draft_mgx, &format!("{lp}.self_attn.k_norm.weight"))?;
            let ab = tensor_bf16(draft_mgx, &format!("{lp}.attention_conv.base_kernel"))?;
            let ak = tensor_bf16(draft_mgx, &format!("{lp}.attention_conv.kernel_projection.weight"))?;
            let mb = tensor_bf16(draft_mgx, &format!("{lp}.mlp_conv.base_kernel"))?;
            let mk = tensor_bf16(draft_mgx, &format!("{lp}.mlp_conv.kernel_projection.weight"))?;

            let (qw_q, so_q, _, _) = repack_fq4(draft_mgx, &format!("{lp}.self_attn.q_proj.weight"))?;
            let (qw_k, so_k, _, _) = repack_fq4(draft_mgx, &format!("{lp}.self_attn.k_proj.weight"))?;
            let (qw_v, so_v, _, _) = repack_fq4(draft_mgx, &format!("{lp}.self_attn.v_proj.weight"))?;
            let mut qw_qkv = Vec::with_capacity(qw_q.len() + qw_k.len() + qw_v.len());
            qw_qkv.extend_from_slice(&qw_q);
            qw_qkv.extend_from_slice(&qw_k);
            qw_qkv.extend_from_slice(&qw_v);
            let mut so_qkv = Vec::with_capacity(so_q.len() + so_k.len() + so_v.len());
            so_qkv.extend_from_slice(&so_q);
            so_qkv.extend_from_slice(&so_k);
            so_qkv.extend_from_slice(&so_v);
            let so_qkv_gm = transpose_so_gm(&so_qkv, q_full + 2 * kv_full, h);

            let n_grp_h = h / 256;
            let kv_n = 2 * kv_full;
            let mut kv_so_gm = vec![0u32; n_grp_h * kv_n];
            for g in 0..n_grp_h {
                for r in 0..kv_n {
                    kv_so_gm[g * kv_n + r] = so_qkv[(q_full + r) * n_grp_h + g];
                }
            }

            let (qw_o, so_o, _, _) = repack_fq4(draft_mgx, &format!("{lp}.self_attn.o_proj.weight"))?;
            let so_o_gm = transpose_so_gm(&so_o, h, q_full);

            let (qw_mg, so_mg, _, _) = repack_fq4(draft_mgx, &format!("{lp}.mlp.gate_proj.weight"))?;
            let (qw_mu, so_mu, _, _) = repack_fq4(draft_mgx, &format!("{lp}.mlp.up_proj.weight"))?;
            let mut qw_gu = Vec::with_capacity(qw_mg.len() + qw_mu.len());
            qw_gu.extend_from_slice(&qw_mg);
            qw_gu.extend_from_slice(&qw_mu);
            let mut so_gu = Vec::with_capacity(so_mg.len() + so_mu.len());
            so_gu.extend_from_slice(&so_mg);
            so_gu.extend_from_slice(&so_mu);
            let so_gu_gm = transpose_so_gm(&so_gu, 2 * i_full, h);

            let (qw_dn, so_dn, _, _) = repack_fq4(draft_mgx, &format!("{lp}.mlp.down_proj.weight"))?;
            let so_dn_gm = transpose_so_gm(&so_dn, h, i_full);

            if unsafe {
                ffi::mgx_metal_dflash_set_layer(
                    self.handle,
                    l as i32,
                    in_n.as_ptr(),
                    po_n.as_ptr(),
                    q_n.as_ptr(),
                    k_n.as_ptr(),
                    ab.as_ptr(),
                    ak.as_ptr(),
                    mb.as_ptr(),
                    mk.as_ptr(),
                    qw_qkv.as_ptr(),
                    so_qkv.as_ptr(),
                    so_qkv_gm.as_ptr(),
                    kv_so_gm.as_ptr(),
                    qw_o.as_ptr(),
                    so_o.as_ptr(),
                    so_o_gm.as_ptr(),
                    qw_gu.as_ptr(),
                    so_gu.as_ptr(),
                    so_gu_gm.as_ptr(),
                    qw_dn.as_ptr(),
                    so_dn.as_ptr(),
                    so_dn_gm.as_ptr(),
                )
            } != 0 {
                bail!("failed uploading DFlash-2 layer {l}");
            }
        }

        if unsafe { ffi::mgx_metal_commit_residency(self.handle) } != 0 {
            bail!("failed re-committing Metal residency set after DFlash-2 load");
        }
        self.has_dflash = true;
        let df_b = unsafe { ffi::mgx_metal_dflash_vram_bytes(self.handle) };
        eprintln!(
            "[mgx-metal] DFlash-2 drafter loaded: {:.2} GB unified memory (single-CB Metal 4.1 NAX + overlapped ctx commit)",
            df_b as f64 / 1e9
        );
        Ok(())
    }

    pub fn has_dflash2(&self) -> bool {
        self.has_dflash
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.spec_committed_block_start = None;
        self.engram_history.clear();
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        img_spans: &[(usize, Arc<EncodedImage>)],
        compute_logits: bool,
        tree_mode: bool,
        tree_depths: Option<&[i32; 16]>,
        tree_masks: Option<&[u16; 16]>,
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let start_pos = self.pos;
        if start_pos + m > self.max_ctx {
            bail!("context overflow: {} + {} > {}", start_pos, m, self.max_ctx);
        }

        if img_spans.is_empty() {
            self.embed.gather_into(tokens, &mut self.emb_stage[..m * h]);
        } else {
            // Safe text gather (synthetic high-bit tags or patch IDs clamp to 0 before override).
            let safe_toks: Vec<u32> = tokens
                .iter()
                .map(|&t| if (t as usize) < self.cfg.vocab_size { t } else { 0 })
                .collect();
            self.embed.gather_into(&safe_toks, &mut self.emb_stage[..m * h]);
            let chunk_end = start_pos + m;
            for (img_start, enc) in img_spans {
                let img_end = img_start + enc.n_tokens;
                let ov_s = start_pos.max(*img_start);
                let ov_e = chunk_end.min(img_end);
                if ov_s < ov_e {
                    let dst_row = ov_s - start_pos;
                    let src_row = ov_s - *img_start;
                    let cnt = ov_e - ov_s;
                    self.emb_stage[dst_row * h..(dst_row + cnt) * h]
                        .copy_from_slice(&enc.embeds_bf16[src_row * h..(src_row + cnt) * h]);
                }
            }
        }
        let lm_m = if m <= 64 { m } else { 1 };
        let mut vals = if compute_logits { vec![0.0f32; lm_m * TOPK_EXCHANGE] } else { Vec::new() };
        let mut ids = if compute_logits { vec![0i32; lm_m * TOPK_EXCHANGE] } else { Vec::new() };
        let capture_taps = self.has_dflash;
        let overlap_dflash = capture_taps && (m == 16 || m == 32 || m == 64);

        // Layer-1 Sparse Engram Graft: prepare causal UTF-8 -> 24-head hash -> FP8->BF16 rows
        if let Some(ref mut eng_rt) = self.engram {
            if self.engram_history.len() > start_pos {
                self.engram_history.truncate(start_pos);
            }
            if eng_rt.alpha > 0.0 {
                let any_valid = eng_rt.reader.fetch_batch_bf16(
                    &self.engram_history,
                    tokens,
                    if tree_mode { tree_masks } else { None },
                    &mut eng_rt.e_stage[..m * ENGRAM_DIM],
                    &mut eng_rt.valid_stage[..m],
                );
                if any_valid {
                    unsafe {
                        ffi::mgx_metal_engram_set_step(
                            self.handle,
                            eng_rt.e_stage.as_ptr(),
                            eng_rt.valid_stage.as_ptr(),
                            m as i32,
                            eng_rt.alpha,
                        );
                    }
                } else {
                    unsafe {
                        ffi::mgx_metal_engram_set_step(
                            self.handle,
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            0.0,
                        );
                    }
                }
            } else {
                unsafe {
                    ffi::mgx_metal_engram_set_step(
                        self.handle,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0.0,
                    );
                }
            }
        }

        let rc = unsafe {
            ffi::mgx_metal_forward(
                self.handle,
                self.emb_stage.as_ptr(),
                m as i32,
                start_pos as i32,
                i32::from(compute_logits),
                i32::from(capture_taps),
                i32::from(overlap_dflash),
                i32::from(tree_mode),
                tree_depths.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                tree_masks.map(|d| d.as_ptr()).unwrap_or(std::ptr::null()),
                if compute_logits { vals.as_mut_ptr() } else { std::ptr::null_mut() },
                if compute_logits { ids.as_mut_ptr() } else { std::ptr::null_mut() },
            )
        };
        if rc != 0 {
            bail!("mgx_metal_forward failed (m={m}, pos={start_pos})");
        }

        if self.engram.is_some() {
            if tree_mode && m == 16 {
                self.last_tree_tokens.copy_from_slice(&tokens[..16]);
            } else {
                self.engram_history.extend_from_slice(tokens);
            }
        }
        self.pos += m;
        self.spec_committed_block_start = if overlap_dflash { Some(start_pos) } else { None };

        if !compute_logits {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(lm_m);
        for t in 0..lm_m {
            let mut row = Vec::with_capacity(TOPK_EXCHANGE);
            for k in 0..TOPK_EXCHANGE {
                row.push((ids[t * TOPK_EXCHANGE + k] as u32, vals[t * TOPK_EXCHANGE + k]));
            }
            results.push(row);
        }
        Ok(results)
    }

    pub fn forward(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = &tokens[off..(off + MAX_CHUNK_M).min(tokens.len())];
            let is_last = off + chunk.len() == tokens.len();
            let chunk_start = self.pos;
            let res = self.forward_chunk_impl(chunk, &[], is_last, false, None, None)?;
            if self.has_dflash && !is_last {
                self.commit_dflash_context(chunk.len(), chunk_start)?;
            }
            if is_last {
                out = res;
            }
            off += chunk.len();
        }
        Ok(out)
    }

    pub fn prefill_with_dflash(&mut self, tokens: &[u32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.prefill_multimodal_with_dflash(tokens, &[])
    }

    pub fn prefill_multimodal_with_dflash(
        &mut self,
        tokens: &[u32],
        img_spans: &[(usize, Arc<EncodedImage>)],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        assert!(!tokens.is_empty());
        let total_end = self.pos + tokens.len();
        let df_keep_from = total_end.saturating_sub(2048);
        let mut out = Vec::new();
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk = &tokens[off..(off + MAX_CHUNK_M).min(tokens.len())];
            let is_last = off + chunk.len() == tokens.len();
            let chunk_start = self.pos;
            let chunk_end = chunk_start + chunk.len();
            let res = self.forward_chunk_impl(chunk, img_spans, is_last, false, None, None)?;
            if self.has_dflash && chunk_end > df_keep_from {
                self.commit_dflash_context(chunk.len(), chunk_start)?;
            }
            if is_last {
                out = res;
            }
            off += chunk.len();
        }
        Ok(out)
    }

    pub fn commit_dflash_context(&mut self, n_tokens: usize, start_pos: usize) -> Result<()> {
        if !self.has_dflash || n_tokens == 0 {
            return Ok(());
        }
        let rc = unsafe { ffi::mgx_metal_dflash_commit_ctx(self.handle, n_tokens as i32, start_pos as i32) };
        if rc != 0 {
            bail!("mgx_metal_dflash_commit_ctx failed");
        }
        Ok(())
    }

    pub fn commit_verified_dflash(&mut self, block_start: usize, n_commit: usize) -> Result<()> {
        self.pos = block_start + n_commit;
        if self.engram_history.len() > self.pos {
            self.engram_history.truncate(self.pos);
        }
        if self.spec_committed_block_start == Some(block_start) {
            self.spec_committed_block_start = None;
            return Ok(());
        }
        self.spec_committed_block_start = None;
        self.commit_dflash_context(n_commit, block_start)
    }

    pub fn commit_verified_tree_dflash(&mut self, block_start: usize, accepted_path: &[usize]) -> Result<()> {
        let path_len = accepted_path.len();
        assert!(path_len >= 1 && path_len <= 16 && accepted_path[0] == 0);
        let contiguous = accepted_path.iter().enumerate().all(|(i, &node)| node == i);
        if self.engram.is_some() {
            self.engram_history.truncate(block_start);
            for &node in accepted_path {
                self.engram_history.push(self.last_tree_tokens[node]);
            }
        }
        self.pos = block_start + path_len;
        let was_spec = self.spec_committed_block_start == Some(block_start);
        self.spec_committed_block_start = None;
        if contiguous {
            if !was_spec {
                self.commit_dflash_context(path_len, block_start)?;
            }
            return Ok(());
        }
        let mut path_i32 = [0i32; 16];
        for (i, &node) in accepted_path.iter().enumerate() {
            path_i32[i] = node as i32;
        }
        let rc = unsafe {
            ffi::mgx_metal_compact_tree(self.handle, block_start as i32, path_i32.as_ptr(), path_len as i32)
        };
        if rc != 0 {
            bail!("mgx_metal_compact_tree failed");
        }
        self.commit_dflash_context(path_len, block_start)
    }

    pub fn forward_tree16(
        &mut self,
        tokens: &[u32; 16],
        depths: &[i32; 16],
        masks: &[u16; 16],
    ) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, &[], true, true, Some(depths), Some(masks))
    }

    pub fn forward_linear32(&mut self, tokens: &[u32; 32]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, &[], true, false, None, None)
    }

    pub fn forward_linear64(&mut self, tokens: &[u32; 64]) -> Result<Vec<Vec<(u32, f32)>>> {
        self.forward_chunk_impl(tokens, &[], true, false, None, None)
    }

    pub fn draft_block(
        &mut self,
        anchor_id: u32,
        temperature: f32,
        uniforms: &[f32; DFLASH_NUM_SLOTS],
    ) -> Result<DraftBlockResult> {
        if !self.has_dflash {
            bail!("DFlash-2 drafter not attached");
        }
        let h = self.cfg.hidden_size;
        self.embed.gather_into(&[anchor_id], &mut self.emb_stage[..h]);
        let mut raw_cids = [0i32; DFLASH_NUM_SLOTS * DFLASH_TOP_K];
        let mut raw_scores = [0.0f32; DFLASH_NUM_SLOTS * DFLASH_TOP_K * DFLASH_TOP_K];
        let rc = unsafe {
            ffi::mgx_metal_dflash_draft(
                self.handle,
                self.emb_stage.as_ptr(),
                anchor_id as i32,
                self.pos as i32,
                raw_cids.as_mut_ptr(),
                raw_scores.as_mut_ptr(),
            )
        };
        if rc != 0 {
            bail!("mgx_metal_dflash_draft failed");
        }

        let mut cand_ids = [[0u32; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        let mut scores = [[[0.0f32; DFLASH_TOP_K]; DFLASH_TOP_K]; DFLASH_NUM_SLOTS];
        for e in 0..DFLASH_NUM_SLOTS {
            for c in 0..DFLASH_TOP_K {
                cand_ids[e][c] = raw_cids[e * DFLASH_TOP_K + c] as u32;
            }
            for p in 0..DFLASH_TOP_K {
                for c in 0..DFLASH_TOP_K {
                    scores[e][p][c] = raw_scores[(e * DFLASH_TOP_K + p) * DFLASH_TOP_K + c];
                }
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

    pub fn debug_last_h8(&self, m: usize) -> Result<Vec<f32>> {
        let mut out = [0.0f32; 8];
        unsafe { ffi::mgx_metal_debug_last_h8(self.handle, m as i32, out.as_mut_ptr()) };
        Ok(out.to_vec())
    }

    pub fn profile_breakdown(&mut self, m: usize) -> Result<Vec<(String, f32)>> {
        let h = self.cfg.hidden_size;
        let tokens = vec![1000u32; m];
        self.embed.gather_into(&tokens, &mut self.emb_stage[..m * h]);
        let mut ms = [0.0f32; 12];
        let rc = unsafe {
            ffi::mgx_metal_profile(
                self.handle,
                self.emb_stage.as_ptr(),
                m as i32,
                self.pos as i32,
                ms.as_mut_ptr(),
            )
        };
        if rc != 0 {
            bail!("mgx_metal_profile failed");
        }
        let names = [
            "emb_norm_in0", "qkvg", "qk_rope", "attn", "o_proj",
            "post_attn_norm", "mlp_gu", "swiglu", "mlp_dn", "post_ffn_norm",
            "lm_head_topk", "TOTAL",
        ];
        Ok(names.iter().zip(ms.iter()).map(|(&k, &v)| (k.to_string(), v)).collect())
    }
}
