use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<String>,
    pub layer_rope_theta: Vec<f64>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_post_eps")]
    pub post_norm_eps: f32,
    #[serde(default = "default_qk_scale")]
    pub qk_scale_factor: f32,
    #[serde(default = "default_out_mult")]
    pub output_multiplier: f32,
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    #[serde(default = "default_bos")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos")]
    pub eos_token_id: u32,
    #[serde(default = "default_pad")]
    pub pad_token_id: u32,
}

fn default_rms_eps() -> f32 { 1e-5 }
fn default_post_eps() -> f32 { 1e-8 }
fn default_qk_scale() -> f32 { 3.87 }
fn default_out_mult() -> f32 { 0.19611613513818404 }
fn default_softcap() -> f32 { 20.0 }
fn default_bos() -> u32 { 200000 }
fn default_eos() -> u32 { 200001 }
fn default_pad() -> u32 { 200018 }

impl MuseGlimmerConfig {
    /// Exact attention softmax scale: `qk_scale_factor / sqrt(head_dim)`.
    /// Verified from `sglang/srt/configs/muse_glimmer.py`:
    /// `qk_scale = text["qk_scale_factor"] * sqrt(head_dim)`, then `scaling = qk_scale / head_dim`.
    #[inline]
    pub fn attn_scale(&self) -> f32 {
        self.qk_scale_factor / (self.head_dim as f32).sqrt()
    }

    #[inline]
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types[layer] == "sliding_attention"
    }

    #[inline]
    pub fn is_global(&self, layer: usize) -> bool {
        !self.is_sliding(layer)
    }

    #[inline]
    pub fn rope_theta(&self, layer: usize) -> f32 {
        self.layer_rope_theta[layer] as f32
    }

    #[inline]
    pub fn use_rope(&self, layer: usize) -> bool {
        self.layer_rope_theta[layer] > 0.0
    }

    pub fn num_global_layers(&self) -> usize {
        (0..self.num_hidden_layers).filter(|&l| self.is_global(l)).count()
    }

    pub fn num_sliding_layers(&self) -> usize {
        (0..self.num_hidden_layers).filter(|&l| self.is_sliding(l)).count()
    }

    /// Global layer ordinal (0..13) or None if sliding.
    pub fn global_idx(&self, layer: usize) -> Option<usize> {
        if !self.is_global(layer) {
            return None;
        }
        Some((0..layer).filter(|&l| self.is_global(l)).count())
    }

    /// Sliding layer ordinal (0..39) or None if global.
    pub fn sliding_idx(&self, layer: usize) -> Option<usize> {
        if !self.is_sliding(layer) {
            return None;
        }
        Some((0..layer).filter(|&l| self.is_sliding(l)).count())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    #[serde(default = "default_conv_k")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_g")]
    pub conv_group_size: usize,
    #[serde(default = "default_sel_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_sel_topk")]
    pub selector_top_k: usize,
}

fn default_conv_k() -> usize { 2 }
fn default_conv_g() -> usize { 16 }
fn default_sel_rank() -> usize { 256 }
fn default_sel_topk() -> usize { 16 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub is_causal: bool,
    #[serde(default = "default_swa")]
    pub sliding_window: usize,
    pub dflash_config: DFlash2InnerConfig,
}

fn default_swa() -> usize { 2048 }
