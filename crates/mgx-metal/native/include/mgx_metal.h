#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MgxMetalHandle MgxMetalHandle;

typedef struct {
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_hidden_layers;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t sliding_window;
    int32_t max_ctx;
    int32_t swa_ring_cap;
    float   rms_norm_eps;
    float   post_norm_eps;
    float   output_multiplier;
    float   final_logit_softcapping;
    float   attn_scale;
    const uint8_t* is_sliding;   // [num_hidden_layers]
    const float*   rope_theta;   // [num_hidden_layers]
} MgxTargetDesc;

typedef struct {
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_hidden_layers;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t sliding_window;
    int32_t swa_ring_cap;
    float   rms_norm_eps;
    float   attn_scale;
} MgxDFlashDesc;

// Initialize Metal 4.1 device, compile/cache PSOs, allocate target scratch & BF16 KV cache.
MgxMetalHandle* mgx_metal_create(
    const char* shader_src,
    const char* cache_dir,
    const MgxTargetDesc* desc,
    char* gpu_name_out,
    size_t gpu_name_cap
);

void mgx_metal_destroy(MgxMetalHandle* h);

// Upload target layer weights (0..L-1)
int mgx_metal_set_layer_norms(
    MgxMetalHandle* h,
    int32_t layer,
    const float* input_norm,
    const float* post_attn_norm,
    const float* pre_ffn_norm,
    const float* post_ffn_norm
);

// kind: 0=qkvg, 1=o_proj, 2=mlp_gu, 3=mlp_dn
int mgx_metal_set_layer_fq4(
    MgxMetalHandle* h,
    int32_t layer,
    int32_t kind,
    const uint32_t* qw,
    const uint32_t* sc_off,
    const uint32_t* sc_off_gm,
    int32_t n,
    int32_t k
);

int mgx_metal_set_final_weights(
    MgxMetalHandle* h,
    const float* final_norm,
    const uint32_t* lm_qw,
    const uint32_t* lm_so,
    const uint32_t* lm_so_gm,
    int32_t vocab_size,
    int32_t hidden_size
);

// Finalize MTLResidencySet + start 750 ms keepalive after all target (or DFlash) weights uploaded.
int mgx_metal_commit_residency(MgxMetalHandle* h);

uint64_t mgx_metal_vram_bytes(const MgxMetalHandle* h);
uint64_t mgx_metal_kv_bytes(const MgxMetalHandle* h);

// Target forward pass for `m` tokens (1..512) starting at `start_pos`.
// `emb_bf16`: [m * H] u16 token embeddings.
// If `tree_mode != 0` (m == 16): `tree_depths[16]` and `tree_masks[16]` must be non-null.
// If `compute_logits != 0`: writes `lm_m * 64` (val, id) pairs into `out_val`/`out_id`,
// where `lm_m = (m <= 64) ? m : 1`.
// If `overlap_dflash != 0` (m == 16 || m == 32 || m == 64): overlaps DFlash-2 context commit
// inside the SAME concurrent Metal 4.1 command buffer right after layer 49 tap capture!
int mgx_metal_forward(
    MgxMetalHandle* h,
    const uint16_t* emb_bf16,
    int32_t m,
    int32_t start_pos,
    int32_t compute_logits,
    int32_t capture_taps,
    int32_t overlap_dflash,
    int32_t tree_mode,
    const int32_t* tree_depths,
    const uint16_t* tree_masks,
    float* out_val,
    int32_t* out_id
);

// Compact target KV cache + tap_buf in-place for a non-contiguous Verify-16 tree accepted path.
int mgx_metal_compact_tree(
    MgxMetalHandle* h,
    int32_t block_start,
    const int32_t* path_nodes,
    int32_t path_len
);

// Debug: read last token's first 8 BF16 hidden values (converted to f32).
int mgx_metal_debug_last_h8(MgxMetalHandle* h, int32_t m, float out8[8]);

// Per-stage GPU timing breakdown over all 52 layers + lm_head (using GPUStartTime/GPUEndTime).
int mgx_metal_profile(
    MgxMetalHandle* h,
    const uint16_t* emb_bf16,
    int32_t m,
    int32_t start_pos,
    float out_ms[12]
);

// ---- DFlash-2 Block-16 Speculative Drafter ----
int mgx_metal_dflash_init(
    MgxMetalHandle* h,
    const MgxDFlashDesc* desc,
    const uint32_t* fc_qw,
    const uint32_t* fc_so,
    const uint32_t* fc_so_gm,
    const float* hidden_norm,
    const float* final_norm,
    const uint16_t* sel_hproj_bf16, // [256, H]
    const uint16_t* sel_pred_bf16,  // [V, 256]
    const uint16_t* sel_succ_bf16,  // [V, 256]
    const uint16_t* mask_emb_bf16   // [H]
);

int mgx_metal_dflash_set_layer(
    MgxMetalHandle* h,
    int32_t layer,
    const float* in_norm,
    const float* post_norm,
    const float* q_norm,
    const float* k_norm,
    const uint16_t* attn_base_bf16,  // [2, 2, H]
    const uint16_t* attn_kproj_bf16, // [1664, H]
    const uint16_t* mlp_base_bf16,   // [2, 2, H]
    const uint16_t* mlp_kproj_bf16,  // [1664, H]
    const uint32_t* qkv_qw,
    const uint32_t* qkv_so,
    const uint32_t* qkv_so_gm,
    const uint32_t* kv_so_gm,        // [H/256, 2*KV] for context commit
    const uint32_t* o_qw,
    const uint32_t* o_so,
    const uint32_t* o_so_gm,
    const uint32_t* gu_qw,
    const uint32_t* gu_so,
    const uint32_t* gu_so_gm,
    const uint32_t* dn_qw,
    const uint32_t* dn_so,
    const uint32_t* dn_so_gm
);

uint64_t mgx_metal_dflash_vram_bytes(const MgxMetalHandle* h);

// Commit `n_tokens` from target `tap_buf` into DFlash-2's 5-layer SWA-2048 KV ring starting at `start_pos`.
int mgx_metal_dflash_commit_ctx(
    MgxMetalHandle* h,
    int32_t n_tokens,
    int32_t start_pos
);

// Run 5-layer DFlash-2 draft block in ONE single Metal command buffer:
// outputs `cand_ids[15 * 16]` and `scores[15 * 16 * 16]` for CPU <3 us Markov walk or ZE/MZE tree!
int mgx_metal_dflash_draft(
    MgxMetalHandle* h,
    const uint16_t* anchor_emb_bf16, // [H]
    int32_t anchor_id,
    int32_t ctx_len,
    int32_t* out_cand_ids,           // [15 * 16]
    float* out_scores                // [15 * 16 * 16]
);

// ---- 50-Layer BF16 ViT-G/14 Vision Tower (Metal 4.1 NAX) ----
typedef struct {
    int32_t hidden_size;           // 1536
    int32_t intermediate_size;     // 8960
    int32_t num_hidden_layers;     // 50
    int32_t num_attention_heads;   // 16
    int32_t head_dim;              // 96
    int32_t out_hidden_size;       // 6144
    int32_t projector_hidden_size; // 4096
    int32_t text_hidden_size;      // 6656
    float   layer_norm_eps;        // 1e-5
    float   text_rms_norm_eps;     // 1e-5
    const uint8_t* is_full_attn;   // [num_hidden_layers]
} MgxVisionDesc;

typedef struct {
    uint32_t q_start;
    uint32_t seg_start;
    uint32_t seg_end;
    uint32_t pad;
} MgxVisAttnTile;

int mgx_metal_vision_init(
    MgxMetalHandle* h,
    const MgxVisionDesc* desc,
    const uint16_t* patch_img_bf16,   // [1536, 608]
    const uint16_t* pos_embed_bf16,   // [1024, 1536]
    const float*    ln_pre_w,         // [1536]
    const float*    ln_pre_b,         // [1536]
    const float*    ln_post_w,        // [1536]
    const float*    ln_post_b,        // [1536]
    const uint16_t* adapter_fc1_bf16, // [4096, 6144]
    const uint16_t* adapter_fc2_bf16, // [4096, 4096]
    const uint16_t* proj_bf16         // [6656, 4096]
);

int mgx_metal_vision_set_layer(
    MgxMetalHandle* h,
    int32_t layer,
    const float*    norm1_w,
    const float*    norm1_b,
    const uint16_t* qkv_bf16,  // [4608, 1536]
    const float*    qkv_b,     // [4608]
    const uint16_t* proj_bf16, // [1536, 1536]
    const float*    proj_b,    // [1536]
    const float*    norm2_w,
    const float*    norm2_b,
    const uint16_t* fc1_bf16,  // [8960, 1536]
    const float*    fc1_b,     // [8960]
    const uint16_t* fc2_bf16,  // [1536, 8960]
    const float*    fc2_b      // [1536]
);

uint64_t mgx_metal_vision_vram_bytes(const MgxMetalHandle* h);

// Encode one image in ONE single Metal command buffer:
// `patches_bf16`: [N_pad * 608] BF16, writes `out_embeds_bf16`: [N_tok * 6656] BF16.
int mgx_metal_vision_encode(
    MgxMetalHandle* h,
    const uint16_t*       patches_bf16,
    int32_t               grid_h,
    int32_t               grid_w,
    const int32_t*        interp_idx,  // [N * 4]
    const float*          interp_wt,   // [N * 4]
    const int32_t*        win_idx,     // [N]
    const int32_t*        rev_idx,     // [N]
    const float*          cos_sin,     // [N * 192]
    const MgxVisAttnTile* win_tiles,
    int32_t               n_win_tiles,
    const MgxVisAttnTile* full_tiles,
    int32_t               n_full_tiles,
    uint16_t*             out_embeds_bf16,
    double*               out_ms
);

// ---- Layer-1 Sparse Engram Graft (DeepSeek-V4.1 Layer-1 memory adapter) ----
int mgx_metal_engram_init(
    MgxMetalHandle* h,
    int32_t         d_engram,
    int32_t         d_model,
    float           eps,
    float           tau,
    float           gamma,
    float           gate_bias,
    const float*    norm_e,
    const float*    norm_h,
    const float*    norm_k,
    const uint16_t* w_key_bf16,
    const uint16_t* w_val_bf16
);

int mgx_metal_engram_set_step(
    MgxMetalHandle* h,
    const uint16_t* e_bf16,
    const uint8_t*  valid,
    int32_t         m,
    float           alpha
);

uint64_t mgx_metal_engram_vram_bytes(const MgxMetalHandle* h);

// ---- Runtime Orthogonal Control Vector Projection (h -= scale * (h . v_l) * v_l) ----
int mgx_metal_cvec_init(
    MgxMetalHandle* h,
    const float*    dirs_f32,   // [n_layers * hidden_size] unit-normalized directions
    const uint8_t*  layer_mask, // [n_layers] 1 if active for layer l, 0 otherwise
    int32_t         n_layers,
    int32_t         hidden_size,
    float           scale
);

void mgx_metal_cvec_set_scale(MgxMetalHandle* h, float scale);

#ifdef __cplusplus
}
#endif
