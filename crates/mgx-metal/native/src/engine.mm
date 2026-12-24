#include "mgx_metal.h"
#include "metal_ctx.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace mgx {

static constexpr int MAX_CHUNK_M     = 512;
static constexpr int MAX_ATTN_SPLITS = 32;
static constexpr int MAX_SPLIT_K     = 8;
static constexpr int TOPK_EXCHANGE   = 64;
static constexpr int LM_HEAD_CTAS    = 320; // 4.0 TGs/core on 80-core M5 Ultra -> hides DRAM latency!
static constexpr int DFLASH_BLK      = 16;
static constexpr int DFLASH_SLOTS    = 15;
static constexpr int DFLASH_TOPK     = 16;
static constexpr int DFLASH_SPLITS   = 4;
static constexpr int DFLASH_TAPS[5]  = {1, 13, 25, 37, 49};

// Shader constant structs (exact byte layout match to 00..03 .metal!)
struct NormParams {
    uint32_t H;
    uint32_t M;
    float    eps0;
    float    eps1;
    uint32_t has_next_norm;
    uint32_t norm_last_only;
    float    cvec_scale;
};

struct SwiGluParams {
    uint32_t I_half;
};

struct TapParams {
    uint32_t H;
    uint32_t tap_idx;
};

struct CompactParams {
    uint32_t H;
    uint32_t path_len;
    uint32_t block_start;
    uint32_t n_kv;
    uint32_t ring_cap;
    uint32_t is_sliding;
};

struct Fq4GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float    out_mult;
    float    softcap;
    uint32_t top_k;
    uint32_t n_cands;
    uint32_t split_k;
};

struct AttnParams {
    uint32_t M;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t ring_cap;
    uint32_t swa;
    uint32_t is_sliding;
    uint32_t tree_mode;
    uint32_t n_splits;
    float    rope_theta;
    float    eps;
    float    scale;
};

struct DFlashParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t H;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t pos;
    uint32_t ring_cap;
    uint32_t swa;
    uint32_t n_splits;
    uint32_t flag;
    float    eps;
    float    rope_theta;
    float    scale;
};

struct Fq4Buf {
    id<MTLBuffer> qw        = nil;
    id<MTLBuffer> sc_off    = nil;
    id<MTLBuffer> sc_off_gm = nil;
    int32_t       n         = 0;
    int32_t       k         = 0;
};

struct LayerBufs {
    id<MTLBuffer> input_norm     = nil;
    id<MTLBuffer> post_attn_norm = nil;
    id<MTLBuffer> pre_ffn_norm   = nil;
    id<MTLBuffer> post_ffn_norm  = nil;
    Fq4Buf        qkvg;
    Fq4Buf        o_proj;
    Fq4Buf        mlp_gu;
    Fq4Buf        mlp_dn;
};

struct DFlashLayerBufs {
    id<MTLBuffer> in_norm      = nil;
    id<MTLBuffer> post_norm    = nil;
    id<MTLBuffer> q_norm       = nil;
    id<MTLBuffer> k_norm       = nil;
    id<MTLBuffer> attn_base    = nil;
    id<MTLBuffer> attn_kproj   = nil;
    id<MTLBuffer> mlp_base     = nil;
    id<MTLBuffer> mlp_kproj    = nil;
    Fq4Buf        qkv_proj;
    id<MTLBuffer> kv_sc_off_gm = nil;
    Fq4Buf        o_proj;
    Fq4Buf        mlp_gu;
    Fq4Buf        mlp_dn;
    id<MTLBuffer> k_ring       = nil;
    id<MTLBuffer> v_ring       = nil;
};

struct DFlashState {
    bool          ready = false;
    MgxDFlashDesc desc{};
    uint64_t      vram_bytes = 0;

    Fq4Buf        fc;
    id<MTLBuffer> hidden_norm = nil;
    id<MTLBuffer> final_norm  = nil;
    id<MTLBuffer> sel_hproj   = nil;
    id<MTLBuffer> sel_pred    = nil;
    id<MTLBuffer> sel_succ    = nil;
    id<MTLBuffer> mask_emb    = nil;
    id<MTLBuffer> anchor_emb  = nil; // shared [H] bf16

    std::vector<DFlashLayerBufs> layers;

    // Context commit scratch (sized for MAX_CHUNK_M = 512)
    id<MTLBuffer> ctx_gsum   = nil; // [512, 5*H/256] f32
    id<MTLBuffer> ctx_h      = nil; // [512, H] bf16
    id<MTLBuffer> ctx_h_norm = nil; // [512, H] bf16
    id<MTLBuffer> ctx_h_gsum = nil; // [512, H/256] f32
    id<MTLBuffer> ctx_kv     = nil; // [512, 2*KV] bf16

    // Draft block scratch (16 tokens)
    id<MTLBuffer> res        = nil; // [16, H] bf16
    id<MTLBuffer> x_norm     = nil; // [16, H] bf16
    id<MTLBuffer> x_act      = nil; // [16, max_k] bf16
    id<MTLBuffer> x_gsum     = nil; // [16, max_k/256] f32
    id<MTLBuffer> conv_coeff = nil; // [16, 1664] f32
    id<MTLBuffer> qkv_blk    = nil; // [16, q + 2*kv] bf16
    id<MTLBuffer> q_rot      = nil; // [16, 32, 128] bf16
    id<MTLBuffer> k_blk      = nil; // [16, 8, 128] bf16
    id<MTLBuffer> v_blk      = nil; // [16, 8, 128] bf16
    id<MTLBuffer> part_o     = nil; // [16, 32, 4, 128] f32
    id<MTLBuffer> part_ml    = nil; // [16, 32, 4, 2] f32
    id<MTLBuffer> sub_out    = nil; // [16, H] bf16
    id<MTLBuffer> mlp_gu_out = nil; // [16, 2*I] bf16
    id<MTLBuffer> tk_part_v  = nil; // [15, 320*4] f32
    id<MTLBuffer> tk_part_i  = nil; // [15, 320*4] i32
    id<MTLBuffer> cand_v     = nil; // shared [15, 16] f32
    id<MTLBuffer> cand_i     = nil; // shared [15, 16] i32
    id<MTLBuffer> proj_h     = nil; // [15, 256] f32
    id<MTLBuffer> scores     = nil; // shared [15, 16, 16] f32
};

struct VisionLayerBufs {
    id<MTLBuffer> norm1_w = nil; // [1536] f32
    id<MTLBuffer> norm1_b = nil; // [1536] f32
    id<MTLBuffer> qkv_w   = nil; // [4608, 1536] bf16
    id<MTLBuffer> qkv_b   = nil; // [4608] f32
    id<MTLBuffer> proj_w  = nil; // [1536, 1536] bf16
    id<MTLBuffer> proj_b  = nil; // [1536] f32
    id<MTLBuffer> norm2_w = nil; // [1536] f32
    id<MTLBuffer> norm2_b = nil; // [1536] f32
    id<MTLBuffer> fc1_w   = nil; // [8960, 1536] bf16
    id<MTLBuffer> fc1_b   = nil; // [8960] f32
    id<MTLBuffer> fc2_w   = nil; // [1536, 8960] bf16
    id<MTLBuffer> fc2_b   = nil; // [1536] f32
};

struct VisionState {
    bool          ready = false;
    MgxVisionDesc desc{};
    std::vector<uint8_t> is_full_attn;
    uint64_t      vram_bytes = 0;

    id<MTLBuffer> patch_img_w = nil; // [1536, 608] bf16
    id<MTLBuffer> pos_embed   = nil; // [1024, 1536] bf16
    id<MTLBuffer> ln_pre_w    = nil; // [1536] f32
    id<MTLBuffer> ln_pre_b    = nil; // [1536] f32
    id<MTLBuffer> ln_post_w   = nil; // [1536] f32
    id<MTLBuffer> ln_post_b   = nil; // [1536] f32
    id<MTLBuffer> ad_fc1_w    = nil; // [4096, 6144] bf16
    id<MTLBuffer> ad_fc2_w    = nil; // [4096, 4096] bf16
    id<MTLBuffer> proj_w      = nil; // [6656, 4096] bf16
    id<MTLBuffer> dummy_buf   = nil; // 64 bytes dummy for unused epilogue bindings
    std::vector<VisionLayerBufs> layers;

    // Reusable dynamic scratch (grown on demand, zero-filled on growth)
    uint32_t cap_n_pad   = 0;
    uint32_t cap_tok_pad = 0;
    uint32_t cap_tiles   = 0;
    id<MTLBuffer> patches_in  = nil; // shared [cap_n_pad, 608] bf16
    id<MTLBuffer> interp_idx  = nil; // shared [cap_n_pad * 4] i32
    id<MTLBuffer> interp_wt   = nil; // shared [cap_n_pad * 4] f32
    id<MTLBuffer> win_idx     = nil; // shared [cap_n_pad] i32
    id<MTLBuffer> rev_idx     = nil; // shared [cap_n_pad] i32
    id<MTLBuffer> cos_sin     = nil; // shared [cap_n_pad * 192] f32
    id<MTLBuffer> win_tiles   = nil; // shared [cap_tiles] MgxVisAttnTile
    id<MTLBuffer> full_tiles  = nil; // shared [cap_tiles] MgxVisAttnTile
    id<MTLBuffer> patch_out   = nil; // [cap_n_pad, 1536] bf16
    id<MTLBuffer> x           = nil; // [cap_n_pad, 1536] bf16
    id<MTLBuffer> x_norm      = nil; // [cap_n_pad, 1536] bf16
    id<MTLBuffer> qkv         = nil; // [cap_n_pad, 4608] bf16
    id<MTLBuffer> q_h         = nil; // [16, cap_n_pad, 96] bf16
    id<MTLBuffer> k_h         = nil; // [16, cap_n_pad, 96] bf16
    id<MTLBuffer> v_h         = nil; // [16, cap_n_pad, 96] bf16
    id<MTLBuffer> attn_out    = nil; // [cap_n_pad, 1536] bf16
    id<MTLBuffer> ff_mid      = nil; // [cap_n_pad, 8960] bf16
    id<MTLBuffer> shuffle_out = nil; // [cap_tok_pad, 6144] bf16
    id<MTLBuffer> ad_h1       = nil; // [cap_tok_pad, 4096] bf16
    id<MTLBuffer> ad_h2       = nil; // [cap_tok_pad, 4096] bf16
    id<MTLBuffer> emb_out     = nil; // shared [cap_tok_pad, 6656] bf16
};

struct VisGemmParams { uint32_t M, N, K, epilogue; };
struct VisPreParams  { uint32_t N, D; float eps; uint32_t pad; };
struct VisRopeParams { uint32_t N, N_pad, n_heads, hd; };
struct VisAttnParams { uint32_t N_pad, n_heads; float scale; uint32_t n_tiles; };
struct VisShuffleParams { uint32_t grid_h, grid_w, D; float eps; };

struct EngramParams {
    uint32_t M;
    uint32_t H;
    uint32_t D_eng;
    float    eps_eng;
    float    eps_pre;
    float    tau;
    float    gate_bias;
    float    alpha_gamma;
};

struct EngramState {
    bool     ready       = false;
    bool     step_active = false;
    uint32_t d_engram    = 6144;
    uint32_t d_model     = 6656;
    float    eps         = 1e-5f;
    float    tau         = 0.40f;
    float    gamma       = 0.40613f;
    float    gate_bias   = 0.03641f;
    float    step_alpha  = 1.0f;
    uint64_t vram_bytes  = 0;

    id<MTLBuffer> norm_e   = nil; // [6144] f32
    id<MTLBuffer> norm_h   = nil; // [6656] f32
    id<MTLBuffer> norm_k   = nil; // [6656] f32
    id<MTLBuffer> w_key    = nil; // [6656, 6144] bf16
    id<MTLBuffer> w_val    = nil; // [6656, 6144] bf16

    id<MTLBuffer> e_raw    = nil; // shared [576, 6144] bf16
    id<MTLBuffer> valid    = nil; // shared [576] u8
    id<MTLBuffer> e_norm   = nil; // private [576, 6144] bf16
    id<MTLBuffer> k_buf    = nil; // private [576, 6656] bf16
    id<MTLBuffer> v_buf    = nil; // private [576, 6656] bf16
};

struct CvecState {
    bool                 ready = false;
    float                scale = 0.0f;
    uint32_t             n_layers = 0;
    uint32_t             hidden_size = 0;
    std::vector<uint8_t> mask;
    id<MTLBuffer>        dirs = nil; // [n_layers * H] f32
};

struct Engine {
    MetalCtx      mtl;
    MgxTargetDesc desc{};
    std::vector<uint8_t> is_sliding;
    std::vector<float>   rope_theta;

    uint64_t weight_bytes = 0;
    uint64_t kv_bytes     = 0;

    std::vector<LayerBufs> layers;
    id<MTLBuffer>          final_norm = nil;
    Fq4Buf                 lm_head;

    // Native BF16 KV cache (39 SWA-2048 ring + 13 Global-NoPE linear!)
    std::vector<id<MTLBuffer>> swa_k, swa_v;
    std::vector<id<MTLBuffer>> glob_k, glob_v;
    std::vector<int32_t>       layer_kv_idx;

    // Scratch buffers (StorageModePrivate RW, default hazard tracking)
    id<MTLBuffer> h_res       = nil; // shared [512, H] bf16 (zero-copy upload + debug read!)
    id<MTLBuffer> x_norm      = nil; // [512, max_k] bf16
    id<MTLBuffer> x_gsum      = nil; // [512, max_k/256] f32
    id<MTLBuffer> qkvg        = nil; // [512, 2*Q + 2*KV] bf16
    id<MTLBuffer> q_rot       = nil; // [512, Q] bf16
    id<MTLBuffer> part_o      = nil; // [512, 32, 128] f32 (indexed by (m*n_q+h)*n_splits+sp, M*n_splits<=512)
    id<MTLBuffer> part_ml     = nil; // [512, 32, 2] f32
    id<MTLBuffer> sk_part     = nil; // [MAX_SPLIT_K, 32, 8960] f32 (Split-K NAX scratch)
    id<MTLBuffer> mlp_gu      = nil; // [512, 2*I] bf16
    id<MTLBuffer> sub_out     = nil; // [512, H] bf16
    id<MTLBuffer> tk_part_v   = nil; // [64, 320*4] f32
    id<MTLBuffer> tk_part_i   = nil; // [64, 320*4] i32
    id<MTLBuffer> tk_val      = nil; // shared [64, 64] f32
    id<MTLBuffer> tk_id       = nil; // shared [64, 64] i32
    id<MTLBuffer> tree_depths = nil; // shared [16] i32
    id<MTLBuffer> tree_masks  = nil; // shared [16] u16
    id<MTLBuffer> tree_path   = nil; // shared [16] i32
    id<MTLBuffer> tap_buf     = nil; // [512, 5*H] bf16

    DFlashState df;
    VisionState vis;
    EngramState engram;
    CvecState   cvec;

    inline void encode_engram_l1_graft(
        __unsafe_unretained id<MTLComputeCommandEncoder> enc,
        uint32_t m
    ) const {
        const uint32_t H = engram.d_model;
        const uint32_t D = engram.d_engram;
        EngramParams ep{
            m, H, D, engram.eps, desc.rms_norm_eps,
            engram.tau, engram.gate_bias, engram.step_alpha * engram.gamma
        };

        // 1. e_norm = rms_norm(e_raw, norm_e) (dispatches m_pad TGs when m > 4 to zero-fill NAX tail!)
        const uint32_t m_norm = (m > 4u) ? ((m + 63u) & ~63u) : m;
        mtl.set_pso(enc, PSO_ENGRAM_NORM_BF16);
        mtl.set_buf(enc, engram.e_raw, 0, 0);
        mtl.set_buf(enc, engram.norm_e, 0, 1);
        mtl.set_buf(enc, engram.e_norm, 0, 2);
        mtl.set_bytes(enc, &ep, sizeof(ep), 3);
        mtl.disp_tg(enc, MTLSizeMake(m_norm, 1, 1), MTLSizeMake(256, 1, 1));
        mtl.barrier(enc);

        // 2. Concurrent k = e_norm @ W_key^T AND v = e_norm @ W_val^T!
        if (m <= 4u) {
            const uint32_t gx = (H + 7u) / 8u;
            mtl.set_pso(enc, PSO_ENGRAM_BF16_GEMV);
            mtl.set_buf(enc, engram.e_norm, 0, 0);
            mtl.set_buf(enc, engram.w_key, 0, 1);
            mtl.set_buf(enc, engram.k_buf, 0, 2);
            mtl.set_bytes(enc, &ep, sizeof(ep), 3);
            mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));

            mtl.set_buf(enc, engram.w_val, 0, 1);
            mtl.set_buf(enc, engram.v_buf, 0, 2);
            mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            const uint32_t gx = (H + 63u) / 64u;
            const uint32_t gy = (m + 63u) / 64u;
            mtl.set_pso(enc, PSO_ENGRAM_BF16_GEMM_NAX);
            mtl.set_buf(enc, engram.e_norm, 0, 0);
            mtl.set_buf(enc, engram.w_key, 0, 1);
            mtl.set_buf(enc, engram.k_buf, 0, 2);
            mtl.set_bytes(enc, &ep, sizeof(ep), 3);
            mtl.disp_tg(enc, MTLSizeMake(gx, gy, 1), MTLSizeMake(128, 1, 1));

            mtl.set_buf(enc, engram.w_val, 0, 1);
            mtl.set_buf(enc, engram.v_buf, 0, 2);
            mtl.disp_tg(enc, MTLSizeMake(gx, gy, 1), MTLSizeMake(128, 1, 1));
        }
        mtl.barrier(enc);

        // 3. Fused sparse gate + residual add into h_res + Layer-1 input_norm -> x_norm + x_gsum!
        mtl.set_pso(enc, PSO_ENGRAM_GATE_ADD_PRENORM_GSUM);
        mtl.set_buf(enc, h_res, 0, 0);
        mtl.set_buf(enc, engram.k_buf, 0, 1);
        mtl.set_buf(enc, engram.v_buf, 0, 2);
        mtl.set_buf(enc, engram.valid, 0, 3);
        mtl.set_buf(enc, engram.norm_h, 0, 4);
        mtl.set_buf(enc, engram.norm_k, 0, 5);
        mtl.set_buf(enc, layers[1].input_norm, 0, 6);
        mtl.set_buf(enc, x_norm, 0, 7);
        mtl.set_buf(enc, x_gsum, 0, 8);
        mtl.set_bytes(enc, &ep, sizeof(ep), 9);
        mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
    }

    inline void encode_fq4_linear(
        __unsafe_unretained id<MTLComputeCommandEncoder> enc,
        const Fq4Buf& mat,
        __unsafe_unretained id<MTLBuffer> x_buf, NSUInteger x_off,
        __unsafe_unretained id<MTLBuffer> gsum_buf, NSUInteger gsum_off,
        __unsafe_unretained id<MTLBuffer> out_buf, NSUInteger out_off,
        uint32_t m,
        NSUInteger qw_off = 0,
        NSUInteger so_off = 0,
        __unsafe_unretained id<MTLBuffer> override_so_gm = nil,
        int32_t override_n = 0,
        bool allow_sk = false
    ) const {
        const uint32_t N = override_n > 0 ? uint32_t(override_n) : uint32_t(mat.n);
        const uint32_t K = uint32_t(mat.k);
        const uint32_t n_groups = K >> 8;
        Fq4GemmParams p{m, N, K, 1.0f, 0.0f, 0u, 0u, 1u};
        id<MTLBuffer> so_gm = override_so_gm ? override_so_gm : mat.sc_off_gm;

        if (m <= 4u) {
            PsoId pid = (m == 1u) ? PSO_FQ4_GEMV_M1 :
                        (m == 2u) ? PSO_FQ4_GEMV_M2 :
                        (m == 3u) ? PSO_FQ4_GEMV_M3 : PSO_FQ4_GEMV_M4;
            mtl.set_pso(enc, pid);
            mtl.set_buf(enc, mat.qw, qw_off, 0);
            mtl.set_buf(enc, so_gm, 0, 1);
            mtl.set_buf(enc, x_buf, x_off, 2);
            mtl.set_buf(enc, gsum_buf, gsum_off, 3);
            mtl.set_buf(enc, out_buf, out_off, 4);
            mtl.set_bytes(enc, &p, sizeof(p), 5);
            mtl.disp_tg(enc, MTLSizeMake((N + 31u) / 32u, 1, 1), MTLSizeMake(256, 1, 1));
        } else if (m <= 16u) {
            const uint32_t base_tgs = (N + 31u) / 32u;
            mtl.set_pso(enc, PSO_FQ4_GEMM_NAX_REG_16x32);
            mtl.set_buf(enc, mat.qw, qw_off, 0);
            mtl.set_buf(enc, so_gm, 0, 1);
            mtl.set_buf(enc, x_buf, x_off, 2);
            mtl.set_buf(enc, gsum_buf, gsum_off, 3);
            mtl.set_buf(enc, out_buf, out_off, 4);
            mtl.set_bytes(enc, &p, sizeof(p), 5);
            mtl.disp_tg(enc, MTLSizeMake(base_tgs, 1, 1), MTLSizeMake(256, 1, 1));
        } else if (m <= 32u) {
            // 4-SG 8 KB FP16-pipe Zero-SMEM Register-Direct NAX 32x32x32 (3 TGs/core!)
            const uint32_t base_tgs = (N + 31u) / 32u;
            mtl.set_pso(enc, PSO_FQ4_GEMM_NAX_REG_16x32_G6);
            mtl.set_buf(enc, mat.qw, qw_off, 0);
            mtl.set_buf(enc, so_gm, 0, 1);
            mtl.set_buf(enc, x_buf, x_off, 2);
            mtl.set_buf(enc, gsum_buf, gsum_off, 3);
            mtl.set_buf(enc, out_buf, out_off, 4);
            mtl.set_bytes(enc, &p, sizeof(p), 5);
            mtl.disp_tg(enc, MTLSizeMake(base_tgs, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            // 2-SG 4 KB exact-balanced FP16-pipe Zero-SMEM Register-Direct NAX 32x32x32 (1,877 tok/s pp=512, 50.9 ms M=64!)
            mtl.set_pso(enc, PSO_FQ4_GEMM_NAX_REG_32x32_PREFILL);
            mtl.set_buf(enc, mat.qw, qw_off, 0);
            mtl.set_buf(enc, so_gm, 0, 1);
            mtl.set_buf(enc, x_buf, x_off, 2);
            mtl.set_buf(enc, gsum_buf, gsum_off, 3);
            mtl.set_buf(enc, out_buf, out_off, 4);
            mtl.set_bytes(enc, &p, sizeof(p), 5);
            mtl.disp_tg(enc, MTLSizeMake((N + 31u) / 32u, (m + 31u) / 32u, 1), MTLSizeMake(64, 1, 1));
        }
    }

    inline void encode_lm_head_topk(
        __unsafe_unretained id<MTLComputeCommandEncoder> enc,
        __unsafe_unretained id<MTLBuffer> x_buf, NSUInteger x_off,
        __unsafe_unretained id<MTLBuffer> gsum_buf, NSUInteger gsum_off,
        __unsafe_unretained id<MTLBuffer> part_v,
        __unsafe_unretained id<MTLBuffer> part_i,
        __unsafe_unretained id<MTLBuffer> out_v,
        __unsafe_unretained id<MTLBuffer> out_i,
        uint32_t lm_m,
        uint32_t top_k,
        float out_mult,
        float softcap
    ) const {
        const uint32_t V = uint32_t(lm_head.n);
        const uint32_t H = uint32_t(lm_head.k);
        if (lm_m <= 4u) {
            Fq4GemmParams p{lm_m, V, H, out_mult, softcap, top_k, LM_HEAD_CTAS * 4u, 1u};
            mtl.set_pso(enc, PSO_FQ4_LM_HEAD_GEMV_TOPK);
            mtl.set_buf(enc, lm_head.qw, 0, 0);
            mtl.set_buf(enc, lm_head.sc_off_gm, 0, 1);
            mtl.set_buf(enc, x_buf, x_off, 2);
            mtl.set_buf(enc, gsum_buf, gsum_off, 3);
            mtl.set_buf(enc, part_v, 0, 4);
            mtl.set_buf(enc, part_i, 0, 5);
            mtl.set_bytes(enc, &p, sizeof(p), 6);
            mtl.disp_tg(enc, MTLSizeMake(LM_HEAD_CTAS, lm_m, 1), MTLSizeMake(128, 1, 1));
        } else {
            // 8-SG Zero-SMEM register-direct NAX Top-4/TG in 32-token single-pass chunks!
            const uint32_t n_groups = H >> 8;
            for (uint32_t off = 0u; off < lm_m; off += 32u) {
                uint32_t cm = std::min(32u, lm_m - off);
                Fq4GemmParams p{cm, V, H, out_mult, softcap, top_k, LM_HEAD_CTAS * 4u, 1u};
                mtl.set_pso(enc, (cm <= 16u) ? PSO_FQ4_LM_HEAD_NAX_REG_16x32_TOPK : PSO_FQ4_LM_HEAD_NAX_REG_32x32_TOPK);
                mtl.set_buf(enc, lm_head.qw, 0, 0);
                mtl.set_buf(enc, lm_head.sc_off_gm, 0, 1);
                mtl.set_buf(enc, x_buf, x_off + NSUInteger(off) * H * 2u, 2);
                mtl.set_buf(enc, gsum_buf, gsum_off + NSUInteger(off) * n_groups * 4u, 3);
                mtl.set_buf(enc, part_v, NSUInteger(off) * LM_HEAD_CTAS * 4u * 4u, 4);
                mtl.set_buf(enc, part_i, NSUInteger(off) * LM_HEAD_CTAS * 4u * 4u, 5);
                mtl.set_bytes(enc, &p, sizeof(p), 6);
                mtl.disp_tg(enc, MTLSizeMake(LM_HEAD_CTAS, 1, 1), MTLSizeMake(192, 1, 1));
            }
        }
        mtl.barrier(enc);
        Fq4GemmParams ps{lm_m, V, H, out_mult, softcap, top_k, LM_HEAD_CTAS * 4u, 1u};
        mtl.set_pso(enc, PSO_TOPK64_STAGE2);
        mtl.set_buf(enc, part_v, 0, 0);
        mtl.set_buf(enc, part_i, 0, 1);
        mtl.set_buf(enc, out_v, 0, 2);
        mtl.set_buf(enc, out_i, 0, 3);
        mtl.set_bytes(enc, &ps, sizeof(ps), 4);
        mtl.disp_tg(enc, MTLSizeMake(lm_m, 1, 1), MTLSizeMake(256, 1, 1));
    }

    inline uint32_t choose_splits(uint32_t seq_len, uint32_t m, bool is_sliding) const {
        uint32_t eff = is_sliding ? std::min(seq_len, uint32_t(desc.sliding_window)) : seq_len;
        uint32_t n_tiles = std::max(1u, (eff + 63u) / 64u);
        uint32_t target = 1u;
        if (m == 1u)       target = 32u;
        else if (m <= 4u)  target = 16u;
        else if (m <= 16u) target = 10u;
        else if (m <= 32u) target = 6u;
        else if (m <= 64u) target = 4u;
        return std::max(1u, std::min(target, n_tiles));
    }

    // Encode DFlash-2 context commit for `n_tokens` from `tap_buf` into 5-layer SWA-2048 ring
    void encode_dflash_commit_seq(
        __unsafe_unretained id<MTLComputeCommandEncoder> enc,
        uint32_t n_tokens,
        uint32_t start_pos
    ) const {
        const uint32_t H = uint32_t(df.desc.hidden_size);
        const uint32_t q_full = uint32_t(df.desc.num_attention_heads * df.desc.head_dim);
        const uint32_t kv_full = uint32_t(df.desc.num_key_value_heads * df.desc.head_dim);

        {
            DFlashParams gp{}; gp.K = 5u * H;
            mtl.set_pso(enc, PSO_DF_BF16_GSUM_ONLY);
            mtl.set_buf(enc, tap_buf, 0, 0);
            mtl.set_buf(enc, df.ctx_gsum, 0, 1);
            mtl.set_bytes(enc, &gp, sizeof(gp), 2);
            mtl.disp_tg(enc, MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(256, 1, 1));
            mtl.barrier(enc);
        }
        encode_fq4_linear(enc, df.fc, tap_buf, 0, df.ctx_gsum, 0, df.ctx_h, 0, n_tokens);
        mtl.barrier(enc);

        NormParams np{H, n_tokens, df.desc.rms_norm_eps, 0.0f, 0u, 0u};
        mtl.set_pso(enc, PSO_RMSNORM_BF16_GSUM);
        mtl.set_buf(enc, df.ctx_h, 0, 0);
        mtl.set_buf(enc, df.hidden_norm, 0, 1);
        mtl.set_buf(enc, df.ctx_h_norm, 0, 2);
        mtl.set_buf(enc, df.ctx_h_gsum, 0, 3);
        mtl.set_bytes(enc, &np, sizeof(np), 4);
        mtl.disp_tg(enc, MTLSizeMake(n_tokens, 1, 1), MTLSizeMake(256, 1, 1));
        mtl.barrier(enc);

        const NSUInteger qw_kv_off = NSUInteger(q_full) * (H / 8u) * 4u;
        const NSUInteger so_kv_off = NSUInteger(q_full) * (H / 256u) * 4u;
        DFlashParams kvp{};
        kvp.n_kv = uint32_t(df.desc.num_key_value_heads);
        kvp.pos = start_pos;
        kvp.ring_cap = uint32_t(df.desc.swa_ring_cap);
        kvp.rope_theta = 500000.0f;
        kvp.eps = df.desc.rms_norm_eps;

        for (size_t l = 0; l < df.layers.size(); ++l) {
            const auto& dl = df.layers[l];
            encode_fq4_linear(enc, dl.qkv_proj, df.ctx_h_norm, 0, df.ctx_h_gsum, 0, df.ctx_kv, 0,
                              n_tokens, qw_kv_off, so_kv_off, dl.kv_sc_off_gm, int32_t(2u * kv_full), true);
            mtl.barrier(enc);
            mtl.set_pso(enc, PSO_DF_CTX_KV_WRITE_BF16);
            mtl.set_buf(enc, df.ctx_kv, 0, 0);
            mtl.set_buf(enc, dl.k_norm, 0, 1);
            mtl.set_buf(enc, dl.k_ring, 0, 2);
            mtl.set_buf(enc, dl.v_ring, 0, 3);
            mtl.set_bytes(enc, &kvp, sizeof(kvp), 4);
            mtl.disp_tg(enc, MTLSizeMake(kvp.n_kv, n_tokens, 1), MTLSizeMake(128, 1, 1));
            if (l + 1 < df.layers.size()) mtl.barrier(enc);
        }
    }

    // Helper for concurrent overlapped DFlash-2 context commit stages inside layers 49..51!
    inline void encode_df_ov_kv_proj(__unsafe_unretained id<MTLComputeCommandEncoder> enc, size_t l, uint32_t m) const {
        const uint32_t H = uint32_t(df.desc.hidden_size);
        const uint32_t q_full = uint32_t(df.desc.num_attention_heads * df.desc.head_dim);
        const uint32_t kv_full = uint32_t(df.desc.num_key_value_heads * df.desc.head_dim);
        const NSUInteger qw_kv_off = NSUInteger(q_full) * (H / 8u) * 4u;
        const NSUInteger so_kv_off = NSUInteger(q_full) * (H / 256u) * 4u;
        const auto& dl = df.layers[l];
        encode_fq4_linear(enc, dl.qkv_proj, df.ctx_h_norm, 0, df.ctx_h_gsum, 0, df.ctx_kv, 0,
                          m, qw_kv_off, so_kv_off, dl.kv_sc_off_gm, int32_t(2u * kv_full), false);
    }
    inline void encode_df_ov_kv_write(__unsafe_unretained id<MTLComputeCommandEncoder> enc, size_t l, uint32_t m, uint32_t start_pos) const {
        const auto& dl = df.layers[l];
        DFlashParams kvp{};
        kvp.n_kv = uint32_t(df.desc.num_key_value_heads);
        kvp.pos = start_pos;
        kvp.ring_cap = uint32_t(df.desc.swa_ring_cap);
        kvp.rope_theta = 500000.0f;
        kvp.eps = df.desc.rms_norm_eps;
        mtl.set_pso(enc, PSO_DF_CTX_KV_WRITE_BF16);
        mtl.set_buf(enc, df.ctx_kv, 0, 0);
        mtl.set_buf(enc, dl.k_norm, 0, 1);
        mtl.set_buf(enc, dl.k_ring, 0, 2);
        mtl.set_buf(enc, dl.v_ring, 0, 3);
        mtl.set_bytes(enc, &kvp, sizeof(kvp), 4);
        mtl.disp_tg(enc, MTLSizeMake(kvp.n_kv, m, 1), MTLSizeMake(128, 1, 1));
    }
};

} // namespace mgx

struct MgxMetalHandle {
    mgx::Engine eng;
};

using namespace mgx;

extern "C" {

MgxMetalHandle* mgx_metal_create(
    const char* shader_src,
    const char* cache_dir,
    const MgxTargetDesc* desc,
    char* gpu_name_out,
    size_t gpu_name_cap
) {
    auto* h = new MgxMetalHandle();
    auto& e = h->eng;
    if (!e.mtl.init(shader_src, cache_dir)) {
        delete h;
        return nullptr;
    }
    if (gpu_name_out && gpu_name_cap > 0) {
        const char* name = [[e.mtl.device name] UTF8String];
        std::snprintf(gpu_name_out, gpu_name_cap, "%s", name ? name : "Apple GPU");
    }

    e.desc = *desc;
    e.is_sliding.assign(desc->is_sliding, desc->is_sliding + desc->num_hidden_layers);
    e.rope_theta.assign(desc->rope_theta, desc->rope_theta + desc->num_hidden_layers);
    e.layers.resize(desc->num_hidden_layers);
    e.layer_kv_idx.resize(desc->num_hidden_layers);

    // Allocate native BF16 KV caches (39 SWA-2048 ring + 13 Global-NoPE linear!)
    const size_t n_kv = size_t(desc->num_key_value_heads);
    const size_t hd   = size_t(desc->head_dim);
    const size_t swa_bytes  = size_t(desc->swa_ring_cap) * n_kv * hd * 2u;
    const size_t glob_bytes = size_t(desc->max_ctx) * n_kv * hd * 2u;
    for (int l = 0; l < desc->num_hidden_layers; ++l) {
        if (e.is_sliding[l]) {
            e.layer_kv_idx[l] = int32_t(e.swa_k.size());
            e.swa_k.push_back(e.mtl.alloc_private_rw(swa_bytes));
            e.swa_v.push_back(e.mtl.alloc_private_rw(swa_bytes));
            e.kv_bytes += 2u * swa_bytes;
        } else {
            e.layer_kv_idx[l] = int32_t(e.glob_k.size());
            e.glob_k.push_back(e.mtl.alloc_private_rw(glob_bytes));
            e.glob_v.push_back(e.mtl.alloc_private_rw(glob_bytes));
            e.kv_bytes += 2u * glob_bytes;
        }
    }

    // Allocate scratch buffers
    const size_t H = size_t(desc->hidden_size);
    const size_t I = size_t(desc->intermediate_size);
    const size_t Q = size_t(desc->num_attention_heads * desc->head_dim);
    const size_t KV = n_kv * hd;
    const size_t max_k = std::max(H, I);

    const size_t pad_m = MAX_CHUNK_M + 48u; // safe padding for 48x32x32 prefill tiles!
    e.h_res       = e.mtl.alloc_shared(pad_m * H * 2u);
    e.x_norm      = e.mtl.alloc_private_rw(pad_m * max_k * 2u);
    e.x_gsum      = e.mtl.alloc_private_rw(pad_m * (max_k / 256u) * 4u);
    e.qkvg        = e.mtl.alloc_private_rw(pad_m * (2u * Q + 2u * KV) * 2u);
    e.q_rot       = e.mtl.alloc_private_rw(pad_m * Q * 2u);
    e.part_o      = e.mtl.alloc_private_rw(256u * size_t(desc->num_attention_heads) * hd * 4u);
    e.part_ml     = e.mtl.alloc_private_rw(256u * size_t(desc->num_attention_heads) * 2u * 4u);
    e.sk_part     = e.mtl.alloc_private_rw(2u * 32u * 28672u * 4u);
    e.mlp_gu      = e.mtl.alloc_private_rw(pad_m * 2u * I * 2u);
    e.sub_out     = e.mtl.alloc_private_rw(pad_m * H * 2u);
    e.tk_part_v   = e.mtl.alloc_private_rw(64u * LM_HEAD_CTAS * 4u * 4u);
    e.tk_part_i   = e.mtl.alloc_private_rw(64u * LM_HEAD_CTAS * 4u * 4u);
    e.tk_val      = e.mtl.alloc_shared(64u * TOPK_EXCHANGE * 4u);
    e.tk_id       = e.mtl.alloc_shared(64u * TOPK_EXCHANGE * 4u);
    e.tree_depths = e.mtl.alloc_shared(16u * 4u);
    e.tree_masks  = e.mtl.alloc_shared(16u * 2u);
    e.tree_path   = e.mtl.alloc_shared(16u * 4u);
    e.tap_buf     = e.mtl.alloc_private_rw(pad_m * 5u * H * 2u);

    return h;
}

void mgx_metal_destroy(MgxMetalHandle* h) {
    delete h;
}

int mgx_metal_set_layer_norms(
    MgxMetalHandle* h,
    int32_t layer,
    const float* input_norm,
    const float* post_attn_norm,
    const float* pre_ffn_norm,
    const float* post_ffn_norm
) {
    auto& e = h->eng;
    size_t bytes = size_t(e.desc.hidden_size) * 4u;
    auto& lw = e.layers[layer];
    lw.input_norm     = e.mtl.upload_private_ro(input_norm, bytes);
    lw.post_attn_norm = e.mtl.upload_private_ro(post_attn_norm, bytes);
    lw.pre_ffn_norm   = e.mtl.upload_private_ro(pre_ffn_norm, bytes);
    lw.post_ffn_norm  = e.mtl.upload_private_ro(post_ffn_norm, bytes);
    e.weight_bytes += 4u * bytes;
    return (lw.input_norm && lw.post_attn_norm && lw.pre_ffn_norm && lw.post_ffn_norm) ? 0 : -1;
}

int mgx_metal_set_layer_fq4(
    MgxMetalHandle* h,
    int32_t layer,
    int32_t kind,
    const uint32_t* qw,
    const uint32_t* sc_off,
    const uint32_t* sc_off_gm,
    int32_t n,
    int32_t k
) {
    auto& e = h->eng;
    auto& lw = e.layers[layer];
    Fq4Buf* dst = (kind == 0) ? &lw.qkvg :
                  (kind == 1) ? &lw.o_proj :
                  (kind == 2) ? &lw.mlp_gu : &lw.mlp_dn;
    size_t qw_b = size_t(n) * size_t(k / 8) * 4u;
    size_t so_b = size_t(n) * size_t(k / 256) * 4u;
    dst->qw        = e.mtl.upload_fq4_nax(qw, uint32_t(n), uint32_t(k));
    dst->sc_off    = nil;
    dst->sc_off_gm = e.mtl.upload_private_ro(sc_off_gm, so_b);
    dst->n = n;
    dst->k = k;
    e.weight_bytes += qw_b + so_b;
    return (dst->qw && dst->sc_off_gm) ? 0 : -1;
}

int mgx_metal_set_final_weights(
    MgxMetalHandle* h,
    const float* final_norm,
    const uint32_t* lm_qw,
    const uint32_t* lm_so,
    const uint32_t* lm_so_gm,
    int32_t vocab_size,
    int32_t hidden_size
) {
    auto& e = h->eng;
    size_t fn_b = size_t(hidden_size) * 4u;
    size_t qw_b = size_t(vocab_size) * size_t(hidden_size / 8) * 4u;
    size_t so_b = size_t(vocab_size) * size_t(hidden_size / 256) * 4u;
    e.final_norm        = e.mtl.upload_private_ro(final_norm, fn_b);
    e.lm_head.qw        = e.mtl.upload_fq4_nax(lm_qw, uint32_t(vocab_size), uint32_t(hidden_size));
    e.lm_head.sc_off    = nil;
    e.lm_head.sc_off_gm = e.mtl.upload_private_ro(lm_so_gm, so_b);
    e.lm_head.n = vocab_size;
    e.lm_head.k = hidden_size;
    e.weight_bytes += fn_b + qw_b + so_b;
    return (e.final_norm && e.lm_head.qw && e.lm_head.sc_off_gm) ? 0 : -1;
}

int mgx_metal_commit_residency(MgxMetalHandle* h) {
    return h->eng.mtl.commit_residency() ? 0 : -1;
}

uint64_t mgx_metal_vram_bytes(const MgxMetalHandle* h) {
    return h->eng.weight_bytes;
}

uint64_t mgx_metal_kv_bytes(const MgxMetalHandle* h) {
    return h->eng.kv_bytes;
}

int mgx_metal_forward(
    MgxMetalHandle* h,
    const uint16_t* emb_bf16,
    int32_t m_i32,
    int32_t start_pos_i32,
    int32_t compute_logits,
    int32_t capture_taps,
    int32_t overlap_dflash,
    int32_t tree_mode,
    const int32_t* tree_depths_in,
    const uint16_t* tree_masks_in,
    float* out_val,
    int32_t* out_id
) {
    auto& e = h->eng;
    const uint32_t m = uint32_t(m_i32);
    const uint32_t start_pos = uint32_t(start_pos_i32);
    const uint32_t H = uint32_t(e.desc.hidden_size);
    const uint32_t I = uint32_t(e.desc.intermediate_size);
    const uint32_t n_q = uint32_t(e.desc.num_attention_heads);
    const uint32_t n_kv = uint32_t(e.desc.num_key_value_heads);
    const uint32_t n_layers = uint32_t(e.desc.num_hidden_layers);
    const bool do_ov = (overlap_dflash != 0) && (capture_taps != 0) && e.df.ready && (m == 16u || m == 32u || m == 64u);

    // Zero-copy copy into unified-memory h_res (and optional tree metadata)
    std::memcpy([e.h_res contents], emb_bf16, size_t(m) * H * 2u);
    if (tree_mode && tree_depths_in && tree_masks_in) {
        std::memcpy([e.tree_depths contents], tree_depths_in, 16u * 4u);
        std::memcpy([e.tree_masks contents], tree_masks_in, 16u * 2u);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. Parameter-free embedding RMSNorm + Layer 0 input_norm + group-256 sum
        {
            NormParams ep{H, m, e.desc.rms_norm_eps, 0.0f, 0u, 0u, 0.0f};
            e.mtl.set_pso(enc, PSO_EMBED_NORM_BF16);
            e.mtl.set_buf(enc, e.h_res, 0, 0);
            e.mtl.set_bytes(enc, &ep, sizeof(ep), 1);
            e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            e.mtl.set_pso(enc, PSO_RMSNORM_BF16_GSUM);
            e.mtl.set_buf(enc, e.h_res, 0, 0);
            e.mtl.set_buf(enc, e.layers[0].input_norm, 0, 1);
            e.mtl.set_buf(enc, e.x_norm, 0, 2);
            e.mtl.set_buf(enc, e.x_gsum, 0, 3);
            e.mtl.set_bytes(enc, &ep, sizeof(ep), 4);
            e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);
        }

        // 2. All 52 Transformer Layers in ONE single command buffer!
        for (uint32_t l = 0u; l < n_layers; ++l) {
            const auto& lw = e.layers[l];
            const bool is_sl = e.is_sliding[l] != 0;
            const int32_t kv_i = e.layer_kv_idx[l];
            id<MTLBuffer> k_buf = is_sl ? e.swa_k[kv_i] : e.glob_k[kv_i];
            id<MTLBuffer> v_buf = is_sl ? e.swa_v[kv_i] : e.glob_v[kv_i];

            // Capture DFlash-2 taps at layers [1, 13, 25, 37, 49] (runs CONCURRENTLY with qkvg below?
            // Tap 4 must finish before overlapped fc starts, so barrier only on tap 4 if do_ov!)
            bool captured_tap4 = false;
            if (capture_taps) {
                for (uint32_t ti = 0u; ti < 5u; ++ti) {
                    if (uint32_t(DFLASH_TAPS[ti]) == l) {
                        TapParams tp{H, ti};
                        e.mtl.set_pso(enc, PSO_CAPTURE_TAP_BF16);
                        e.mtl.set_buf(enc, e.h_res, 0, 0);
                        e.mtl.set_buf(enc, e.tap_buf, 0, 1);
                        e.mtl.set_bytes(enc, &tp, sizeof(tp), 2);
                        e.mtl.disp_tg(enc, MTLSizeMake((H / 4u + 255u) / 256u, m, 1), MTLSizeMake(256, 1, 1));
                        if (ti == 4u && do_ov) {
                            captured_tap4 = true;
                            e.mtl.barrier(enc);
                            DFlashParams gp{}; gp.K = 5u * H;
                            e.mtl.set_pso(enc, PSO_DF_BF16_GSUM_ONLY);
                            e.mtl.set_buf(enc, e.tap_buf, 0, 0);
                            e.mtl.set_buf(enc, e.df.ctx_gsum, 0, 1);
                            e.mtl.set_bytes(enc, &gp, sizeof(gp), 2);
                            e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
                            e.mtl.barrier(enc);
                        }
                        break;
                    }
                }
            }

            // 2a. QKVG projection (+ overlapped DFlash fc on L49, kv_proj 0 on L50, kv_proj 3 on L51!)
            const bool ov_qkvg = do_ov && (captured_tap4 || l == 50u || l == 51u);
            e.encode_fq4_linear(enc, lw.qkvg, e.x_norm, 0, e.x_gsum, 0, e.qkvg, 0, m, 0, 0, nil, 0, !ov_qkvg);
            if (do_ov && captured_tap4) {
                e.encode_fq4_linear(enc, e.df.fc, e.tap_buf, 0, e.df.ctx_gsum, 0, e.df.ctx_h, 0, m);
            } else if (do_ov && l == 50u) {
                e.encode_df_ov_kv_proj(enc, 0, m);
            } else if (do_ov && l == 51u) {
                e.encode_df_ov_kv_proj(enc, 3, m);
            }
            e.mtl.barrier(enc);

            // 2b. QK-norm + RoPE + BF16 KV Write (+ overlapped DFlash hidden_norm / kv_write!)
            const bool use_nax_attn = (m >= 128u) && (!tree_mode);
            const uint32_t n_splits = use_nax_attn ? 1u : e.choose_splits(start_pos + m, m, is_sl);
            AttnParams ap{
                m, start_pos, n_q, n_kv, uint32_t(e.desc.swa_ring_cap), uint32_t(e.desc.sliding_window),
                is_sl ? 1u : 0u, tree_mode ? 1u : 0u, n_splits, e.rope_theta[l], e.desc.rms_norm_eps, e.desc.attn_scale
            };
            e.mtl.set_pso(enc, PSO_QK_NORM_ROPE_KV_WRITE_BF16);
            e.mtl.set_buf(enc, e.qkvg, 0, 0);
            e.mtl.set_buf(enc, e.q_rot, 0, 1);
            e.mtl.set_buf(enc, k_buf, 0, 2);
            e.mtl.set_buf(enc, v_buf, 0, 3);
            e.mtl.set_buf(enc, e.tree_depths, 0, 4);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(n_q + n_kv, m, 1), MTLSizeMake(128, 1, 1));

            if (do_ov && l == 49u) {
                NormParams np{H, m, e.df.desc.rms_norm_eps, 0.0f, 0u, 0u};
                e.mtl.set_pso(enc, PSO_RMSNORM_BF16_GSUM);
                e.mtl.set_buf(enc, e.df.ctx_h, 0, 0);
                e.mtl.set_buf(enc, e.df.hidden_norm, 0, 1);
                e.mtl.set_buf(enc, e.df.ctx_h_norm, 0, 2);
                e.mtl.set_buf(enc, e.df.ctx_h_gsum, 0, 3);
                e.mtl.set_bytes(enc, &np, sizeof(np), 4);
                e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
            } else if (do_ov && l == 50u) {
                e.encode_df_ov_kv_write(enc, 0, m, start_pos);
            } else if (do_ov && l == 51u) {
                e.encode_df_ov_kv_write(enc, 3, m, start_pos);
            }
            e.mtl.barrier(enc);

            // 2c. Zero-SMEM-KV + Lazy Base-2 Rescale NAX FlashAttention!
            if (use_nax_attn) {
                e.mtl.set_pso(enc, PSO_ATTN_GQA16_NAX_PREFILL);
                e.mtl.set_buf(enc, e.q_rot, 0, 0);
                e.mtl.set_buf(enc, k_buf, 0, 1);
                e.mtl.set_buf(enc, v_buf, 0, 2);
                e.mtl.set_buf(enc, e.qkvg, 0, 3);
                e.mtl.set_buf(enc, e.x_norm, 0, 4);
                e.mtl.set_buf(enc, e.x_gsum, 0, 5);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 6);
                e.mtl.disp_tg(enc, MTLSizeMake(n_kv, (m + 1u) / 2u, 1), MTLSizeMake(128, 1, 1));
                e.mtl.barrier(enc);
            } else {
                const bool use_m16 = (m <= 4u);
                const uint32_t q_tiles = use_m16 ? m : ((m + 1u) / 2u);
                e.mtl.set_pso(enc, use_m16 ? PSO_ATTN_GQA16_NAX_SPLITKV_M16 : PSO_ATTN_GQA16_NAX_SPLITKV);
                e.mtl.set_buf(enc, e.q_rot, 0, 0);
                e.mtl.set_buf(enc, k_buf, 0, 1);
                e.mtl.set_buf(enc, v_buf, 0, 2);
                e.mtl.set_buf(enc, e.part_o, 0, 3);
                e.mtl.set_buf(enc, e.part_ml, 0, 4);
                e.mtl.set_buf(enc, e.tree_depths, 0, 5);
                e.mtl.set_buf(enc, e.tree_masks, 0, 6);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 7);
                e.mtl.disp_tg(enc, MTLSizeMake(n_kv, n_splits, q_tiles), MTLSizeMake(128, 1, 1));
                e.mtl.barrier(enc);

                e.mtl.set_pso(enc, PSO_ATTN_MERGE_GATE_BF16_GSUM);
                e.mtl.set_buf(enc, e.part_o, 0, 0);
                e.mtl.set_buf(enc, e.part_ml, 0, 1);
                e.mtl.set_buf(enc, e.qkvg, 0, 2);
                e.mtl.set_buf(enc, e.x_norm, 0, 3);
                e.mtl.set_buf(enc, e.x_gsum, 0, 4);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(n_q / 2u, m, 1), MTLSizeMake(64, 1, 1));
                e.mtl.barrier(enc);
            }

            // 2d. o_proj (+ overlapped DFlash kv_proj 1 on L50, kv_proj 4 on L51!)
            const bool ov_o = do_ov && (l == 50u || l == 51u);
            e.encode_fq4_linear(enc, lw.o_proj, e.x_norm, 0, e.x_gsum, 0, e.sub_out, 0, m, 0, 0, nil, 0, !ov_o);
            if (do_ov && l == 50u) {
                e.encode_df_ov_kv_proj(enc, 1, m);
            } else if (do_ov && l == 51u) {
                e.encode_df_ov_kv_proj(enc, 4, m);
            }
            e.mtl.barrier(enc);

            // 2e. Fused PostAttnNorm + Residual + PreFFNNorm + group-256 sum!
            {
                NormParams np{H, m, e.desc.post_norm_eps, e.desc.rms_norm_eps, 1u, 0u, 0.0f};
                e.mtl.set_pso(enc, PSO_POSTNORM_RES_PRENORM_GSUM);
                e.mtl.set_buf(enc, e.h_res, 0, 0);
                e.mtl.set_buf(enc, e.sub_out, 0, 1);
                e.mtl.set_buf(enc, lw.post_attn_norm, 0, 2);
                e.mtl.set_buf(enc, lw.pre_ffn_norm, 0, 3);
                e.mtl.set_buf(enc, e.x_norm, 0, 4);
                e.mtl.set_buf(enc, e.x_gsum, 0, 5);
                e.mtl.set_bytes(enc, &np, sizeof(np), 6);
                e.mtl.set_buf(enc, lw.post_attn_norm, 0, 7);
                e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
            }
            if (do_ov && l == 50u) {
                e.encode_df_ov_kv_write(enc, 1, m, start_pos);
            } else if (do_ov && l == 51u) {
                e.encode_df_ov_kv_write(enc, 4, m, start_pos);
            }
            e.mtl.barrier(enc);

            // 2f. MLP gate+up -> SwiGLU + gsum -> MLP down_proj (+ overlapped DFlash kv_proj/write 2 on L50!)
            const bool ov_gu = do_ov && (l == 50u);
            e.encode_fq4_linear(enc, lw.mlp_gu, e.x_norm, 0, e.x_gsum, 0, e.mlp_gu, 0, m, 0, 0, nil, 0, !ov_gu);
            if (do_ov && l == 50u) {
                e.encode_df_ov_kv_proj(enc, 2, m);
            }
            e.mtl.barrier(enc);

            {
                SwiGluParams sp{I};
                uint32_t sw_tgs = ((I >> 8) + 7u) >> 3;
                e.mtl.set_pso(enc, PSO_SWIGLU_BF16_GSUM);
                e.mtl.set_buf(enc, e.mlp_gu, 0, 0);
                e.mtl.set_buf(enc, e.x_norm, 0, 1);
                e.mtl.set_buf(enc, e.x_gsum, 0, 2);
                e.mtl.set_bytes(enc, &sp, sizeof(sp), 3);
                e.mtl.disp_tg(enc, MTLSizeMake(sw_tgs, m, 1), MTLSizeMake(256, 1, 1));
            }
            if (do_ov && l == 50u) {
                e.encode_df_ov_kv_write(enc, 2, m, start_pos);
            }
            e.mtl.barrier(enc);

            e.encode_fq4_linear(enc, lw.mlp_dn, e.x_norm, 0, e.x_gsum, 0, e.sub_out, 0, m, 0, 0, nil, 0, true);
            e.mtl.barrier(enc);

            // 2g. Fused PostFFNNorm + Residual + NEXT Layer input_norm (or final_norm!) + gsum!
            const bool do_engram_l1 = (l == 0u) && e.engram.ready && e.engram.step_active;
            id<MTLBuffer> next_w = lw.input_norm;
            uint32_t has_next = 0u;
            uint32_t norm_last_only = 0u;
            if (l + 1u < n_layers) {
                next_w = e.layers[l + 1u].input_norm;
                has_next = do_engram_l1 ? 0u : 1u;
            } else if (compute_logits) {
                next_w = e.final_norm;
                has_next = 1u;
                norm_last_only = (m > 64u) ? 1u : 0u;
            }
            const bool do_cvec = e.cvec.ready && (e.cvec.scale != 0.0f) && (l < e.cvec.mask.size()) && (e.cvec.mask[l] != 0u);
            {
                NormParams np{H, m, e.desc.post_norm_eps, e.desc.rms_norm_eps, has_next, norm_last_only, do_cvec ? e.cvec.scale : 0.0f};
                e.mtl.set_pso(enc, PSO_POSTNORM_RES_PRENORM_GSUM);
                e.mtl.set_buf(enc, e.h_res, 0, 0);
                e.mtl.set_buf(enc, e.sub_out, 0, 1);
                e.mtl.set_buf(enc, lw.post_ffn_norm, 0, 2);
                e.mtl.set_buf(enc, next_w, 0, 3);
                e.mtl.set_buf(enc, e.x_norm, 0, 4);
                e.mtl.set_buf(enc, e.x_gsum, 0, 5);
                e.mtl.set_bytes(enc, &np, sizeof(np), 6);
                if (do_cvec) {
                    e.mtl.set_buf(enc, e.cvec.dirs, size_t(l) * size_t(H) * 4u, 7);
                } else {
                    e.mtl.set_buf(enc, lw.post_ffn_norm, 0, 7);
                }
                e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
            }
            e.mtl.barrier(enc);
            if (do_engram_l1) {
                e.encode_engram_l1_graft(enc, m);
                e.mtl.barrier(enc);
            }
        }
        e.engram.step_active = false;

        // 3. Exact Fused Top-64 LM Head
        const uint32_t lm_m = (m <= 64u) ? m : 1u;
        if (compute_logits) {
            e.encode_lm_head_topk(
                enc, e.x_norm, 0, e.x_gsum, 0,
                e.tk_part_v, e.tk_part_i, e.tk_val, e.tk_id,
                lm_m, TOPK_EXCHANGE, e.desc.output_multiplier, e.desc.final_logit_softcapping
            );
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "[mgx-metal] forward CB error: %s\n",
                         [[[cb error] localizedDescription] UTF8String]);
            return -1;
        }
    }

    if (compute_logits && out_val && out_id) {
        const uint32_t lm_m = (m <= 64u) ? m : 1u;
        std::memcpy(out_val, [e.tk_val contents], size_t(lm_m) * TOPK_EXCHANGE * 4u);
        std::memcpy(out_id,  [e.tk_id  contents], size_t(lm_m) * TOPK_EXCHANGE * 4u);
    }
    return 0;
}

int mgx_metal_compact_tree(
    MgxMetalHandle* h,
    int32_t block_start,
    const int32_t* path_nodes,
    int32_t path_len
) {
    auto& e = h->eng;
    std::memcpy([e.tree_path contents], path_nodes, size_t(path_len) * 4u);
    const uint32_t H = uint32_t(e.desc.hidden_size);
    const uint32_t n_kv = uint32_t(e.desc.num_key_value_heads);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        for (int l = 0; l < e.desc.num_hidden_layers; ++l) {
            bool is_sl = e.is_sliding[l] != 0;
            int32_t idx = e.layer_kv_idx[l];
            CompactParams cp{H, uint32_t(path_len), uint32_t(block_start), n_kv, uint32_t(e.desc.swa_ring_cap), is_sl ? 1u : 0u};
            e.mtl.set_pso(enc, PSO_COMPACT_TREE_KV_BF16);
            e.mtl.set_buf(enc, is_sl ? e.swa_k[idx] : e.glob_k[idx], 0, 0);
            e.mtl.set_buf(enc, is_sl ? e.swa_v[idx] : e.glob_v[idx], 0, 1);
            e.mtl.set_buf(enc, e.tree_path, 0, 2);
            e.mtl.set_bytes(enc, &cp, sizeof(cp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake(n_kv, 1, 1), MTLSizeMake(128, 1, 1));
        }

        CompactParams tp{H, uint32_t(path_len), uint32_t(block_start), n_kv, uint32_t(e.desc.swa_ring_cap), 0u};
        e.mtl.set_pso(enc, PSO_COMPACT_TREE_TAPS);
        e.mtl.set_buf(enc, e.tap_buf, 0, 0);
        e.mtl.set_buf(enc, e.tree_path, 0, 1);
        e.mtl.set_bytes(enc, &tp, sizeof(tp), 2);
        e.mtl.disp_tg(enc, MTLSizeMake((5u * H / 4u + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return 0;
}

int mgx_metal_debug_last_h8(MgxMetalHandle* h, int32_t m, float out8[8]) {
    auto& e = h->eng;
    const uint16_t* p = reinterpret_cast<const uint16_t*>([e.h_res contents]) + size_t(m - 1) * size_t(e.desc.hidden_size);
    for (int i = 0; i < 8; ++i) {
        uint32_t bits = uint32_t(p[i]) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        out8[i] = f;
    }
    return 0;
}

// Per-stage GPU timing breakdown (splits each kernel stage into a timed CB over all 52 layers)
// out_ms[0..11]: emb_norm, qkvg, qk_rope, attn, o_proj, post_attn, mlp_gu, swiglu, mlp_dn, post_ffn, lm_head, total
int mgx_metal_profile(
    MgxMetalHandle* h,
    const uint16_t* emb_bf16,
    int32_t m_i32,
    int32_t start_pos_i32,
    float out_ms[12]
) {
    auto& e = h->eng;
    const uint32_t m = uint32_t(m_i32);
    const uint32_t start_pos = uint32_t(start_pos_i32);
    const uint32_t H = uint32_t(e.desc.hidden_size);
    const uint32_t I = uint32_t(e.desc.intermediate_size);
    const uint32_t n_q = uint32_t(e.desc.num_attention_heads);
    const uint32_t n_kv = uint32_t(e.desc.num_key_value_heads);
    const uint32_t n_layers = uint32_t(e.desc.num_hidden_layers);

    double acc[11] = {0};
    auto time_stage = [&](int idx, auto&& fn) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            acc[idx] += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        }
    };

    std::memcpy([e.h_res contents], emb_bf16, size_t(m) * H * 2u);
    time_stage(0, [&](id<MTLComputeCommandEncoder> enc) {
        NormParams ep{H, m, e.desc.rms_norm_eps, 0.0f, 0u, 0u};
        e.mtl.set_pso(enc, PSO_EMBED_NORM_BF16);
        e.mtl.set_buf(enc, e.h_res, 0, 0);
        e.mtl.set_bytes(enc, &ep, sizeof(ep), 1);
        e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
        e.mtl.barrier(enc);
        e.mtl.set_pso(enc, PSO_RMSNORM_BF16_GSUM);
        e.mtl.set_buf(enc, e.h_res, 0, 0);
        e.mtl.set_buf(enc, e.layers[0].input_norm, 0, 1);
        e.mtl.set_buf(enc, e.x_norm, 0, 2);
        e.mtl.set_buf(enc, e.x_gsum, 0, 3);
        e.mtl.set_bytes(enc, &ep, sizeof(ep), 4);
        e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
    });

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto& lw = e.layers[l];
        const bool is_sl = e.is_sliding[l] != 0;
        const int32_t kv_i = e.layer_kv_idx[l];
        id<MTLBuffer> k_buf = is_sl ? e.swa_k[kv_i] : e.glob_k[kv_i];
        id<MTLBuffer> v_buf = is_sl ? e.swa_v[kv_i] : e.glob_v[kv_i];
        const bool use_nax_attn = (m >= 128u);
        const uint32_t n_splits = use_nax_attn ? 1u : e.choose_splits(start_pos + m, m, is_sl);
        AttnParams ap{
            m, start_pos, n_q, n_kv, uint32_t(e.desc.swa_ring_cap), uint32_t(e.desc.sliding_window),
            is_sl ? 1u : 0u, 0u, n_splits, e.rope_theta[l], e.desc.rms_norm_eps, e.desc.attn_scale
        };

        time_stage(1, [&](id<MTLComputeCommandEncoder> enc) {
            e.encode_fq4_linear(enc, lw.qkvg, e.x_norm, 0, e.x_gsum, 0, e.qkvg, 0, m, 0, 0, nil, 0, true);
        });
        time_stage(2, [&](id<MTLComputeCommandEncoder> enc) {
            e.mtl.set_pso(enc, PSO_QK_NORM_ROPE_KV_WRITE_BF16);
            e.mtl.set_buf(enc, e.qkvg, 0, 0);
            e.mtl.set_buf(enc, e.q_rot, 0, 1);
            e.mtl.set_buf(enc, k_buf, 0, 2);
            e.mtl.set_buf(enc, v_buf, 0, 3);
            e.mtl.set_buf(enc, e.tree_depths, 0, 4);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(n_q + n_kv, m, 1), MTLSizeMake(128, 1, 1));
        });
        time_stage(3, [&](id<MTLComputeCommandEncoder> enc) {
            if (use_nax_attn) {
                e.mtl.set_pso(enc, PSO_ATTN_GQA16_NAX_PREFILL);
                e.mtl.set_buf(enc, e.q_rot, 0, 0);
                e.mtl.set_buf(enc, k_buf, 0, 1);
                e.mtl.set_buf(enc, v_buf, 0, 2);
                e.mtl.set_buf(enc, e.qkvg, 0, 3);
                e.mtl.set_buf(enc, e.x_norm, 0, 4);
                e.mtl.set_buf(enc, e.x_gsum, 0, 5);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 6);
                e.mtl.disp_tg(enc, MTLSizeMake(n_kv, (m + 1u) / 2u, 1), MTLSizeMake(128, 1, 1));
            } else {
                const bool use_m16 = (m <= 4u);
                const uint32_t q_tiles = use_m16 ? m : ((m + 1u) / 2u);
                e.mtl.set_pso(enc, use_m16 ? PSO_ATTN_GQA16_NAX_SPLITKV_M16 : PSO_ATTN_GQA16_NAX_SPLITKV);
                e.mtl.set_buf(enc, e.q_rot, 0, 0);
                e.mtl.set_buf(enc, k_buf, 0, 1);
                e.mtl.set_buf(enc, v_buf, 0, 2);
                e.mtl.set_buf(enc, e.part_o, 0, 3);
                e.mtl.set_buf(enc, e.part_ml, 0, 4);
                e.mtl.set_buf(enc, e.tree_depths, 0, 5);
                e.mtl.set_buf(enc, e.tree_masks, 0, 6);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 7);
                e.mtl.disp_tg(enc, MTLSizeMake(n_kv, n_splits, q_tiles), MTLSizeMake(128, 1, 1));
                e.mtl.barrier(enc);
                e.mtl.set_pso(enc, PSO_ATTN_MERGE_GATE_BF16_GSUM);
                e.mtl.set_buf(enc, e.part_o, 0, 0);
                e.mtl.set_buf(enc, e.part_ml, 0, 1);
                e.mtl.set_buf(enc, e.qkvg, 0, 2);
                e.mtl.set_buf(enc, e.x_norm, 0, 3);
                e.mtl.set_buf(enc, e.x_gsum, 0, 4);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(n_q / 2u, m, 1), MTLSizeMake(64, 1, 1));
            }
        });
        time_stage(4, [&](id<MTLComputeCommandEncoder> enc) {
            e.encode_fq4_linear(enc, lw.o_proj, e.x_norm, 0, e.x_gsum, 0, e.sub_out, 0, m, 0, 0, nil, 0, true);
        });
        time_stage(5, [&](id<MTLComputeCommandEncoder> enc) {
            NormParams np{H, m, e.desc.post_norm_eps, e.desc.rms_norm_eps, 1u, 0u, 0.0f};
            e.mtl.set_pso(enc, PSO_POSTNORM_RES_PRENORM_GSUM);
            e.mtl.set_buf(enc, e.h_res, 0, 0);
            e.mtl.set_buf(enc, e.sub_out, 0, 1);
            e.mtl.set_buf(enc, lw.post_attn_norm, 0, 2);
            e.mtl.set_buf(enc, lw.pre_ffn_norm, 0, 3);
            e.mtl.set_buf(enc, e.x_norm, 0, 4);
            e.mtl.set_buf(enc, e.x_gsum, 0, 5);
            e.mtl.set_bytes(enc, &np, sizeof(np), 6);
            e.mtl.set_buf(enc, lw.post_attn_norm, 0, 7);
            e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
        });
        time_stage(6, [&](id<MTLComputeCommandEncoder> enc) {
            e.encode_fq4_linear(enc, lw.mlp_gu, e.x_norm, 0, e.x_gsum, 0, e.mlp_gu, 0, m, 0, 0, nil, 0, true);
        });
        time_stage(7, [&](id<MTLComputeCommandEncoder> enc) {
            SwiGluParams sp{I};
            uint32_t sw_tgs = ((I >> 8) + 7u) >> 3;
            e.mtl.set_pso(enc, PSO_SWIGLU_BF16_GSUM);
            e.mtl.set_buf(enc, e.mlp_gu, 0, 0);
            e.mtl.set_buf(enc, e.x_norm, 0, 1);
            e.mtl.set_buf(enc, e.x_gsum, 0, 2);
            e.mtl.set_bytes(enc, &sp, sizeof(sp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake(sw_tgs, m, 1), MTLSizeMake(256, 1, 1));
        });
        time_stage(8, [&](id<MTLComputeCommandEncoder> enc) {
            e.encode_fq4_linear(enc, lw.mlp_dn, e.x_norm, 0, e.x_gsum, 0, e.sub_out, 0, m, 0, 0, nil, 0, true);
        });
        time_stage(9, [&](id<MTLComputeCommandEncoder> enc) {
            id<MTLBuffer> next_w = (l + 1u < n_layers) ? e.layers[l + 1u].input_norm : e.final_norm;
            uint32_t norm_last_only = (l + 1u == n_layers && m > 64u) ? 1u : 0u;
            const bool do_cvec = e.cvec.ready && (e.cvec.scale != 0.0f) && (l < e.cvec.mask.size()) && (e.cvec.mask[l] != 0u);
            NormParams np{H, m, e.desc.post_norm_eps, e.desc.rms_norm_eps, 1u, norm_last_only, do_cvec ? e.cvec.scale : 0.0f};
            e.mtl.set_pso(enc, PSO_POSTNORM_RES_PRENORM_GSUM);
            e.mtl.set_buf(enc, e.h_res, 0, 0);
            e.mtl.set_buf(enc, e.sub_out, 0, 1);
            e.mtl.set_buf(enc, lw.post_ffn_norm, 0, 2);
            e.mtl.set_buf(enc, next_w, 0, 3);
            e.mtl.set_buf(enc, e.x_norm, 0, 4);
            e.mtl.set_buf(enc, e.x_gsum, 0, 5);
            e.mtl.set_bytes(enc, &np, sizeof(np), 6);
            if (do_cvec) {
                e.mtl.set_buf(enc, e.cvec.dirs, size_t(l) * size_t(H) * 4u, 7);
            } else {
                e.mtl.set_buf(enc, lw.post_ffn_norm, 0, 7);
            }
            e.mtl.disp_tg(enc, MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
        });
    }

    const uint32_t lm_m = (m <= 64u) ? m : 1u;
    time_stage(10, [&](id<MTLComputeCommandEncoder> enc) {
        e.encode_lm_head_topk(
            enc, e.x_norm, 0, e.x_gsum, 0,
            e.tk_part_v, e.tk_part_i, e.tk_val, e.tk_id,
            lm_m, TOPK_EXCHANGE, e.desc.output_multiplier, e.desc.final_logit_softcapping
        );
    });

    double tot = 0.0;
    for (int i = 0; i < 11; ++i) {
        out_ms[i] = float(acc[i]);
        tot += acc[i];
    }
    out_ms[11] = float(tot);
    return 0;
}

// ---- DFlash-2 ----

int mgx_metal_dflash_init(
    MgxMetalHandle* h,
    const MgxDFlashDesc* desc,
    const uint32_t* fc_qw,
    const uint32_t* fc_so,
    const uint32_t* fc_so_gm,
    const float* hidden_norm,
    const float* final_norm,
    const uint16_t* sel_hproj_bf16,
    const uint16_t* sel_pred_bf16,
    const uint16_t* sel_succ_bf16,
    const uint16_t* mask_emb_bf16
) {
    auto& e = h->eng;
    auto& df = e.df;
    df.desc = *desc;
    const size_t H = size_t(desc->hidden_size);
    const size_t I = size_t(desc->intermediate_size);
    const size_t Q = size_t(desc->num_attention_heads * desc->head_dim);
    const size_t KV = size_t(desc->num_key_value_heads * desc->head_dim);
    const size_t V = size_t(desc->vocab_size);

    size_t fc_qw_b = H * (5u * H / 8u) * 4u;
    size_t fc_so_b = H * (5u * H / 256u) * 4u;
    df.fc.qw        = e.mtl.upload_fq4_nax(fc_qw, uint32_t(H), uint32_t(5u * H));
    df.fc.sc_off    = nil;
    df.fc.sc_off_gm = e.mtl.upload_private_ro(fc_so_gm, fc_so_b);
    df.fc.n = int32_t(H);
    df.fc.k = int32_t(5u * H);

    df.hidden_norm = e.mtl.upload_private_ro(hidden_norm, H * 4u);
    df.final_norm  = e.mtl.upload_private_ro(final_norm,  H * 4u);
    df.sel_hproj   = e.mtl.upload_private_ro(sel_hproj_bf16, 256u * H * 2u);
    df.sel_pred    = e.mtl.upload_private_ro(sel_pred_bf16,  V * 256u * 2u);
    df.sel_succ    = e.mtl.upload_private_ro(sel_succ_bf16,  V * 256u * 2u);
    df.mask_emb    = e.mtl.upload_private_ro(mask_emb_bf16,  H * 2u);
    df.anchor_emb  = e.mtl.alloc_shared(H * 2u);

    df.vram_bytes = fc_qw_b + fc_so_b + 2u * H * 4u + 256u * H * 2u + 2u * V * 256u * 2u + H * 2u;
    df.layers.resize(desc->num_hidden_layers);

    const size_t max_k = std::max(H, I);
    df.ctx_gsum   = e.mtl.alloc_private_rw(MAX_CHUNK_M * (5u * H / 256u) * 4u);
    df.ctx_h      = e.mtl.alloc_private_rw(MAX_CHUNK_M * H * 2u);
    df.ctx_h_norm = e.mtl.alloc_private_rw(MAX_CHUNK_M * H * 2u);
    df.ctx_h_gsum = e.mtl.alloc_private_rw(MAX_CHUNK_M * (H / 256u) * 4u);
    df.ctx_kv     = e.mtl.alloc_private_rw(MAX_CHUNK_M * 2u * KV * 2u);

    df.res        = e.mtl.alloc_private_rw((DFLASH_BLK + 1u) * H * 2u);
    df.x_norm     = e.mtl.alloc_private_rw((DFLASH_BLK + 1u) * H * 2u);
    df.x_act      = e.mtl.alloc_private_rw((DFLASH_BLK + 1u) * max_k * 2u);
    df.x_gsum     = e.mtl.alloc_private_rw((DFLASH_BLK + 1u) * (max_k / 256u) * 4u);
    df.conv_coeff = e.mtl.alloc_private_rw(DFLASH_BLK * 4u * (H / 16u) * 4u);
    df.qkv_blk    = e.mtl.alloc_private_rw(DFLASH_BLK * (Q + 2u * KV) * 2u);
    df.q_rot      = e.mtl.alloc_private_rw(DFLASH_BLK * Q * 2u);
    df.k_blk      = e.mtl.alloc_private_rw(64u * KV * 2u);
    df.v_blk      = e.mtl.alloc_private_rw(64u * KV * 2u);
    @autoreleasepool {
        id<MTLCommandBuffer> zcb = [e.mtl.queue commandBuffer];
        id<MTLBlitCommandEncoder> zbl = [zcb blitCommandEncoder];
        [zbl fillBuffer:df.k_blk range:NSMakeRange(0, 64u * KV * 2u) value:0];
        [zbl fillBuffer:df.v_blk range:NSMakeRange(0, 64u * KV * 2u) value:0];
        [zbl endEncoding];
        [zcb commit];
        [zcb waitUntilCompleted];
    }
    df.part_o     = e.mtl.alloc_private_rw(DFLASH_BLK * size_t(desc->num_attention_heads) * DFLASH_SPLITS * 128u * 4u);
    df.part_ml    = e.mtl.alloc_private_rw(DFLASH_BLK * size_t(desc->num_attention_heads) * DFLASH_SPLITS * 2u * 4u);
    df.sub_out    = e.mtl.alloc_private_rw(DFLASH_BLK * H * 2u);
    df.mlp_gu_out = e.mtl.alloc_private_rw(DFLASH_BLK * 2u * I * 2u);
    df.tk_part_v  = e.mtl.alloc_private_rw(DFLASH_SLOTS * LM_HEAD_CTAS * 4u * 4u);
    df.tk_part_i  = e.mtl.alloc_private_rw(DFLASH_SLOTS * LM_HEAD_CTAS * 4u * 4u);
    df.cand_v     = e.mtl.alloc_shared(DFLASH_SLOTS * DFLASH_TOPK * 4u);
    df.cand_i     = e.mtl.alloc_shared(DFLASH_SLOTS * DFLASH_TOPK * 4u);
    df.proj_h     = e.mtl.alloc_private_rw(DFLASH_SLOTS * 256u * 4u);
    df.scores     = e.mtl.alloc_shared(DFLASH_SLOTS * DFLASH_TOPK * DFLASH_TOPK * 4u);
    df.ready = true;
    return 0;
}

int mgx_metal_dflash_set_layer(
    MgxMetalHandle* h,
    int32_t layer,
    const float* in_norm,
    const float* post_norm,
    const float* q_norm,
    const float* k_norm,
    const uint16_t* attn_base_bf16,
    const uint16_t* attn_kproj_bf16,
    const uint16_t* mlp_base_bf16,
    const uint16_t* mlp_kproj_bf16,
    const uint32_t* qkv_qw,
    const uint32_t* qkv_so,
    const uint32_t* qkv_so_gm,
    const uint32_t* kv_so_gm,
    const uint32_t* o_qw,
    const uint32_t* o_so,
    const uint32_t* o_so_gm,
    const uint32_t* gu_qw,
    const uint32_t* gu_so,
    const uint32_t* gu_so_gm,
    const uint32_t* dn_qw,
    const uint32_t* dn_so,
    const uint32_t* dn_so_gm
) {
    auto& e = h->eng;
    auto& df = e.df;
    auto& dl = df.layers[layer];
    const size_t H = size_t(df.desc.hidden_size);
    const size_t I = size_t(df.desc.intermediate_size);
    const size_t Q = size_t(df.desc.num_attention_heads * df.desc.head_dim);
    const size_t KV = size_t(df.desc.num_key_value_heads * df.desc.head_dim);
    const size_t ng4 = 4u * (H / 16u);

    dl.in_norm    = e.mtl.upload_private_ro(in_norm,   H * 4u);
    dl.post_norm  = e.mtl.upload_private_ro(post_norm, H * 4u);
    dl.q_norm     = e.mtl.upload_private_ro(q_norm,    128u * 4u);
    dl.k_norm     = e.mtl.upload_private_ro(k_norm,    128u * 4u);
    dl.attn_base  = e.mtl.upload_private_ro(attn_base_bf16,  4u * H * 2u);
    dl.attn_kproj = e.mtl.upload_private_ro(attn_kproj_bf16, ng4 * H * 2u);
    dl.mlp_base   = e.mtl.upload_private_ro(mlp_base_bf16,   4u * H * 2u);
    dl.mlp_kproj  = e.mtl.upload_private_ro(mlp_kproj_bf16,  ng4 * H * 2u);

    auto up_fq4 = [&](Fq4Buf& dst, const uint32_t* qw, const uint32_t* so, const uint32_t* sog, size_t n, size_t k) {
        (void)so;
        size_t qw_b = n * (k / 8u) * 4u;
        size_t so_b = n * (k / 256u) * 4u;
        dst.qw        = e.mtl.upload_fq4_nax(qw, uint32_t(n), uint32_t(k));
        dst.sc_off    = nil;
        dst.sc_off_gm = e.mtl.upload_private_ro(sog, so_b);
        dst.n = int32_t(n);
        dst.k = int32_t(k);
        df.vram_bytes += qw_b + so_b;
    };
    up_fq4(dl.qkv_proj, qkv_qw, qkv_so, qkv_so_gm, Q + 2u * KV, H);
    size_t kv_so_b = (H / 256u) * (2u * KV) * 4u;
    dl.kv_sc_off_gm = e.mtl.upload_private_ro(kv_so_gm, kv_so_b);
    up_fq4(dl.o_proj, o_qw, o_so, o_so_gm, H, Q);
    up_fq4(dl.mlp_gu, gu_qw, gu_so, gu_so_gm, 2u * I, H);
    up_fq4(dl.mlp_dn, dn_qw, dn_so, dn_so_gm, H, I);

    size_t ring_b = size_t(df.desc.swa_ring_cap) * KV * 2u;
    dl.k_ring = e.mtl.alloc_private_rw(ring_b);
    dl.v_ring = e.mtl.alloc_private_rw(ring_b);
    df.vram_bytes += 2u * H * 4u + 2u * 128u * 4u + 2u * (4u * H * 2u + ng4 * H * 2u) + kv_so_b + 2u * ring_b;
    return 0;
}

uint64_t mgx_metal_dflash_vram_bytes(const MgxMetalHandle* h) {
    return h->eng.df.vram_bytes;
}

int mgx_metal_dflash_commit_ctx(
    MgxMetalHandle* h,
    int32_t n_tokens,
    int32_t start_pos
) {
    auto& e = h->eng;
    if (!e.df.ready || n_tokens <= 0) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        e.encode_dflash_commit_seq(enc, uint32_t(n_tokens), uint32_t(start_pos));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return 0;
}

int mgx_metal_dflash_draft(
    MgxMetalHandle* h,
    const uint16_t* anchor_emb_bf16,
    int32_t anchor_id,
    int32_t ctx_len,
    int32_t* out_cand_ids,
    float* out_scores
) {
    auto& e = h->eng;
    auto& df = e.df;
    const uint32_t H = uint32_t(df.desc.hidden_size);
    const uint32_t I = uint32_t(df.desc.intermediate_size);
    const uint32_t n_q = uint32_t(df.desc.num_attention_heads);
    const uint32_t n_kv = uint32_t(df.desc.num_key_value_heads);
    const uint32_t ng4 = 4u * (H / 16u); // 1664
    const NSUInteger side1_off = NSUInteger(2u * H * 2u);

    std::memcpy([df.anchor_emb contents], anchor_emb_bf16, size_t(H) * 2u);

    static const bool prof_df = (std::getenv("MGX_PROFILE_DFLASH") != nullptr);
    static bool prof_df_printed = false;
    if (prof_df && !prof_df_printed) {
        prof_df_printed = true;
        double ts[12] = {0};
        auto tm = [&](int idx, auto&& fn) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ts[idx] += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            }
        };
        DFlashParams p0{}; p0.H = H; p0.eps = df.desc.rms_norm_eps;
        tm(0, [&](id<MTLComputeCommandEncoder> enc) {
            e.mtl.set_pso(enc, PSO_DF_INIT_BLOCK_RES);
            e.mtl.set_buf(enc, df.anchor_emb, 0, 0); e.mtl.set_buf(enc, df.mask_emb, 0, 1);
            e.mtl.set_buf(enc, df.res, 0, 2); e.mtl.set_bytes(enc, &p0, sizeof(p0), 3);
            e.mtl.disp_tg(enc, MTLSizeMake((H / 4u + 255u) / 256u, DFLASH_BLK, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);
            e.mtl.set_pso(enc, PSO_DF_RMSNORM_BF16);
            e.mtl.set_buf(enc, df.res, 0, 0); e.mtl.set_buf(enc, df.layers[0].in_norm, 0, 1);
            e.mtl.set_buf(enc, df.x_norm, 0, 2); e.mtl.set_bytes(enc, &p0, sizeof(p0), 3);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
        });
        for (size_t l = 0; l < df.layers.size(); ++l) {
            const auto& dl = df.layers[l];
            DFlashParams kp{}; kp.M = DFLASH_BLK; kp.N = ng4; kp.K = H;
            tm(1, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
                e.mtl.set_buf(enc, df.x_norm, 0, 0); e.mtl.set_buf(enc, dl.attn_kproj, 0, 1);
                e.mtl.set_buf(enc, df.conv_coeff, 0, 2); e.mtl.set_bytes(enc, &kp, sizeof(kp), 3);
                e.mtl.disp_tg(enc, MTLSizeMake((ng4 + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            });
            tm(2, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_CONV_PREPARE_BF16_GSUM);
                e.mtl.set_buf(enc, df.x_norm, 0, 0); e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
                e.mtl.set_buf(enc, dl.attn_base, 0, 2); e.mtl.set_buf(enc, df.x_act, 0, 3);
                e.mtl.set_buf(enc, df.x_gsum, 0, 4); e.mtl.set_bytes(enc, &p0, sizeof(p0), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            });
            tm(3, [&](id<MTLComputeCommandEncoder> enc) {
                e.encode_fq4_linear(enc, dl.qkv_proj, df.x_act, 0, df.x_gsum, 0, df.qkv_blk, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            });
            DFlashParams ap{}; ap.n_q = n_q; ap.n_kv = n_kv; ap.pos = uint32_t(ctx_len);
            ap.ring_cap = uint32_t(df.desc.swa_ring_cap); ap.swa = uint32_t(df.desc.sliding_window);
            ap.n_splits = DFLASH_SPLITS; ap.eps = df.desc.rms_norm_eps; ap.rope_theta = 500000.0f; ap.scale = df.desc.attn_scale;
            tm(4, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_BLOCK_QK_NORM_ROPE_BF16);
                e.mtl.set_buf(enc, df.qkv_blk, 0, 0); e.mtl.set_buf(enc, dl.q_norm, 0, 1);
                e.mtl.set_buf(enc, dl.k_norm, 0, 2); e.mtl.set_buf(enc, df.q_rot, 0, 3);
                e.mtl.set_buf(enc, df.k_blk, 0, 4); e.mtl.set_buf(enc, df.v_blk, 0, 5);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 6);
                e.mtl.disp_tg(enc, MTLSizeMake(n_q + n_kv, DFLASH_BLK, 1), MTLSizeMake(128, 1, 1));
                e.mtl.barrier(enc);
                e.mtl.set_pso(enc, PSO_DF_BIDIR_ATTN_SPLITKV);
                e.mtl.set_buf(enc, df.q_rot, 0, 0); e.mtl.set_buf(enc, dl.k_ring, 0, 1);
                e.mtl.set_buf(enc, dl.v_ring, 0, 2); e.mtl.set_buf(enc, df.k_blk, 0, 3);
                e.mtl.set_buf(enc, df.v_blk, 0, 4); e.mtl.set_buf(enc, df.part_o, 0, 5);
                e.mtl.set_buf(enc, df.part_ml, 0, 6); e.mtl.set_bytes(enc, &ap, sizeof(ap), 7);
                e.mtl.disp_tg(enc, MTLSizeMake(n_kv, DFLASH_SPLITS, 2u), MTLSizeMake(128, 1, 1));
                e.mtl.barrier(enc);
                e.mtl.set_pso(enc, PSO_DF_ATTN_MERGE_BF16_GSUM);
                e.mtl.set_buf(enc, df.part_o, 0, 0); e.mtl.set_buf(enc, df.part_ml, 0, 1);
                e.mtl.set_buf(enc, df.x_act, 0, 2); e.mtl.set_buf(enc, df.x_gsum, 0, 3);
                e.mtl.set_bytes(enc, &ap, sizeof(ap), 4);
                e.mtl.disp_tg(enc, MTLSizeMake(n_q / 2u, DFLASH_BLK, 1), MTLSizeMake(64, 1, 1));
            });
            tm(5, [&](id<MTLComputeCommandEncoder> enc) {
                e.encode_fq4_linear(enc, dl.o_proj, df.x_act, 0, df.x_gsum, 0, df.sub_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            });
            tm(6, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_CONV_FINISH_ADD_RMSNORM);
                e.mtl.set_buf(enc, df.sub_out, 0, 0); e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
                e.mtl.set_buf(enc, dl.attn_base, side1_off, 2); e.mtl.set_buf(enc, df.res, 0, 3);
                e.mtl.set_buf(enc, dl.post_norm, 0, 4); e.mtl.set_buf(enc, df.x_norm, 0, 5);
                e.mtl.set_buf(enc, df.x_gsum, 0, 6); e.mtl.set_bytes(enc, &p0, sizeof(p0), 7);
                e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            });
            tm(1, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
                e.mtl.set_buf(enc, df.x_norm, 0, 0); e.mtl.set_buf(enc, dl.mlp_kproj, 0, 1);
                e.mtl.set_buf(enc, df.conv_coeff, 0, 2); e.mtl.set_bytes(enc, &kp, sizeof(kp), 3);
                e.mtl.disp_tg(enc, MTLSizeMake((ng4 + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            });
            tm(2, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_CONV_PREPARE_BF16_GSUM);
                e.mtl.set_buf(enc, df.x_norm, 0, 0); e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
                e.mtl.set_buf(enc, dl.mlp_base, 0, 2); e.mtl.set_buf(enc, df.x_act, 0, 3);
                e.mtl.set_buf(enc, df.x_gsum, 0, 4); e.mtl.set_bytes(enc, &p0, sizeof(p0), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            });
            tm(7, [&](id<MTLComputeCommandEncoder> enc) {
                e.encode_fq4_linear(enc, dl.mlp_gu, df.x_act, 0, df.x_gsum, 0, df.mlp_gu_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            });
            tm(8, [&](id<MTLComputeCommandEncoder> enc) {
                SwiGluParams sp{I}; uint32_t sw_tgs = ((I >> 8) + 7u) >> 3;
                e.mtl.set_pso(enc, PSO_SWIGLU_BF16_GSUM);
                e.mtl.set_buf(enc, df.mlp_gu_out, 0, 0); e.mtl.set_buf(enc, df.x_act, 0, 1);
                e.mtl.set_buf(enc, df.x_gsum, 0, 2); e.mtl.set_bytes(enc, &sp, sizeof(sp), 3);
                e.mtl.disp_tg(enc, MTLSizeMake(sw_tgs, DFLASH_BLK, 1), MTLSizeMake(256, 1, 1));
            });
            tm(9, [&](id<MTLComputeCommandEncoder> enc) {
                e.encode_fq4_linear(enc, dl.mlp_dn, df.x_act, 0, df.x_gsum, 0, df.sub_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            });
            const bool is_last = (l + 1 == df.layers.size());
            id<MTLBuffer> next_w = is_last ? df.final_norm : df.layers[l + 1].in_norm;
            DFlashParams pf = p0; pf.flag = is_last ? 1u : 0u;
            tm(6, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_DF_CONV_FINISH_ADD_RMSNORM);
                e.mtl.set_buf(enc, df.sub_out, 0, 0); e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
                e.mtl.set_buf(enc, dl.mlp_base, side1_off, 2); e.mtl.set_buf(enc, df.res, 0, 3);
                e.mtl.set_buf(enc, next_w, 0, 4); e.mtl.set_buf(enc, df.x_norm, 0, 5);
                e.mtl.set_buf(enc, df.x_gsum, 0, 6); e.mtl.set_bytes(enc, &pf, sizeof(pf), 7);
                e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            });
        }
        const NSUInteger slots_off = NSUInteger(H * 2u);
        const NSUInteger slots_gs_off = NSUInteger((H / 256u) * 4u);
        tm(10, [&](id<MTLComputeCommandEncoder> enc) {
            DFlashParams hp{}; hp.M = DFLASH_SLOTS; hp.N = 256u; hp.K = H;
            e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
            e.mtl.set_buf(enc, df.x_norm, slots_off, 0); e.mtl.set_buf(enc, df.sel_hproj, 0, 1);
            e.mtl.set_buf(enc, df.proj_h, 0, 2); e.mtl.set_bytes(enc, &hp, sizeof(hp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake(256u / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            e.encode_lm_head_topk(enc, df.x_norm, slots_off, df.x_gsum, slots_gs_off,
                                  df.tk_part_v, df.tk_part_i, df.cand_v, df.cand_i, DFLASH_SLOTS, DFLASH_TOPK, 1.0f, 0.0f);
        });
        tm(11, [&](id<MTLComputeCommandEncoder> enc) {
            DFlashParams selp{}; selp.flag = uint32_t(anchor_id);
            e.mtl.set_pso(enc, PSO_DF_SELECTOR_SCORES);
            e.mtl.set_buf(enc, df.sel_pred, 0, 0); e.mtl.set_buf(enc, df.sel_succ, 0, 1);
            e.mtl.set_buf(enc, df.proj_h, 0, 2); e.mtl.set_buf(enc, df.cand_i, 0, 3);
            e.mtl.set_buf(enc, df.cand_v, 0, 4); e.mtl.set_buf(enc, df.scores, 0, 5);
            e.mtl.set_bytes(enc, &selp, sizeof(selp), 6);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_SLOTS, DFLASH_TOPK, 1), MTLSizeMake(256, 1, 1));
        });
        double tot = 0; for (int i = 0; i < 12; ++i) tot += ts[i];
        std::fprintf(stderr,
            "--- DFlash-2 Profile (ctx=%d) ---\n"
            "  init=%.3f kproj(10x)=%.3f conv_p=%.3f qkv=%.3f attn=%.3f o=%.3f conv_f=%.3f gu=%.3f swiglu=%.3f dn=%.3f lm=%.3f sel=%.3f TOTAL=%.3f ms\n",
            ctx_len, ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7], ts[8], ts[9], ts[10], ts[11], tot);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. Initialize 16-slot residual (slot 0 = anchor_emb, slots 1..15 = mask_emb) + layer 0 input_norm
        DFlashParams p0{};
        p0.H = H; p0.eps = df.desc.rms_norm_eps;
        e.mtl.set_pso(enc, PSO_DF_INIT_BLOCK_RES);
        e.mtl.set_buf(enc, df.anchor_emb, 0, 0);
        e.mtl.set_buf(enc, df.mask_emb, 0, 1);
        e.mtl.set_buf(enc, df.res, 0, 2);
        e.mtl.set_bytes(enc, &p0, sizeof(p0), 3);
        e.mtl.disp_tg(enc, MTLSizeMake((H / 4u + 255u) / 256u, DFLASH_BLK, 1), MTLSizeMake(256, 1, 1));
        e.mtl.barrier(enc);

        e.mtl.set_pso(enc, PSO_DF_RMSNORM_BF16);
        e.mtl.set_buf(enc, df.res, 0, 0);
        e.mtl.set_buf(enc, df.layers[0].in_norm, 0, 1);
        e.mtl.set_buf(enc, df.x_norm, 0, 2);
        e.mtl.set_bytes(enc, &p0, sizeof(p0), 3);
        e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
        e.mtl.barrier(enc);

        // 2. All 5 bidirectional DFlash-2 layers in ONE single command buffer!
        for (size_t l = 0; l < df.layers.size(); ++l) {
            const auto& dl = df.layers[l];

            // 2a. Attention dynamic conv coefficients [16, 1664] via Metal 4.1 NAX 16x64x32
            DFlashParams kp{}; kp.M = DFLASH_BLK; kp.N = ng4; kp.K = H;
            e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
            e.mtl.set_buf(enc, df.x_norm, 0, 0);
            e.mtl.set_buf(enc, dl.attn_kproj, 0, 1);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 2);
            e.mtl.set_bytes(enc, &kp, sizeof(kp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake((ng4 + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            // 2b. Attention conv prepare (side=0) -> x_act
            e.mtl.set_pso(enc, PSO_DF_CONV_PREPARE_BF16_GSUM);
            e.mtl.set_buf(enc, df.x_norm, 0, 0);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
            e.mtl.set_buf(enc, dl.attn_base, 0, 2);
            e.mtl.set_buf(enc, df.x_act, 0, 3);
            e.mtl.set_buf(enc, df.x_gsum, 0, 4);
            e.mtl.set_bytes(enc, &p0, sizeof(p0), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            // 2c. QKV proj (M=16 NAX) -> Block QK-norm + RoPE -> Split-KV Bidir Attn -> Merge -> o_proj
            e.encode_fq4_linear(enc, dl.qkv_proj, df.x_act, 0, df.x_gsum, 0, df.qkv_blk, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            e.mtl.barrier(enc);

            DFlashParams ap{};
            ap.n_q = n_q; ap.n_kv = n_kv; ap.pos = uint32_t(ctx_len);
            ap.ring_cap = uint32_t(df.desc.swa_ring_cap);
            ap.swa = uint32_t(df.desc.sliding_window);
            ap.n_splits = DFLASH_SPLITS;
            ap.eps = df.desc.rms_norm_eps;
            ap.rope_theta = 500000.0f;
            ap.scale = df.desc.attn_scale;

            e.mtl.set_pso(enc, PSO_DF_BLOCK_QK_NORM_ROPE_BF16);
            e.mtl.set_buf(enc, df.qkv_blk, 0, 0);
            e.mtl.set_buf(enc, dl.q_norm, 0, 1);
            e.mtl.set_buf(enc, dl.k_norm, 0, 2);
            e.mtl.set_buf(enc, df.q_rot, 0, 3);
            e.mtl.set_buf(enc, df.k_blk, 0, 4);
            e.mtl.set_buf(enc, df.v_blk, 0, 5);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 6);
            e.mtl.disp_tg(enc, MTLSizeMake(n_q + n_kv, DFLASH_BLK, 1), MTLSizeMake(128, 1, 1));
            e.mtl.barrier(enc);

            e.mtl.set_pso(enc, PSO_DF_BIDIR_ATTN_SPLITKV);
            e.mtl.set_buf(enc, df.q_rot, 0, 0);
            e.mtl.set_buf(enc, dl.k_ring, 0, 1);
            e.mtl.set_buf(enc, dl.v_ring, 0, 2);
            e.mtl.set_buf(enc, df.k_blk, 0, 3);
            e.mtl.set_buf(enc, df.v_blk, 0, 4);
            e.mtl.set_buf(enc, df.part_o, 0, 5);
            e.mtl.set_buf(enc, df.part_ml, 0, 6);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 7);
            e.mtl.disp_tg(enc, MTLSizeMake(n_kv, DFLASH_SPLITS, 2u), MTLSizeMake(128, 1, 1));
            e.mtl.barrier(enc);

            e.mtl.set_pso(enc, PSO_DF_ATTN_MERGE_BF16_GSUM);
            e.mtl.set_buf(enc, df.part_o, 0, 0);
            e.mtl.set_buf(enc, df.part_ml, 0, 1);
            e.mtl.set_buf(enc, df.x_act, 0, 2);
            e.mtl.set_buf(enc, df.x_gsum, 0, 3);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 4);
            e.mtl.disp_tg(enc, MTLSizeMake(n_q / 2u, DFLASH_BLK, 1), MTLSizeMake(64, 1, 1));
            e.mtl.barrier(enc);

            e.encode_fq4_linear(enc, dl.o_proj, df.x_act, 0, df.x_gsum, 0, df.sub_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            e.mtl.barrier(enc);

            // 2d. Attention conv finish (side=1) + residual add + post_attention_layernorm -> x_norm
            e.mtl.set_pso(enc, PSO_DF_CONV_FINISH_ADD_RMSNORM);
            e.mtl.set_buf(enc, df.sub_out, 0, 0);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
            e.mtl.set_buf(enc, dl.attn_base, side1_off, 2);
            e.mtl.set_buf(enc, df.res, 0, 3);
            e.mtl.set_buf(enc, dl.post_norm, 0, 4);
            e.mtl.set_buf(enc, df.x_norm, 0, 5);
            e.mtl.set_buf(enc, df.x_gsum, 0, 6);
            e.mtl.set_bytes(enc, &p0, sizeof(p0), 7);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            // 2e. MLP dynamic conv coefficients + prepare -> mlp_gu -> SwiGLU -> mlp_dn
            e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
            e.mtl.set_buf(enc, df.x_norm, 0, 0);
            e.mtl.set_buf(enc, dl.mlp_kproj, 0, 1);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 2);
            e.mtl.set_bytes(enc, &kp, sizeof(kp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake((ng4 + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            e.mtl.set_pso(enc, PSO_DF_CONV_PREPARE_BF16_GSUM);
            e.mtl.set_buf(enc, df.x_norm, 0, 0);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
            e.mtl.set_buf(enc, dl.mlp_base, 0, 2);
            e.mtl.set_buf(enc, df.x_act, 0, 3);
            e.mtl.set_buf(enc, df.x_gsum, 0, 4);
            e.mtl.set_bytes(enc, &p0, sizeof(p0), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            e.encode_fq4_linear(enc, dl.mlp_gu, df.x_act, 0, df.x_gsum, 0, df.mlp_gu_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            e.mtl.barrier(enc);

            SwiGluParams sp{I};
            uint32_t sw_tgs = ((I >> 8) + 7u) >> 3;
            e.mtl.set_pso(enc, PSO_SWIGLU_BF16_GSUM);
            e.mtl.set_buf(enc, df.mlp_gu_out, 0, 0);
            e.mtl.set_buf(enc, df.x_act, 0, 1);
            e.mtl.set_buf(enc, df.x_gsum, 0, 2);
            e.mtl.set_bytes(enc, &sp, sizeof(sp), 3);
            e.mtl.disp_tg(enc, MTLSizeMake(sw_tgs, DFLASH_BLK, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            e.encode_fq4_linear(enc, dl.mlp_dn, df.x_act, 0, df.x_gsum, 0, df.sub_out, 0, DFLASH_BLK, 0, 0, nil, 0, true);
            e.mtl.barrier(enc);

            // 2f. MLP conv finish (side=1) + residual add + NEXT input_norm (or final_norm + x_gsum!)
            const bool is_last = (l + 1 == df.layers.size());
            id<MTLBuffer> next_w = is_last ? df.final_norm : df.layers[l + 1].in_norm;
            DFlashParams pf = p0;
            pf.flag = is_last ? 1u : 0u;
            e.mtl.set_pso(enc, PSO_DF_CONV_FINISH_ADD_RMSNORM);
            e.mtl.set_buf(enc, df.sub_out, 0, 0);
            e.mtl.set_buf(enc, df.conv_coeff, 0, 1);
            e.mtl.set_buf(enc, dl.mlp_base, side1_off, 2);
            e.mtl.set_buf(enc, df.res, 0, 3);
            e.mtl.set_buf(enc, next_w, 0, 4);
            e.mtl.set_buf(enc, df.x_norm, 0, 5);
            e.mtl.set_buf(enc, df.x_gsum, 0, 6);
            e.mtl.set_bytes(enc, &pf, sizeof(pf), 7);
            e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_BLK, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);
        }

        // 3. Exact Fused Top-16 Target LM Head on slots 1..15 CONCURRENTLY with CandidateSelector hidden_proj!
        const NSUInteger slots_off = NSUInteger(H * 2u);
        const NSUInteger slots_gs_off = NSUInteger((H / 256u) * 4u);
        DFlashParams hp{}; hp.M = DFLASH_SLOTS; hp.N = 256u; hp.K = H;
        e.mtl.set_pso(enc, PSO_DF_BF16_GEMM_NAX_16x64_F32);
        e.mtl.set_buf(enc, df.x_norm, slots_off, 0);
        e.mtl.set_buf(enc, df.sel_hproj, 0, 1);
        e.mtl.set_buf(enc, df.proj_h, 0, 2);
        e.mtl.set_bytes(enc, &hp, sizeof(hp), 3);
        e.mtl.disp_tg(enc, MTLSizeMake(256u / 16u, 1, 1), MTLSizeMake(256, 1, 1));

        e.encode_lm_head_topk(
            enc, df.x_norm, slots_off, df.x_gsum, slots_gs_off,
            df.tk_part_v, df.tk_part_i, df.cand_v, df.cand_i,
            DFLASH_SLOTS, DFLASH_TOPK, 1.0f, 0.0f
        );
        e.mtl.barrier(enc);

        // 4. CandidateSelector 15x16x16 bilinear transition lattice!
        DFlashParams selp{}; selp.flag = uint32_t(anchor_id);
        e.mtl.set_pso(enc, PSO_DF_SELECTOR_SCORES);
        e.mtl.set_buf(enc, df.sel_pred, 0, 0);
        e.mtl.set_buf(enc, df.sel_succ, 0, 1);
        e.mtl.set_buf(enc, df.proj_h, 0, 2);
        e.mtl.set_buf(enc, df.cand_i, 0, 3);
        e.mtl.set_buf(enc, df.cand_v, 0, 4);
        e.mtl.set_buf(enc, df.scores, 0, 5);
        e.mtl.set_bytes(enc, &selp, sizeof(selp), 6);
        e.mtl.disp_tg(enc, MTLSizeMake(DFLASH_SLOTS, DFLASH_TOPK, 1), MTLSizeMake(256, 1, 1));

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "[mgx-metal] dflash draft CB error: %s\n",
                         [[[cb error] localizedDescription] UTF8String]);
            return -1;
        }
    }

    std::memcpy(out_cand_ids, [df.cand_i contents], DFLASH_SLOTS * DFLASH_TOPK * 4u);
    std::memcpy(out_scores,   [df.scores contents], DFLASH_SLOTS * DFLASH_TOPK * DFLASH_TOPK * 4u);
    return 0;
}

// ========================== Vision Tower (Metal 4.1 NAX) ==========================

static void ensure_vision_scratch(Engine& e, uint32_t n_pad, uint32_t tok_pad, uint32_t n_tiles) {
    auto& v = e.vis;
    const size_t D  = size_t(v.desc.hidden_size);           // 1536
    const size_t I  = size_t(v.desc.intermediate_size);     // 8960
    const size_t OH = size_t(v.desc.out_hidden_size);       // 6144
    const size_t PH = size_t(v.desc.projector_hidden_size); // 4096
    const size_t TH = size_t(v.desc.text_hidden_size);      // 6656

    bool zero_priv = false;
    std::vector<id<MTLBuffer>> to_zero;
    auto alloc_priv_z = [&](size_t bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [e.mtl.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        to_zero.push_back(b);
        return b;
    };
    auto alloc_sh = [&](size_t bytes) -> id<MTLBuffer> {
        return [e.mtl.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };

    if (n_pad > v.cap_n_pad) {
        v.cap_n_pad   = n_pad;
        v.patches_in  = alloc_sh(size_t(n_pad) * 608u * 2u);
        v.interp_idx  = alloc_sh(size_t(n_pad) * 4u * 4u);
        v.interp_wt   = alloc_sh(size_t(n_pad) * 4u * 4u);
        v.win_idx     = alloc_sh(size_t(n_pad) * 4u);
        v.rev_idx     = alloc_sh(size_t(n_pad) * 4u);
        v.cos_sin     = alloc_sh(size_t(n_pad) * 192u * 4u);
        v.patch_out   = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.x           = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.x_norm      = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.qkv         = alloc_priv_z(size_t(n_pad) * 3u * D * 2u);
        v.q_h         = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.k_h         = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.v_h         = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.attn_out    = alloc_priv_z(size_t(n_pad) * D * 2u);
        v.ff_mid      = alloc_priv_z(size_t(n_pad) * I * 2u);
        zero_priv = true;
    }
    if (tok_pad > v.cap_tok_pad) {
        v.cap_tok_pad = tok_pad;
        v.shuffle_out = alloc_priv_z(size_t(tok_pad) * OH * 2u);
        v.ad_h1       = alloc_priv_z(size_t(tok_pad) * PH * 2u);
        v.ad_h2       = alloc_priv_z(size_t(tok_pad) * PH * 2u);
        v.emb_out     = alloc_sh(size_t(tok_pad) * TH * 2u);
        zero_priv = true;
    }
    if (n_tiles > v.cap_tiles) {
        v.cap_tiles  = n_tiles;
        v.win_tiles  = alloc_sh(size_t(n_tiles) * sizeof(MgxVisAttnTile));
        v.full_tiles = alloc_sh(size_t(n_tiles) * sizeof(MgxVisAttnTile));
    }
    if (zero_priv) {
        @autoreleasepool {
            id<MTLCommandBuffer> zcb = [e.mtl.queue commandBuffer];
            id<MTLBlitCommandEncoder> zbl = [zcb blitCommandEncoder];
            for (id<MTLBuffer> b : to_zero) {
                [zbl fillBuffer:b range:NSMakeRange(0, [b length]) value:0];
            }
            [zbl endEncoding];
            [zcb commit];
            [zcb waitUntilCompleted];
        }
    }
}

int mgx_metal_vision_init(
    MgxMetalHandle* h,
    const MgxVisionDesc* desc,
    const uint16_t* patch_img_bf16,
    const uint16_t* pos_embed_bf16,
    const float*    ln_pre_w,
    const float*    ln_pre_b,
    const float*    ln_post_w,
    const float*    ln_post_b,
    const uint16_t* adapter_fc1_bf16,
    const uint16_t* adapter_fc2_bf16,
    const uint16_t* proj_bf16
) {
    auto& e = h->eng;
    auto& v = e.vis;
    v.desc = *desc;
    v.is_full_attn.assign(desc->is_full_attn, desc->is_full_attn + desc->num_hidden_layers);
    v.layers.resize(desc->num_hidden_layers);

    const size_t D  = size_t(desc->hidden_size);
    const size_t OH = size_t(desc->out_hidden_size);
    const size_t PH = size_t(desc->projector_hidden_size);
    const size_t TH = size_t(desc->text_hidden_size);

    v.patch_img_w = e.mtl.upload_private_ro(patch_img_bf16, D * 608u * 2u);
    v.pos_embed   = e.mtl.upload_private_ro(pos_embed_bf16, 1024u * D * 2u);
    v.ln_pre_w    = e.mtl.upload_private_ro(ln_pre_w,  D * 4u);
    v.ln_pre_b    = e.mtl.upload_private_ro(ln_pre_b,  D * 4u);
    v.ln_post_w   = e.mtl.upload_private_ro(ln_post_w, D * 4u);
    v.ln_post_b   = e.mtl.upload_private_ro(ln_post_b, D * 4u);
    v.ad_fc1_w    = e.mtl.upload_private_ro(adapter_fc1_bf16, PH * OH * 2u);
    v.ad_fc2_w    = e.mtl.upload_private_ro(adapter_fc2_bf16, PH * PH * 2u);
    v.proj_w      = e.mtl.upload_private_ro(proj_bf16,        TH * PH * 2u);
    v.dummy_buf   = e.mtl.alloc_private_rw(64u);

    v.vram_bytes = (D * 608u + 1024u * D + PH * OH + PH * PH + TH * PH) * 2u + 4u * D * 4u;
    v.ready = true;
    return 0;
}

int mgx_metal_vision_set_layer(
    MgxMetalHandle* h,
    int32_t layer,
    const float*    norm1_w,
    const float*    norm1_b,
    const uint16_t* qkv_bf16,
    const float*    qkv_b,
    const uint16_t* proj_bf16,
    const float*    proj_b,
    const float*    norm2_w,
    const float*    norm2_b,
    const uint16_t* fc1_bf16,
    const float*    fc1_b,
    const uint16_t* fc2_bf16,
    const float*    fc2_b
) {
    auto& e = h->eng;
    auto& v = e.vis;
    auto& vl = v.layers[layer];
    const size_t D = size_t(v.desc.hidden_size);
    const size_t I = size_t(v.desc.intermediate_size);

    vl.norm1_w = e.mtl.upload_private_ro(norm1_w,   D * 4u);
    vl.norm1_b = e.mtl.upload_private_ro(norm1_b,   D * 4u);
    vl.qkv_w   = e.mtl.upload_private_ro(qkv_bf16,  3u * D * D * 2u);
    vl.qkv_b   = e.mtl.upload_private_ro(qkv_b,     3u * D * 4u);
    vl.proj_w  = e.mtl.upload_private_ro(proj_bf16, D * D * 2u);
    vl.proj_b  = e.mtl.upload_private_ro(proj_b,    D * 4u);
    vl.norm2_w = e.mtl.upload_private_ro(norm2_w,   D * 4u);
    vl.norm2_b = e.mtl.upload_private_ro(norm2_b,   D * 4u);
    vl.fc1_w   = e.mtl.upload_private_ro(fc1_bf16,  I * D * 2u);
    vl.fc1_b   = e.mtl.upload_private_ro(fc1_b,     I * 4u);
    vl.fc2_w   = e.mtl.upload_private_ro(fc2_bf16,  D * I * 2u);
    vl.fc2_b   = e.mtl.upload_private_ro(fc2_b,     D * 4u);

    v.vram_bytes += (4u * D * D + 2u * I * D) * 2u + (9u * D + I) * 4u;
    return 0;
}

uint64_t mgx_metal_vision_vram_bytes(const MgxMetalHandle* h) {
    return h->eng.vis.vram_bytes;
}

int mgx_metal_vision_encode(
    MgxMetalHandle* h,
    const uint16_t*       patches_bf16,
    int32_t               grid_h,
    int32_t               grid_w,
    const int32_t*        interp_idx,
    const float*          interp_wt,
    const int32_t*        win_idx,
    const int32_t*        rev_idx,
    const float*          cos_sin,
    const MgxVisAttnTile* win_tiles,
    int32_t               n_win_tiles,
    const MgxVisAttnTile* full_tiles,
    int32_t               n_full_tiles,
    uint16_t*             out_embeds_bf16,
    double*               out_ms
) {
    auto& e = h->eng;
    auto& v = e.vis;
    if (!v.ready) return -1;

    const uint32_t N       = uint32_t(grid_h * grid_w);
    const uint32_t N_pad   = (N + 127u) & ~127u;
    const uint32_t N_tok   = uint32_t((grid_h / 2) * (grid_w / 2));
    const uint32_t tok_pad = (N_tok + 127u) & ~127u;
    const uint32_t max_t   = std::max(uint32_t(n_win_tiles), uint32_t(n_full_tiles));
    ensure_vision_scratch(e, N_pad, tok_pad, max_t);

    std::memcpy([v.patches_in contents], patches_bf16, size_t(N_pad) * 608u * 2u);
    std::memcpy([v.interp_idx contents], interp_idx,   size_t(N) * 4u * 4u);
    std::memcpy([v.interp_wt  contents], interp_wt,    size_t(N) * 4u * 4u);
    std::memcpy([v.win_idx    contents], win_idx,      size_t(N) * 4u);
    std::memcpy([v.rev_idx    contents], rev_idx,      size_t(N) * 4u);
    std::memcpy([v.cos_sin    contents], cos_sin,      size_t(N) * 192u * 4u);
    std::memcpy([v.win_tiles  contents], win_tiles,    size_t(n_win_tiles) * sizeof(MgxVisAttnTile));
    std::memcpy([v.full_tiles contents], full_tiles,   size_t(n_full_tiles) * sizeof(MgxVisAttnTile));

    const uint32_t D  = uint32_t(v.desc.hidden_size);           // 1536
    const uint32_t I  = uint32_t(v.desc.intermediate_size);     // 8960
    const uint32_t OH = uint32_t(v.desc.out_hidden_size);       // 6144
    const uint32_t PH = uint32_t(v.desc.projector_hidden_size); // 4096
    const uint32_t TH = uint32_t(v.desc.text_hidden_size);      // 6656
    const float    attn_scale = 1.0f / std::sqrt(float(v.desc.head_dim));

    auto disp_gemm = [&](__unsafe_unretained id<MTLComputeCommandEncoder> enc,
                         __unsafe_unretained id<MTLBuffer> A,
                         __unsafe_unretained id<MTLBuffer> B,
                         __unsafe_unretained id<MTLBuffer> bias,
                         __unsafe_unretained id<MTLBuffer> res,
                         __unsafe_unretained id<MTLBuffer> Y,
                         uint32_t M_live, uint32_t N_out, uint32_t K_in, uint32_t epi) {
        VisGemmParams gp{M_live, N_out, K_in, epi};
        e.mtl.set_pso(enc, PSO_VIS_BF16_GEMM_NAX_64x64);
        e.mtl.set_buf(enc, A,    0, 0);
        e.mtl.set_buf(enc, B,    0, 1);
        e.mtl.set_buf(enc, bias ? bias : v.dummy_buf, 0, 2);
        e.mtl.set_buf(enc, res  ? res  : v.dummy_buf, 0, 3);
        e.mtl.set_buf(enc, Y,    0, 4);
        e.mtl.set_bytes(enc, &gp, sizeof(gp), 5);
        e.mtl.disp_tg(enc, MTLSizeMake(N_out / 128u, (M_live + 127u) / 128u, 1), MTLSizeMake(256, 1, 1));
    };

    double gpu_ms = 0.0;
    const bool prof = (std::getenv("MGX_PROFILE_VISION") != nullptr);
    if (prof) {
        double ts[11] = {};
        auto tm = [&](int idx, auto&& fn) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [e.mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ts[idx] += ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
            }
        };
        tm(0, [&](id<MTLComputeCommandEncoder> enc) {
            disp_gemm(enc, v.patches_in, v.patch_img_w, nil, nil, v.patch_out, N, D, 608u, 0u);
            e.mtl.barrier(enc);
            VisPreParams pp{N, D, v.desc.layer_norm_eps, 0u};
            e.mtl.set_pso(enc, PSO_VIS_ADD_POS_LN_PRE_WIN);
            e.mtl.set_buf(enc, v.patch_out, 0, 0); e.mtl.set_buf(enc, v.pos_embed, 0, 1);
            e.mtl.set_buf(enc, v.interp_idx, 0, 2); e.mtl.set_buf(enc, v.interp_wt, 0, 3);
            e.mtl.set_buf(enc, v.win_idx, 0, 4); e.mtl.set_buf(enc, v.ln_pre_w, 0, 5);
            e.mtl.set_buf(enc, v.ln_pre_b, 0, 6); e.mtl.set_buf(enc, v.x, 0, 7);
            e.mtl.set_bytes(enc, &pp, sizeof(pp), 8);
            e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(256, 1, 1));
        });
        VisPreParams lnp{N, D, v.desc.layer_norm_eps, 0u};
        VisRopeParams rp{N, N_pad, uint32_t(v.desc.num_attention_heads), uint32_t(v.desc.head_dim)};
        for (int l = 0; l < v.desc.num_hidden_layers; ++l) {
            const auto& vl = v.layers[l];
            tm(1, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_VIS_LAYERNORM_BF16);
                e.mtl.set_buf(enc, v.x, 0, 0); e.mtl.set_buf(enc, vl.norm1_w, 0, 1);
                e.mtl.set_buf(enc, vl.norm1_b, 0, 2); e.mtl.set_buf(enc, v.x_norm, 0, 3);
                e.mtl.set_bytes(enc, &lnp, sizeof(lnp), 4);
                e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
            });
            tm(2, [&](id<MTLComputeCommandEncoder> enc) {
                disp_gemm(enc, v.x_norm, vl.qkv_w, vl.qkv_b, nil, v.qkv, N, 3u * D, D, 1u);
            });
            tm(3, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_VIS_QKV_ROPE_TRANSPOSE);
                e.mtl.set_buf(enc, v.qkv, 0, 0); e.mtl.set_buf(enc, v.cos_sin, 0, 1);
                e.mtl.set_buf(enc, v.q_h, 0, 2); e.mtl.set_buf(enc, v.k_h, 0, 3);
                e.mtl.set_buf(enc, v.v_h, 0, 4); e.mtl.set_bytes(enc, &rp, sizeof(rp), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(N_pad, 1, 1), MTLSizeMake(192, 1, 1));
            });
            bool is_full = (v.is_full_attn[l] != 0);
            uint32_t nt = is_full ? uint32_t(n_full_tiles) : uint32_t(n_win_tiles);
            VisAttnParams ap{N_pad, uint32_t(v.desc.num_attention_heads), attn_scale, nt};
            tm(is_full ? 5 : 4, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_VIS_ATTN_NAX_HD96);
                e.mtl.set_buf(enc, v.q_h, 0, 0); e.mtl.set_buf(enc, v.k_h, 0, 1);
                e.mtl.set_buf(enc, v.v_h, 0, 2);
                e.mtl.set_buf(enc, is_full ? v.full_tiles : v.win_tiles, 0, 3);
                e.mtl.set_buf(enc, v.attn_out, 0, 4); e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
                e.mtl.disp_tg(enc, MTLSizeMake(nt, uint32_t(v.desc.num_attention_heads), 1), MTLSizeMake(256, 1, 1));
            });
            tm(6, [&](id<MTLComputeCommandEncoder> enc) {
                disp_gemm(enc, v.attn_out, vl.proj_w, vl.proj_b, v.x, v.x, N, D, D, 2u);
            });
            tm(1, [&](id<MTLComputeCommandEncoder> enc) {
                e.mtl.set_pso(enc, PSO_VIS_LAYERNORM_BF16);
                e.mtl.set_buf(enc, v.x, 0, 0); e.mtl.set_buf(enc, vl.norm2_w, 0, 1);
                e.mtl.set_buf(enc, vl.norm2_b, 0, 2); e.mtl.set_buf(enc, v.x_norm, 0, 3);
                e.mtl.set_bytes(enc, &lnp, sizeof(lnp), 4);
                e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
            });
            tm(7, [&](id<MTLComputeCommandEncoder> enc) {
                disp_gemm(enc, v.x_norm, vl.fc1_w, vl.fc1_b, nil, v.ff_mid, N, I, D, 3u);
            });
            tm(8, [&](id<MTLComputeCommandEncoder> enc) {
                disp_gemm(enc, v.ff_mid, vl.fc2_w, vl.fc2_b, v.x, v.x, N, D, I, 2u);
            });
        }
        tm(9, [&](id<MTLComputeCommandEncoder> enc) {
            VisShuffleParams sp{uint32_t(grid_h), uint32_t(grid_w), D, v.desc.layer_norm_eps};
            e.mtl.set_pso(enc, PSO_VIS_REV_LN_POST_SHUFFLE);
            e.mtl.set_buf(enc, v.x, 0, 0); e.mtl.set_buf(enc, v.rev_idx, 0, 1);
            e.mtl.set_buf(enc, v.ln_post_w, 0, 2); e.mtl.set_buf(enc, v.ln_post_b, 0, 3);
            e.mtl.set_buf(enc, v.shuffle_out, 0, 4); e.mtl.set_bytes(enc, &sp, sizeof(sp), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(N_tok, 1, 1), MTLSizeMake(256, 1, 1));
        });
        tm(10, [&](id<MTLComputeCommandEncoder> enc) {
            disp_gemm(enc, v.shuffle_out, v.ad_fc1_w, nil, nil, v.ad_h1, N_tok, PH, OH, 4u);
            e.mtl.barrier(enc);
            disp_gemm(enc, v.ad_h1, v.ad_fc2_w, nil, nil, v.ad_h2, N_tok, PH, PH, 4u);
            e.mtl.barrier(enc);
            disp_gemm(enc, v.ad_h2, v.proj_w, nil, nil, v.emb_out, N_tok, TH, PH, 0u);
            e.mtl.barrier(enc);
            NormParams np{TH, N_tok, v.desc.text_rms_norm_eps, 0.0f, 0u, 0u};
            e.mtl.set_pso(enc, PSO_EMBED_NORM_BF16);
            e.mtl.set_buf(enc, v.emb_out, 0, 0); e.mtl.set_bytes(enc, &np, sizeof(np), 1);
            e.mtl.disp_tg(enc, MTLSizeMake(N_tok, 1, 1), MTLSizeMake(256, 1, 1));
        });
        double sum_ms = 0; for (int i = 0; i < 11; ++i) sum_ms += ts[i];
        std::fprintf(stderr,
            "--- Vision Profile (grid=%dx%d, N=%u, tok=%u) ---\n"
            "  patch+pre=%.2f ln(100x)=%.2f qkv=%.2f rope=%.2f win_attn(37x)=%.2f full_attn(13x)=%.2f "
            "out_proj=%.2f fc1=%.2f fc2=%.2f shuffle=%.2f adapter+proj=%.2f | SUM=%.2f ms\n",
            grid_h, grid_w, N, N_tok, ts[0], ts[1], ts[2], ts[3], ts[4], ts[5], ts[6], ts[7], ts[8], ts[9], ts[10], sum_ms);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e.mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. Folded image PatchEmbed: [N, 608] x [1536, 608]^T -> patch_out [N, 1536]
        disp_gemm(enc, v.patches_in, v.patch_img_w, nil, nil, v.patch_out, N, D, 608u, 0u);
        e.mtl.barrier(enc);

        // 2. Fused PosEmbed + ln_pre + Window Permutation -> x [N, 1536]
        {
            VisPreParams pp{N, D, v.desc.layer_norm_eps, 0u};
            e.mtl.set_pso(enc, PSO_VIS_ADD_POS_LN_PRE_WIN);
            e.mtl.set_buf(enc, v.patch_out,  0, 0);
            e.mtl.set_buf(enc, v.pos_embed,  0, 1);
            e.mtl.set_buf(enc, v.interp_idx, 0, 2);
            e.mtl.set_buf(enc, v.interp_wt,  0, 3);
            e.mtl.set_buf(enc, v.win_idx,    0, 4);
            e.mtl.set_buf(enc, v.ln_pre_w,   0, 5);
            e.mtl.set_buf(enc, v.ln_pre_b,   0, 6);
            e.mtl.set_buf(enc, v.x,          0, 7);
            e.mtl.set_bytes(enc, &pp, sizeof(pp), 8);
            e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);
        }

        // 3. All 50 ViT-G/14 layers!
        VisPreParams lnp{N, D, v.desc.layer_norm_eps, 0u};
        VisRopeParams rp{N, N_pad, uint32_t(v.desc.num_attention_heads), uint32_t(v.desc.head_dim)};

        for (int l = 0; l < v.desc.num_hidden_layers; ++l) {
            const auto& vl = v.layers[l];

            // norm1(x) -> x_norm
            e.mtl.set_pso(enc, PSO_VIS_LAYERNORM_BF16);
            e.mtl.set_buf(enc, v.x,        0, 0);
            e.mtl.set_buf(enc, vl.norm1_w, 0, 1);
            e.mtl.set_buf(enc, vl.norm1_b, 0, 2);
            e.mtl.set_buf(enc, v.x_norm,   0, 3);
            e.mtl.set_bytes(enc, &lnp, sizeof(lnp), 4);
            e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
            e.mtl.barrier(enc);

            // Fused QKV: x_norm [N, 1536] x qkv_w [4608, 1536]^T + qkv_b -> qkv
            disp_gemm(enc, v.x_norm, vl.qkv_w, vl.qkv_b, nil, v.qkv, N, 3u * D, D, 1u);
            e.mtl.barrier(enc);

            // Fused Split + 2D Axial RoPE + Head-Major Transpose + Tail Zeroing
            e.mtl.set_pso(enc, PSO_VIS_QKV_ROPE_TRANSPOSE);
            e.mtl.set_buf(enc, v.qkv,     0, 0);
            e.mtl.set_buf(enc, v.cos_sin, 0, 1);
            e.mtl.set_buf(enc, v.q_h,     0, 2);
            e.mtl.set_buf(enc, v.k_h,     0, 3);
            e.mtl.set_buf(enc, v.v_h,     0, 4);
            e.mtl.set_bytes(enc, &rp, sizeof(rp), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(N_pad, 1, 1), MTLSizeMake(192, 1, 1));
            e.mtl.barrier(enc);

            // Zero-SMEM-KV NAX Bidirectional FlashAttention (window or full) -> attn_out [N, 1536]
            bool is_full = (v.is_full_attn[l] != 0);
            uint32_t nt = is_full ? uint32_t(n_full_tiles) : uint32_t(n_win_tiles);
            VisAttnParams ap{N_pad, uint32_t(v.desc.num_attention_heads), attn_scale, nt};
            e.mtl.set_pso(enc, PSO_VIS_ATTN_NAX_HD96);
            e.mtl.set_buf(enc, v.q_h, 0, 0);
            e.mtl.set_buf(enc, v.k_h, 0, 1);
            e.mtl.set_buf(enc, v.v_h, 0, 2);
            e.mtl.set_buf(enc, is_full ? v.full_tiles : v.win_tiles, 0, 3);
            e.mtl.set_buf(enc, v.attn_out, 0, 4);
            e.mtl.set_bytes(enc, &ap, sizeof(ap), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(nt, uint32_t(v.desc.num_attention_heads), 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);

            // Fused Out-Proj + bias + residual: x = x + attn_out @ proj_w^T + proj_b
            disp_gemm(enc, v.attn_out, vl.proj_w, vl.proj_b, v.x, v.x, N, D, D, 2u);
            e.mtl.barrier(enc);

            // norm2(x) -> x_norm
            e.mtl.set_pso(enc, PSO_VIS_LAYERNORM_BF16);
            e.mtl.set_buf(enc, v.x,        0, 0);
            e.mtl.set_buf(enc, vl.norm2_w, 0, 1);
            e.mtl.set_buf(enc, vl.norm2_b, 0, 2);
            e.mtl.set_buf(enc, v.x_norm,   0, 3);
            e.mtl.set_bytes(enc, &lnp, sizeof(lnp), 4);
            e.mtl.disp_tg(enc, MTLSizeMake(N, 1, 1), MTLSizeMake(128, 1, 1));
            e.mtl.barrier(enc);

            // Fused MLP fc1 + bias + exact GELU -> ff_mid [N, 8960]
            disp_gemm(enc, v.x_norm, vl.fc1_w, vl.fc1_b, nil, v.ff_mid, N, I, D, 3u);
            e.mtl.barrier(enc);

            // Fused MLP fc2 + bias + residual: x = x + ff_mid @ fc2_w^T + fc2_b
            disp_gemm(enc, v.ff_mid, vl.fc2_w, vl.fc2_b, v.x, v.x, N, D, I, 2u);
            e.mtl.barrier(enc);
        }

        // 4. Fused Reverse Permute + ln_post + Channel-Major 2x2 Pixel Shuffle -> shuffle_out [N_tok, 6144]
        {
            VisShuffleParams sp{uint32_t(grid_h), uint32_t(grid_w), D, v.desc.layer_norm_eps};
            e.mtl.set_pso(enc, PSO_VIS_REV_LN_POST_SHUFFLE);
            e.mtl.set_buf(enc, v.x,           0, 0);
            e.mtl.set_buf(enc, v.rev_idx,     0, 1);
            e.mtl.set_buf(enc, v.ln_post_w,   0, 2);
            e.mtl.set_buf(enc, v.ln_post_b,   0, 3);
            e.mtl.set_buf(enc, v.shuffle_out, 0, 4);
            e.mtl.set_bytes(enc, &sp, sizeof(sp), 5);
            e.mtl.disp_tg(enc, MTLSizeMake(N_tok, 1, 1), MTLSizeMake(256, 1, 1));
            e.mtl.barrier(enc);
        }

        // 5. Vision Adapter: gelu(fc2(gelu(fc1(x)))) + Vision Projection -> emb_out [N_tok, 6656]
        disp_gemm(enc, v.shuffle_out, v.ad_fc1_w, nil, nil, v.ad_h1,   N_tok, PH, OH, 4u);
        e.mtl.barrier(enc);
        disp_gemm(enc, v.ad_h1,       v.ad_fc2_w, nil, nil, v.ad_h2,   N_tok, PH, PH, 4u);
        e.mtl.barrier(enc);
        disp_gemm(enc, v.ad_h2,       v.proj_w,   nil, nil, v.emb_out, N_tok, TH, PH, 0u);
        e.mtl.barrier(enc);

        // 6. perception_emb_norm (weight-less RMSNorm eps=1e-5 in-place on emb_out!)
        {
            NormParams np{TH, N_tok, v.desc.text_rms_norm_eps, 0.0f, 0u, 0u};
            e.mtl.set_pso(enc, PSO_EMBED_NORM_BF16);
            e.mtl.set_buf(enc, v.emb_out, 0, 0);
            e.mtl.set_bytes(enc, &np, sizeof(np), 1);
            e.mtl.disp_tg(enc, MTLSizeMake(N_tok, 1, 1), MTLSizeMake(256, 1, 1));
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            std::fprintf(stderr, "[mgx-metal] vision encode CB error: %s\n",
                         [[[cb error] localizedDescription] UTF8String]);
            return -1;
        }
        gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
    }

    std::memcpy(out_embeds_bf16, [v.emb_out contents], size_t(N_tok) * TH * 2u);
    if (out_ms) *out_ms = gpu_ms;
    return 0;
}

int mgx_metal_engram_init(
    MgxMetalHandle* h,
    int32_t d_engram,
    int32_t d_model,
    float eps,
    float tau,
    float gamma,
    float gate_bias,
    const float* norm_e,
    const float* norm_h,
    const float* norm_k,
    const uint16_t* w_key_bf16,
    const uint16_t* w_val_bf16
) {
    auto& e = h->eng;
    auto& g = e.engram;
    g.d_engram  = uint32_t(d_engram);
    g.d_model   = uint32_t(d_model);
    g.eps       = eps;
    g.tau       = tau;
    g.gamma     = gamma;
    g.gate_bias = gate_bias;

    const size_t ne_b = size_t(d_engram) * 4u;
    const size_t nh_b = size_t(d_model) * 4u;
    const size_t w_b  = size_t(d_model) * size_t(d_engram) * 2u;

    g.norm_e = e.mtl.upload_private_ro(norm_e, ne_b);
    g.norm_h = e.mtl.upload_private_ro(norm_h, nh_b);
    g.norm_k = e.mtl.upload_private_ro(norm_k, nh_b);
    g.w_key  = e.mtl.upload_private_ro(w_key_bf16, w_b);
    g.w_val  = e.mtl.upload_private_ro(w_val_bf16, w_b);

    const size_t pad_m = MAX_CHUNK_M + 64u;
    g.e_raw  = e.mtl.alloc_shared(pad_m * size_t(d_engram) * 2u);
    g.valid  = e.mtl.alloc_shared(pad_m);
    g.e_norm = e.mtl.alloc_private_rw(pad_m * size_t(d_engram) * 2u);
    g.k_buf  = e.mtl.alloc_private_rw(pad_m * size_t(d_model) * 2u);
    g.v_buf  = e.mtl.alloc_private_rw(pad_m * size_t(d_model) * 2u);

    g.vram_bytes = ne_b + 2u * nh_b + 2u * w_b;
    g.ready = (g.norm_e && g.norm_h && g.norm_k && g.w_key && g.w_val && g.e_raw && g.valid && g.e_norm && g.k_buf && g.v_buf);
    g.step_active = false;
    return g.ready ? 0 : -1;
}

int mgx_metal_engram_set_step(
    MgxMetalHandle* h,
    const uint16_t* e_bf16,
    const uint8_t* valid,
    int32_t m,
    float alpha
) {
    auto& g = h->eng.engram;
    if (!g.ready || m <= 0 || alpha == 0.0f || !e_bf16 || !valid) {
        g.step_active = false;
        return 0;
    }
    const size_t um = size_t(m);
    const size_t d_eng = size_t(g.d_engram);
    std::memcpy([g.e_raw contents], e_bf16, um * d_eng * 2u);
    // Zero-pad tail rows up to next multiple of 64 for NAX GEMM bounds safety
    const size_t m_pad = (um + 63u) & ~size_t(63u);
    if (m_pad > um) {
        std::memset((uint8_t*)[g.e_raw contents] + um * d_eng * 2u, 0, (m_pad - um) * d_eng * 2u);
    }
    std::memcpy([g.valid contents], valid, um);
    g.step_alpha = alpha;
    g.step_active = true;
    return 0;
}

uint64_t mgx_metal_engram_vram_bytes(const MgxMetalHandle* h) {
    return h->eng.engram.vram_bytes;
}

int mgx_metal_cvec_init(
    MgxMetalHandle* h,
    const float*    dirs_f32,
    const uint8_t*  layer_mask,
    int32_t         n_layers,
    int32_t         hidden_size,
    float           scale
) {
    auto& e = h->eng;
    if (!dirs_f32 || !layer_mask || n_layers <= 0 || hidden_size <= 0) return -1;
    const size_t bytes = size_t(n_layers) * size_t(hidden_size) * sizeof(float);
    e.cvec.dirs = e.mtl.upload_private_ro(dirs_f32, bytes);
    if (!e.cvec.dirs) return -1;
    e.cvec.mask.assign(layer_mask, layer_mask + size_t(n_layers));
    e.cvec.n_layers = uint32_t(n_layers);
    e.cvec.hidden_size = uint32_t(hidden_size);
    e.cvec.scale = scale;
    e.cvec.ready = true;
    return 0;
}

void mgx_metal_cvec_set_scale(MgxMetalHandle* h, float scale) {
    h->eng.cvec.scale = scale;
}

} // extern "C"
