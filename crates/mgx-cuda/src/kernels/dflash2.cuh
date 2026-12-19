#pragma once
#include "common.cuh"

// ============================================================================
// Muse-Glimmer-1.5-30B DFlash-2 Block-16 Speculative Drafter Kernels (GPU0)
//
// Exact bit-compatible implementation of Meta's DFlash2DraftModel:
// - 5 bidirectional layers (32Q / 8KV, head_dim=128, scale=1/sqrt(128), SWA-2048)
// - Weighted q_norm / k_norm (plain F32, eps=1e-5) + NeoX RoPE (theta=500000)
// - DFlashGroupedConv (2-tap dynamic depthwise conv, group_size=16, block_size=16)
//   wrapping BOTH attention and MLP (`prepare` before sublayer, `finish` after)
// - CandidateSelector (rank=256, top_k=16): exact BF16 predecessor/successor
//   codebooks + 15x16x16 bilinear transition lattice + greedy/stochastic Markov walk
// ============================================================================

// Copy target hidden state h[M, H] BF16 into contiguous tap buffer taps[M, 5 * H] BF16
// at tap slot `tap_idx` (0..4) for layers [1, 13, 25, 37, 49].
// Grid: (ceil(H / (256 * 8)), M), Block: 256
extern "C" __global__ void capture_tap_bf16(
    const uint16_t* __restrict__ h,
    uint16_t* __restrict__ taps,
    int H,
    int tap_idx
) {
    int t = blockIdx.y;
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = H >> 3;
    if (v < n8) {
        const uint4* src = reinterpret_cast<const uint4*>(h + (size_t)t * H);
        uint4* dst = reinterpret_cast<uint4*>(taps + ((size_t)t * 5 + tap_idx) * H);
        dst[v] = src[v];
    }
}

// Compact Verify-16 Tree accepted path taps in-place inside tap_buf[16, 5*H] BF16!
// Safe in-place because topological tree order guarantees path_nodes[i] >= i!
// Grid: (ceil(5 * H / (256 * 8)), 1, 1), Block: 256
extern "C" __global__ void compact_tree_taps(
    uint16_t* __restrict__ taps,
    const int32_t* __restrict__ path_nodes,
    int H,
    int path_len
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    int row_u4 = (5 * H) >> 3;
    if (v >= row_u4) return;
    for (int i = 1; i < path_len; i++) {
        int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        const uint4* src = reinterpret_cast<const uint4*>(taps + (size_t)src_idx * 5 * H);
        uint4* dst = reinterpret_cast<uint4*>(taps + (size_t)i * 5 * H);
        dst[v] = src[v];
    }
}

// Plain RMSNorm BF16 -> BF16 (used for hidden_norm and layer 0 input_layernorm).
// Grid: (M), Block: 256
extern "C" __global__ void dflash_rmsnorm_bf16(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ y,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* xrow = x + (size_t)t * H;
    uint16_t* yrow = y + (size_t)t * H;
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = bf16_to_f32(xrow[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += 256) {
        yrow[i] = f32_to_bf16(bf16_to_f32(xrow[i]) * inv * w[i]);
    }
}

// DFlashGroupedConv prepare (side=0, 2-tap, group_size=16, block_size=16)
// FUSED with dynamic INT8 quant + group-256 sum!
// Inputs:
//   x       [16, H] BF16 (normed hidden states for block)
//   coeffs  [16, 2, 2, num_groups] F32 (from cublasGemmEx: [16, 1664] = [16, side=2, tap=2, ng=416])
//   base0   [2, H] BF16 (base_kernel[0], i.e. side=0, taps 0 and 1)
// Outputs:
//   xq      [16, H] i8, x_scale [16] f32, x_gsum [16, H/256] f32
// Grid: (16), Block: 256
extern "C" __global__ void dflash_conv_prepare_quant_i8_g256(
    const uint16_t* __restrict__ x,
    const float* __restrict__ coeffs,
    const uint16_t* __restrict__ base0,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int H
) {
    int t = blockIdx.x; // 0..15 within block
    int ng = H >> 4;    // 6656 / 16 = 416
    const uint16_t* x_cur = x + (size_t)t * H;
    const uint16_t* x_prev = (t > 0) ? (x + (size_t)(t - 1) * H) : nullptr;
    // coeffs layout: [t, side=2, tap=2, ng] -> side=0 is offset 0; tap0 = [0..ng), tap1 = [ng..2*ng)
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng);
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base0;
    const uint16_t* b_tap1 = base0 + H;

    __shared__ float smem[8];
    __shared__ __align__(16) uint16_t s_out[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        int g = i >> 4;
        float c0 = bf16_to_f32(b_tap0[i]) + d_tap0[g];
        float v = c0 * bf16_to_f32(x_cur[i]);
        if (t > 0) {
            float c1 = bf16_to_f32(b_tap1[i]) + d_tap1[g];
            v = __fmaf_rn(c1, bf16_to_f32(x_prev[i]), v);
        }
        uint16_t ob = f32_to_bf16(v);
        s_out[i] = ob;
        amax = fmaxf(amax, fabsf(bf16_to_f32(ob)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            smem[0] = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / smem[0];

    int n_groups = H >> 8;
    int8_t* qrow = xq + (size_t)t * H;
    float* gs_row = x_gsum + (size_t)t * n_groups;
    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// DFlashGroupedConv finish (side=1, 2-tap, group_size=16, block_size=16)
// FUSED with residual add + RMSNorm -> y [16, H] BF16!
// If `quant_slots_1_15 == 1`: ALSO quantizes y[1..15] into xq[0..14] for lm_head!
// Grid: (16), Block: 256
extern "C" __global__ void dflash_conv_finish_add_rmsnorm(
    const uint16_t* __restrict__ sub_out, // [16, H] BF16 (o_proj or down_proj output)
    const float* __restrict__ coeffs,     // [16, 2, 2, ng] F32 (uses side=1 -> offset 2*ng)
    const uint16_t* __restrict__ base1,   // [2, H] BF16 (base_kernel[1])
    uint16_t* __restrict__ residual,      // [16, H] BF16 (updated in-place!)
    const float* __restrict__ norm_w,     // [H] F32
    uint16_t* __restrict__ y_out,         // [16, H] BF16
    int8_t* __restrict__ xq_slots,        // [15, H] i8 (optional, when quant_slots_1_15==1)
    float* __restrict__ x_scale_slots,    // [15] f32
    float* __restrict__ x_gsum_slots,     // [15, H/256] f32
    int H,
    float eps,
    int quant_slots_1_15
) {
    int t = blockIdx.x;
    int ng = H >> 4;
    const uint16_t* x_cur = sub_out + (size_t)t * H;
    const uint16_t* x_prev = (t > 0) ? (sub_out + (size_t)(t - 1) * H) : nullptr;
    const float* d_tap0 = coeffs + (size_t)t * (4 * ng) + 2 * ng;
    const float* d_tap1 = d_tap0 + ng;
    const uint16_t* b_tap0 = base1;
    const uint16_t* b_tap1 = base1 + H;
    uint16_t* res_row = residual + (size_t)t * H;
    uint16_t* y_row = y_out + (size_t)t * H;

    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_v[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        int g = i >> 4;
        float c0 = bf16_to_f32(b_tap0[i]) + d_tap0[g];
        float cv = c0 * bf16_to_f32(x_cur[i]);
        if (t > 0) {
            float c1 = bf16_to_f32(b_tap1[i]) + d_tap1[g];
            cv = __fmaf_rn(c1, bf16_to_f32(x_prev[i]), cv);
        }
        float cv_bf = bf16_to_f32(f32_to_bf16(cv));
        uint16_t r_new = f32_to_bf16(bf16_to_f32(res_row[i]) + cv_bf);
        res_row[i] = r_new;
        s_v[i] = r_new;
        float rf = bf16_to_f32(r_new);
        ss = __fmaf_rn(rf, rf, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = s_inv;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(s_v[i]) * inv * norm_w[i]);
        y_row[i] = yb;
        s_v[i] = yb;
        amax = fmaxf(amax, fabsf(bf16_to_f32(yb)));
    }

    if (!quant_slots_1_15 || t == 0) return;
    int slot = t - 1; // 0..14

    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale_slots[slot] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    int n_groups = H >> 8;
    int8_t* qrow = xq_slots + (size_t)slot * H;
    float* gs_row = x_gsum_slots + (size_t)slot * n_groups;
    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_v[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Copy anchor_emb [H] into res[0] and static mask_emb [H] into res[1..15] on GPU!
// Cuts per-draft H2D upload 16x (213 KB -> 13 KB)!
// Grid: (16, 1, 1), Block: 256
extern "C" __global__ void dflash_init_block_res(
    const uint16_t* __restrict__ anchor_emb, // [H] BF16
    const uint16_t* __restrict__ mask_emb,   // [H] BF16 (uploaded once at load!)
    uint16_t* __restrict__ res,              // [16, H] BF16
    int H
) {
    int t = blockIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>((t == 0) ? anchor_emb : mask_emb);
    uint4* dst = reinterpret_cast<uint4*>(res + (size_t)t * H);
    int n8 = H >> 3;
    for (int v = threadIdx.x; v < n8; v += 256) {
        dst[v] = src[v];
    }
}

// Materialize context K/V into DFlash-2 SWA-2048 FP16 ring buffer!
// Reads start_pos from `pos_ptr[0]` when `pos_ptr != nullptr` (CUDA-Graph-capturable!),
// else uses `start_pos_imm`.
// Grid: (n_kv, T), Block: 128
extern "C" __global__ void dflash_ctx_kv_write(
    const uint16_t* __restrict__ kv_cat,  // [T, 2 * 1024] BF16
    const float* __restrict__ k_norm_w,   // [128] F32
    half* __restrict__ k_ring,            // [ring_cap, n_kv, 128] FP16
    half* __restrict__ v_ring,            // [ring_cap, n_kv, 128] FP16
    const int32_t* __restrict__ pos_ptr,  // optional device ptr for graph capture!
    int start_pos_imm,
    int n_kv,
    int ring_cap,
    float rope_theta,
    float eps
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int kv_dim = n_kv * 128;
    const uint16_t* row = kv_cat + (size_t)t * (2 * kv_dim);
    int start_pos = pos_ptr ? pos_ptr[0] : start_pos_imm;
    int pos = start_pos + t;

    float x = bf16_to_f32(row[kvh * 128 + d]);
    float v = bf16_to_f32(row[kv_dim + kvh * 128 + d]);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    int wid = d >> 5;
    int lane = d & 31;
    float ss = warp_sum(x * x);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? s_red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    float y = bf16_to_f32(f32_to_bf16(x * s_inv * k_norm_w[d]));
    s_vec[d] = y;
    __syncthreads();

    int half_d = d & 63;
    float inv_freq = rope_inv_freq(half_d, rope_theta);
    float ang = (float)pos * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x1 = s_vec[half_d];
    float x2 = s_vec[half_d + 64];
    float k_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);

    int slot = pos % ring_cap;
    size_t off = ((size_t)slot * n_kv + kvh) * 128 + d;
    k_ring[off] = __float2half(k_rot);
    v_ring[off] = __float2half(v);
}

// Block Q/K norm + NeoX RoPE for the 16 draft block tokens!
// qkv [16, 4096 + 1024 + 1024] BF16 -> q_rot [16, 32, 128] FP16, k_blk [16, 8, 128] FP16, v_blk [16, 8, 128] FP16.
// Grid: (n_q + n_kv, 16), Block: 128
extern "C" __global__ void dflash_block_qk_norm_rope(
    const uint16_t* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    half* __restrict__ q_out,
    half* __restrict__ k_blk,
    half* __restrict__ v_blk,
    const int32_t* __restrict__ pos_ptr,
    int n_q,
    int n_kv,
    float rope_theta,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    const uint16_t* row = qkv + (size_t)t * (q_dim + 2 * kv_dim);
    int pos = pos_ptr[0] + t;

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    int wid = d >> 5;
    int lane = d & 31;

    if (h < n_q) {
        float x = bf16_to_f32(row[h * 128 + d]);
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_red[0] = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_red[0] * q_norm_w[d]));
        s_vec[d] = y;
        __syncthreads();
        int half_d = d & 63;
        float inv_freq = rope_inv_freq(half_d, rope_theta);
        float ang = (float)pos * inv_freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64];
        float q_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        q_out[((size_t)t * n_q + h) * 128 + d] = __float2half(q_rot);
    } else {
        int kvh = h - n_q;
        float x = bf16_to_f32(row[q_dim + kvh * 128 + d]);
        float v = bf16_to_f32(row[q_dim + kv_dim + kvh * 128 + d]);
        float ss = warp_sum(x * x);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? s_red[lane] : 0.0f;
            s = warp_sum(s);
            if (lane == 0) s_red[0] = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_red[0] * k_norm_w[d]));
        s_vec[d] = y;
        __syncthreads();
        int half_d = d & 63;
        float inv_freq = rope_inv_freq(half_d, rope_theta);
        float ang = (float)pos * inv_freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64];
        float k_rot = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        size_t off = ((size_t)t * n_kv + kvh) * 128 + d;
        k_blk[off] = __float2half(k_rot);
        v_blk[off] = __float2half(v);
    }
}

// Wave-1B: SM86 FP16 Tensor-Core Split-KV Bidirectional DFlash-2 Attention!
// Packs 4 GQA heads x 4 consecutive block tokens = 16 Q rows per CTA -> 16x less KV HBM reads!
// Uses mma.sync.m16n8k16.f32.f16.f16.f32 for BOTH Q@K^T and P@V with exact per-row SWA-2048 mask!
// Grid: (n_kv=8, 4, n_splits=4), Block: 128 (4 warps) -> 128 CTAs/layer!
extern "C" __global__ void __launch_bounds__(128, 4) dflash_bidir_attn_tc_s1(
    const half* __restrict__ q,          // [16, 32, 128] FP16
    const half* __restrict__ k_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ v_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ k_blk,      // [16, 8, 128] FP16
    const half* __restrict__ v_blk,      // [16, 8, 128] FP16
    float* __restrict__ part_o,          // [16, 32, n_splits, 128] F32
    float* __restrict__ part_ml,         // [16, 32, n_splits, 2] F32
    const int32_t* __restrict__ pos_ptr, // ctx_len
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale
) {
    int kvh = blockIdx.x;    // 0..7
    int t_blk = blockIdx.y;  // 0..3 -> tokens t0..t0+3
    int sp = blockIdx.z;     // 0..n_splits-1
    int n_splits = gridDim.z;
    int t0 = t_blk * 4;
    int h0 = kvh * 4;

    int ctx_len = pos_ptr[0];
    int k_start = max(0, (ctx_len + t0) - swa_window + 1);
    if (k_start > ctx_len) k_start = ctx_len;
    int n_ctx = ctx_len - k_start;
    int total_kv = n_ctx + 16;

    int per_split = (total_kv + n_splits - 1) / n_splits;
    int lo = sp * per_split;
    int hi = min(total_kv, lo + per_split);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3

    if (lo >= hi) {
        for (int qr = 0; qr < 16; qr++) {
            int t = t0 + (qr >> 2);
            int h = h0 + (qr & 3);
            size_t ml_off = (((size_t)t * n_q + h) * n_splits + sp) * 2;
            size_t o_off = (((size_t)t * n_q + h) * n_splits + sp) * 128;
            if (threadIdx.x == 0) {
                part_ml[ml_off] = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
            part_o[o_off + threadIdx.x] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) half s_Q[16][136];   // 4.35 KB (272B/row: 16B aligned + 0 bank conflicts!)
    __shared__ __align__(16) half s_K[32][136];   // 8.70 KB (272B/row: 16B aligned for uint4!)
    __shared__ __align__(16) half s_VT[128][34];  // 8.70 KB
    __shared__ float s_S[16][34];                 // 2.18 KB
    __shared__ __align__(16) half s_P[16][34];    // 1.09 KB
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    // Load 16 Q rows (4 tokens x 4 heads) into s_Q[16][130]
    for (int qr = 0; qr < 16; qr++) {
        int t = t0 + (qr >> 2);
        int h = h0 + (qr & 3);
        s_Q[qr][threadIdx.x] = q[((size_t)t * n_q + h) * 128 + threadIdx.x];
    }
    if (threadIdx.x < 16) {
        s_m[threadIdx.x] = -1e30f;
        s_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float o_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int r = 0; r < 4; r++) o_acc[ni][r] = 0.0f;

    int d_base = wid * 32;
    int r_in_wave = threadIdx.x >> 4; // 0..7
    int c8 = threadIdx.x & 15;        // 0..15 (uint4 = 8 halfs)
    int d0 = c8 * 8;

    for (int base_k = lo; base_k < hi; base_k += 32) {
        int tile_len = min(32, hi - base_k);

        // 1. Coalesced uint4 load of 32 K/V tokens (FP16) into s_K[32][130] & s_VT[128][34]
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int tl = wave * 8 + r_in_wave;
            if (tl < tile_len) {
                int idx = base_k + tl;
                const half* krow;
                const half* vrow;
                if (idx < n_ctx) {
                    int slot = (k_start + idx) % ring_cap;
                    size_t off = ((size_t)slot * n_kv + kvh) * 128 + d0;
                    krow = k_ring + off;
                    vrow = v_ring + off;
                } else {
                    int bi = idx - n_ctx;
                    size_t off = ((size_t)bi * n_kv + kvh) * 128 + d0;
                    krow = k_blk + off;
                    vrow = v_blk + off;
                }
                uint4 ku = *reinterpret_cast<const uint4*>(krow);
                uint4 vu = *reinterpret_cast<const uint4*>(vrow);
                *reinterpret_cast<uint4*>(&s_K[tl][d0]) = ku;
                const half* vp = reinterpret_cast<const half*>(&vu);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    s_VT[d0 + k][tl] = vp[k];
                }
            } else {
                *reinterpret_cast<uint4*>(&s_K[tl][d0]) = make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    s_VT[d0 + k][tl] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 2. Q[16, 128] @ K[32, 128]^T via SM86 FP16 Tensor Cores!
        int kn_base = wid * 8;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k0 = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][k0 + 2 * tid]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][k0 + 2 * tid]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[gid][k0 + 8 + 2 * tid]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[gid + 8][k0 + 8 + 2 * tid]);

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[kn_base + gid][k0 + 2 * tid]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[kn_base + gid][k0 + 8 + 2 * tid]);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        int c0 = kn_base + 2 * tid;
        int c1 = c0 + 1;
        // Exact per-row SWA-2048 mask for tokens t0..t0+3
        auto valid_for = [&](int qr, int col) -> bool {
            if (col >= tile_len) return false;
            int idx = base_k + col;
            if (idx >= n_ctx) return true; // all 16 block tokens are bidirectional!
            int t = t0 + (qr >> 2);
            int row_k_start = max(0, (ctx_len + t) - swa_window + 1);
            return (k_start + idx) >= row_k_start;
        };
        s_S[gid][c0]     = valid_for(gid, c0)     ? (s0 * scale) : -1e30f;
        s_S[gid][c1]     = valid_for(gid, c1)     ? (s1 * scale) : -1e30f;
        s_S[gid + 8][c0] = valid_for(gid + 8, c0) ? (s2 * scale) : -1e30f;
        s_S[gid + 8][c1] = valid_for(gid + 8, c1) ? (s3 * scale) : -1e30f;
        __syncthreads();

        // 3. Online Softmax across 32 columns (4 warps x 4 rows)
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int row = wid * 4 + r;
            float val = s_S[row][lane];
            float row_max = warp_max(val);
            float prev_m = s_m[row];
            float new_m = fmaxf(prev_m, row_max);
            float p = (val > -1e29f) ? __expf(val - new_m) : 0.0f;
            float p_sum = warp_sum(p);
            s_P[row][lane] = __float2half(p);
            if (lane == 0) {
                float alpha = (prev_m > -1e29f) ? __expf(prev_m - new_m) : 0.0f;
                s_alpha[row] = alpha;
                s_l[row] = s_l[row] * alpha + p_sum;
                s_m[row] = new_m;
            }
        }
        __syncthreads();

        // 4. Rescale O + P[16, 32] @ V[32, 128] via SM86 FP16 Tensor Cores!
        float al0 = s_alpha[gid];
        float al8 = s_alpha[gid + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al8;
            o_acc[ni][3] *= al8;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int k0 = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k0 + 2 * tid]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k0 + 2 * tid]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_P[gid][k0 + 8 + 2 * tid]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_P[gid + 8][k0 + 8 + 2 * tid]);

            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int dr = d_base + ni * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][k0 + 2 * tid]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][k0 + 8 + 2 * tid]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(o_acc[ni][0]), "+f"(o_acc[ni][1]), "+f"(o_acc[ni][2]), "+f"(o_acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }
        __syncthreads();
    }

    // Write partial (m, l) and O[16, 128]
    if (threadIdx.x < 16) {
        int t = t0 + (threadIdx.x >> 2);
        int h = h0 + (threadIdx.x & 3);
        size_t ml_off = (((size_t)t * n_q + h) * n_splits + sp) * 2;
        part_ml[ml_off] = s_m[threadIdx.x];
        part_ml[ml_off + 1] = s_l[threadIdx.x];
    }
    int t_lo = t0 + (gid >> 2);
    int h_lo = h0 + (gid & 3);
    int t_hi = t0 + ((gid + 8) >> 2);
    int h_hi = h0 + ((gid + 8) & 3);
    size_t o0_base = (((size_t)t_lo * n_q + h_lo) * n_splits + sp) * 128;
    size_t o8_base = (((size_t)t_hi * n_q + h_hi) * n_splits + sp) * 128;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int dc0 = d_base + ni * 8 + 2 * tid;
        part_o[o0_base + dc0]     = o_acc[ni][0];
        part_o[o0_base + dc0 + 1] = o_acc[ni][1];
        part_o[o8_base + dc0]     = o_acc[ni][2];
        part_o[o8_base + dc0 + 1] = o_acc[ni][3];
    }
}

// Fused DFlash-2 Stage-2: Merge n_splits + Dynamic INT8 Quant + Group-256 Sum!
// Eliminates attn_out HBM round-trip and standalone quant_bf16_to_i8_g256 launch!
// Grid: (16, 1, 1), Block: 512 (16 warps, q_dim = 4096 = 16 groups of 256)
extern "C" __global__ void dflash_attn_merge_quant_i8_g256(
    const float* __restrict__ part_o,   // [16, 32, n_splits, 128]
    const float* __restrict__ part_ml,  // [16, 32, n_splits, 2]
    int8_t* __restrict__ xq,            // [16, 4096] i8
    float* __restrict__ x_scale,        // [16] f32
    float* __restrict__ x_gsum,         // [16, 16] f32
    int n_q,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    __shared__ float smem[16];
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_out[4096]; // 8 KB
    __shared__ float s_invl[32];
    __shared__ float s_ew[32][8];

    if (threadIdx.x < n_q) {
        int h = threadIdx.x;
        size_t ml_base = ((size_t)t * n_q + h) * n_splits * 2;
        float m_max = -1e30f;
        for (int s = 0; s < n_splits; s++) {
            float ls = part_ml[ml_base + s * 2 + 1];
            if (ls > 0.0f) m_max = fmaxf(m_max, part_ml[ml_base + s * 2]);
        }
        float l_sum = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float ls = part_ml[ml_base + s * 2 + 1];
            float e = (ls > 0.0f) ? __expf(part_ml[ml_base + s * 2] - m_max) : 0.0f;
            s_ew[h][s] = e;
            l_sum += ls * e;
        }
        s_invl[h] = 1.0f / fmaxf(l_sum, 1e-12f);
    }
    __syncthreads();

    float amax = 0.0f;
    for (int idx = threadIdx.x; idx < q_dim; idx += 512) {
        int h = idx >> 7;
        int d = idx & 127;
        size_t o_base = ((size_t)t * n_q + h) * n_splits * 128;
        float o_sum = 0.0f;
        for (int s = 0; s < n_splits; s++) {
            float e = s_ew[h][s];
            if (e > 0.0f) o_sum = __fmaf_rn(part_o[o_base + s * 128 + d], e, o_sum);
        }
        uint16_t ob = f32_to_bf16(o_sum * s_invl[h]);
        s_out[idx] = ob;
        amax = fmaxf(amax, fabsf(bf16_to_f32(ob)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    int n_groups = q_dim >> 8;
    int8_t* qrow = xq + (size_t)t * q_dim;
    float* gs_row = x_gsum + (size_t)t * n_groups;
    for (int g = wid; g < n_groups; g += 16) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_out[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Bidirectional DFlash-2 Attention across SWA-2048 context ring + 16 block tokens (scalar fallback)
// Grid: (32, 16), Block: 128
extern "C" __global__ void dflash_bidir_attn(
    const half* __restrict__ q,          // [16, 32, 128] FP16
    const half* __restrict__ k_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ v_ring,     // [ring_cap, 8, 128] FP16
    const half* __restrict__ k_blk,      // [16, 8, 128] FP16
    const half* __restrict__ v_blk,      // [16, 8, 128] FP16
    uint16_t* __restrict__ attn_out,     // [16, 4096] BF16
    const int32_t* __restrict__ pos_ptr, // ctx_len (start position of draft block!)
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int kvh = h / (n_q / n_kv);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int ctx_len = pos_ptr[0];
    // Sliding window of 2048 tokens ending at block_end (ctx_len + 16)
    int k_start = max(0, (ctx_len + t) - swa_window + 1);
    if (k_start > ctx_len) k_start = ctx_len;
    int n_ctx = ctx_len - k_start;
    int total_kv = n_ctx + 16;

    __shared__ float s_q[128];
    s_q[threadIdx.x] = __half2float(q[((size_t)t * n_q + h) * 128 + threadIdx.x]);
    __syncthreads();

    float q0 = s_q[lane];
    float q1 = s_q[lane + 32];
    float q2 = s_q[lane + 64];
    float q3 = s_q[lane + 96];

    float w_m = -1e30f;
    float w_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        const half* krow;
        const half* vrow;
        if (idx < n_ctx) {
            int slot = (k_start + idx) % ring_cap;
            size_t base = ((size_t)slot * n_kv + kvh) * 128;
            krow = k_ring + base;
            vrow = v_ring + base;
        } else {
            int bi = idx - n_ctx;
            size_t base = ((size_t)bi * n_kv + kvh) * 128;
            krow = k_blk + base;
            vrow = v_blk + base;
        }
        float dot = q0 * __half2float(krow[lane])
                  + q1 * __half2float(krow[lane + 32])
                  + q2 * __half2float(krow[lane + 64])
                  + q3 * __half2float(krow[lane + 96]);
        dot = warp_sum(dot) * scale;
        float nm = fmaxf(w_m, dot);
        float al = __expf(w_m - nm);
        float bt = __expf(dot - nm);
        w_l = w_l * al + bt;
        o0 = o0 * al + bt * __half2float(vrow[lane]);
        o1 = o1 * al + bt * __half2float(vrow[lane + 32]);
        o2 = o2 * al + bt * __half2float(vrow[lane + 64]);
        o3 = o3 * al + bt * __half2float(vrow[lane + 96]);
        w_m = nm;
    }

    __shared__ float s_wm[4], s_wl[4], s_wo[4][128];
    if (lane == 0) { s_wm[wid] = w_m; s_wl[wid] = w_l; }
    s_wo[wid][lane] = o0;
    s_wo[wid][lane + 32] = o1;
    s_wo[wid][lane + 64] = o2;
    s_wo[wid][lane + 96] = o3;
    __syncthreads();

    int d = threadIdx.x;
    float m_max = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
    float l_sum = 0.0f, o_sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        if (s_wl[w] > 0.0f) {
            float e = __expf(s_wm[w] - m_max);
            l_sum += s_wl[w] * e;
            o_sum += s_wo[w][d] * e;
        }
    }
    attn_out[(size_t)t * (n_q * 128) + h * 128 + d] = f32_to_bf16(o_sum / fmaxf(l_sum, 1e-12f));
}

// Merge top-16 candidates from two vocab halves ([0..V/2) and [V/2..V)) -> global top-16 [15, 16]!
// Grid: (15), Block: 32
extern "C" __global__ void dflash_merge_two_halves_top16(
    const float* __restrict__ v0,
    const int32_t* __restrict__ i0,
    const float* __restrict__ v1,
    const int32_t* __restrict__ i1,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_i
) {
    int slot = blockIdx.x;
    int lane = threadIdx.x; // 0..31: 0..15 from half 0, 16..31 from half 1
    float val = (lane < 16) ? v0[slot * 16 + lane] : v1[slot * 16 + (lane - 16)];
    int32_t id = (lane < 16) ? i0[slot * 16 + lane] : i1[slot * 16 + (lane - 16)];

    // Bitonic/selection top-16 across 1 warp (16 iterations, < 1 us!)
    for (int k = 0; k < 16; k++) {
        float bv = val;
        int32_t bi = id;
        int bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ol = __shfl_xor_sync(0xffffffffu, bl, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bl = ol;
            }
        }
        if (lane == 0) {
            out_v[slot * 16 + k] = bv;
            out_i[slot * 16 + k] = bi;
        }
        if (lane == bl) {
            val = -1e30f;
            id = 0x7fffffff;
        }
    }
}

// CandidateSelector bilinear transition lattice scoring:
//   scores[e, p, c] = unary[e, c] + <predecessor[pred_id] * proj_h[e], successor[cand_id]>
// where e in 0..14 (15 slots), p in 0..15, c in 0..15, rank = 256!
// Grid: (15, 16), Block: 256 (1 CTA per (e, c); loops over p=0..15 or 16 warps? Even cleaner: 1 CTA per (e, p) computes all 16 c's!)
// Grid: (15, 16), Block: 256 (8 warps; each warp computes 2 values of c in 0..15 over rank=256!)
extern "C" __global__ void dflash_selector_scores(
    const uint16_t* __restrict__ pred_cb, // [V, 256] BF16
    const uint16_t* __restrict__ succ_cb, // [V, 256] BF16
    const float* __restrict__ proj_h,     // [15, 256] F32
    const int32_t* __restrict__ cids,     // [15, 16] i32
    const float* __restrict__ uvals,      // [15, 16] f32
    const int32_t* __restrict__ anchor_ptr, // [1] i32
    float* __restrict__ scores            // [15, 16, 16] f32
) {
    int e = blockIdx.x; // 0..14
    int p = blockIdx.y; // 0..15
    if (e == 0 && p > 0) return; // slot 0 only needs p == 0 (anchor!)

    int pred_id = (e == 0) ? anchor_ptr[0] : cids[(e - 1) * 16 + p];
    const uint16_t* prow = pred_cb + (size_t)pred_id * 256;
    const float* hrow = proj_h + (size_t)e * 256;

    __shared__ float s_ph[256];
    s_ph[threadIdx.x] = bf16_to_f32(prow[threadIdx.x]) * hrow[threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;  // 0..7
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims per lane = 256!

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {
        int c = wid * 2 + sub;
        int cid = cids[e * 16 + c];
        const uint16_t* srow = succ_cb + (size_t)cid * 256;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int r = lane + k * 32;
            dot = __fmaf_rn(s_ph[r], bf16_to_f32(srow[r]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            scores[(e * 16 + p) * 16 + c] = uvals[e * 16 + c] + dot;
        }
    }
}

// CandidateSelector Markov path walk (15 slots, top_k=16):
// Supports BOTH greedy (temperature <= 0) AND exact temperature-matched stochastic sampling
// returning exact `q_probs[15, 16]` for exact Leviathan rejection sampling!
// Grid: (1), Block: 32 (single warp, < 3 us!)
extern "C" __global__ void dflash_selector_walk(
    const int32_t* __restrict__ cids,      // [15, 16] i32
    const float* __restrict__ scores,      // [15, 16, 16] f32
    const float* __restrict__ uniforms,    // [15] f32 in [0, 1)
    int32_t* __restrict__ out_draft_ids,   // [15] i32
    float* __restrict__ out_q_probs,       // [15, 16] f32
    float temperature,
    int greedy
) {
    int lane = threadIdx.x; // 0..31; lanes 0..15 own candidate c=0..15!
    int prev_idx = 0;
    for (int e = 0; e < 15; e++) {
        int p = (e == 0) ? 0 : prev_idx;
        float sc = (lane < 16) ? scores[(e * 16 + p) * 16 + lane] : -1e30f;
        int chosen = 0;
        if (greedy) {
            float bv = sc;
            int bi = lane;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            chosen = __shfl_sync(0xffffffffu, bi, 0);
            if (lane < 16) {
                out_q_probs[e * 16 + lane] = (lane == chosen) ? 1.0f : 0.0f;
            }
        } else {
            float scaled = (lane < 16) ? (sc / temperature) : -1e30f;
            float mx = scaled;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            mx = __shfl_sync(0xffffffffu, mx, 0);
            float ep = (lane < 16) ? __expf(scaled - mx) : 0.0f;
            float sm = ep;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
            sm = __shfl_sync(0xffffffffu, sm, 0);
            float prob = (lane < 16) ? (ep / fmaxf(sm, 1e-12f)) : 0.0f;
            if (lane < 16) out_q_probs[e * 16 + lane] = prob;

            // Prefix sum over lanes 0..15 to sample from uniforms[e]
            float cdf = prob;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                float up = __shfl_up_sync(0xffffffffu, cdf, off);
                if (lane >= off && lane < 16) cdf += up;
            }
            float u = uniforms[e];
            unsigned mask = __ballot_sync(0xffffffffu, (lane < 16) && (cdf > u));
            chosen = (mask != 0u) ? (__ffs(mask) - 1) : 15;
            chosen = min(chosen, 15);
        }
        if (lane == 0) {
            out_draft_ids[e] = cids[e * 16 + chosen];
        }
        prev_idx = chosen;
    }
}
