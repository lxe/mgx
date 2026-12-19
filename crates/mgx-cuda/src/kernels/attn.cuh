#pragma once
#include "common.cuh"

// ============================================================================
// Wave-2 SM86 Grouped-Head (G=16) Tensor Core FlashAttention & FlashDecoding
//
// Key insight for Muse-Glimmer-1.5-30B (32Q / 2KV -> G = 16 ALWAYS):
// - Under BOTH TP=2 (16Q/1KV) and TP=1 (32Q/2KV), every KV head serves 16 Q heads!
// - ONE CTA processes ALL 16 Q heads for a (kvh, token_t, split_s) tile together:
//   * Reads each K, V token ONCE (16x less KV bandwidth than per-head attention!)
//   * Uses SM86 FP16 Tensor Cores (mma.sync.m16n8k16.f32.f16.f16.f32) for BOTH
//     S[16, 32] = Q[16, 128] @ K[32, 128]^T and O[16, 128] += P[16, 32] @ V[32, 128]!
//   * Works across M=1 decode, M=16 DFlash-2 verify, AND M=512 prefill!
// - Fused Stage-2: merges splits + sigmoid(gate) * bf16(O) + dynamic INT8 quant
//   + group-256 sum in ONE kernel (eliminates attn_s2 + attn_quant round-trip!).
// ============================================================================

// Apply QK-norm + optional NeoX RoPE to Q and K, and write K, V into either:
//   is_sliding == 1: BF16 ring buffer (slot = kv_pos % ring_cap)
//   is_sliding == 0: INT8 per-token-head global KV cache (slot = kv_pos)
// Supports Verify-16 Tree via optional `tree_pos_off[16]` (RoPE uses base_pos + depth;
// KV slot uses base_pos + t so all 16 tree nodes coexist cleanly!).
// Grid: (n_q + n_kv, T), Block: 128
extern "C" __global__ void qk_norm_rope_kv_write(
    const uint16_t* __restrict__ qkvg,
    uint16_t* __restrict__ q_out,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off, // optional [16] depth offsets (nullptr => linear t)
    int n_q,
    int n_kv,
    int ring_cap,
    int is_sliding,
    float rope_theta,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    int stride = 2 * q_dim + 2 * kv_dim;
    const uint16_t* row = qkvg + (size_t)t * stride;
    int base_pos = pos_ptr[0];
    int kv_pos = base_pos + t;
    int rope_pos = base_pos + (tree_pos_off ? tree_pos_off[t] : t);

    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;
    __shared__ float s_ksc;
    __shared__ float s_vsc;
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
            if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_inv));
        s_vec[d] = y;
        __syncthreads();
        if (rope_theta > 0.0f) {
            int half_d = d & 63;
            float inv_freq = rope_inv_freq(half_d, rope_theta);
            float ang = (float)rope_pos * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64];
            y = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }
        q_out[((size_t)t * n_q + h) * 128 + d] = f32_to_bf16(y);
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
            if (lane == 0) s_inv = rsqrtf(s / 128.0f + eps);
        }
        __syncthreads();
        float y = bf16_to_f32(f32_to_bf16(x * s_inv));
        s_vec[d] = y;
        __syncthreads();
        if (rope_theta > 0.0f) {
            int half_d = d & 63;
            float inv_freq = rope_inv_freq(half_d, rope_theta);
            float ang = (float)rope_pos * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64];
            y = (d < 64) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }

        if (is_sliding) {
            int slot = kv_pos % ring_cap;
            size_t off = ((size_t)slot * n_kv + kvh) * 128 + d;
            reinterpret_cast<uint16_t*>(k_cache)[off] = f32_to_bf16(y);
            reinterpret_cast<uint16_t*>(v_cache)[off] = f32_to_bf16(v);
        } else {
            float ky = bf16_to_f32(f32_to_bf16(y));
            float ka = warp_max(fabsf(ky));
            float va = warp_max(fabsf(v));
            if (lane == 0) s_red[wid] = ka;
            __syncthreads();
            if (wid == 0) {
                float mk = (lane < 4) ? s_red[lane] : 0.0f;
                mk = warp_max(mk);
                if (lane == 0) s_ksc = __half2float(__float2half(fmaxf(mk, 1e-12f) / 127.0f));
            }
            __syncthreads();
            float ksc = s_ksc;
            if (lane == 0) s_red[wid] = va;
            __syncthreads();
            if (wid == 0) {
                float mv = (lane < 4) ? s_red[lane] : 0.0f;
                mv = warp_max(mv);
                if (lane == 0) s_vsc = __half2float(__float2half(fmaxf(mv, 1e-12f) / 127.0f));
            }
            __syncthreads();
            float vsc = s_vsc;

            size_t off = ((size_t)kv_pos * n_kv + kvh) * 128 + d;
            reinterpret_cast<int8_t*>(k_cache)[off] = (int8_t)max(-127, min(127, __float2int_rn(ky / fmaxf(ksc, 1e-12f))));
            reinterpret_cast<int8_t*>(v_cache)[off] = (int8_t)max(-127, min(127, __float2int_rn(v / fmaxf(vsc, 1e-12f))));
            if (d == 0) {
                k_scale[(size_t)kv_pos * n_kv + kvh] = __float2half(ksc);
                v_scale[(size_t)kv_pos * n_kv + kvh] = __float2half(vsc);
            }
        }
    }
}

// Grouped-Head (G=16) SM86 FP16 Tensor Core Split-KV FlashAttention!
// ONE CTA processes ALL 16 Q heads for (kvh, t, s) in 32-token KV tiles!
// Grid: (n_kv, M, n_splits), Block: 128 (4 warps)
extern "C" __global__ void attn_gqa16_tc_stage1(
    const uint16_t* __restrict__ q,      // [M, n_q, 128] BF16 (n_q = n_kv * 16)
    const void* __restrict__ k_cache,    // BF16 ring if sliding, int8 if global
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,    // [max_ctx, n_kv] fp16 (global only)
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,          // [M, n_q, n_splits, 128]
    float* __restrict__ part_ml,         // [M, n_q, n_splits, 2]
    const int32_t* __restrict__ pos_ptr,
    const int32_t* __restrict__ tree_pos_off, // optional [16] depths (nullptr => linear)
    const uint16_t* __restrict__ tree_mask,   // optional [16] ancestor bitmasks (nullptr => causal)
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    int n_splits = gridDim.z;
    int q_base = kvh * 16;

    int base_pos = pos_ptr[0];
    int depth = tree_pos_off ? tree_pos_off[t] : t;
    int cur_pos = base_pos + depth;
    int k_start = is_sliding ? max(0, cur_pos - swa_window + 1) : 0;
    // In topological tree order (parent < node), all ancestors of node t lie in [base_pos .. base_pos + t]!
    int k_end = base_pos + t + 1;
    int k_len = k_end - k_start;
    uint16_t tmask = tree_mask ? tree_mask[t] : 0xFFFFu;

    int per_split = (k_len + n_splits - 1) / n_splits;
    int lo = k_start + s * per_split;
    int hi = min(k_end, lo + per_split);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3

    if (lo >= hi) {
        for (int qh = 0; qh < 16; qh++) {
            int h = q_base + qh;
            size_t ml_off = (((size_t)t * n_q + h) * n_splits + s) * 2;
            size_t o_off = (((size_t)t * n_q + h) * n_splits + s) * 128;
            if (threadIdx.x == 0) {
                part_ml[ml_off] = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
            part_o[o_off + threadIdx.x] = 0.0f;
        }
        return;
    }

    // Bank-conflict-free shared memory (~23 KB total -> 4 CTAs/SM!)
    // +2 half padding (stride 130 half = 65 banks, 34 half = 17 banks -> ZERO bank conflicts!)
    __shared__ __align__(16) half s_Q[16][130];   // 4.16 KB
    __shared__ __align__(16) half s_K[32][130];   // 8.32 KB
    __shared__ __align__(16) half s_VT[128][34];  // 8.70 KB (transposed V: [d][t_loc])
    __shared__ float s_S[16][34];                 // 2.18 KB
    __shared__ __align__(16) half s_P[16][34];    // 1.09 KB
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_ksc[32];

    // Load Q[16, 128] BF16 -> s_Q[16][128] FP16 (pre-scaled by `scale`? Better keep Q unscaled and scale S so FP16 dynamic range stays clean!)
    for (int qh = 0; qh < 16; qh++) {
        float qv = bf16_to_f32(q[((size_t)t * n_q + (q_base + qh)) * 128 + threadIdx.x]);
        s_Q[qh][threadIdx.x] = __float2half(qv);
    }
    if (threadIdx.x < 16) {
        s_m[threadIdx.x] = -1e30f;
        s_l[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Persistent O accumulators in registers!
    // Each warp wid (0..3) owns 32 columns of D: d_base = wid * 32, 4 n8 tiles x 4 floats = 16 floats!
    float o_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int r = 0; r < 4; r++) o_acc[ni][r] = 0.0f;

    int d_base = wid * 32;

    // Loop over KV in tiles of 32 tokens
    for (int p0 = lo; p0 < hi; p0 += 32) {
        int tile_len = min(32, hi - p0);

        // 1. Load K[32, 128] & V[32, 128] into s_K[32][130] & s_VT[128][34] using coalesced reads!
        if (is_sliding) {
            const uint16_t* kc = reinterpret_cast<const uint16_t*>(k_cache);
            const uint16_t* vc = reinterpret_cast<const uint16_t*>(v_cache);
            // 128 threads = 16 uint4s per row (1 row per iteration? No: 128 threads = 1 row of 128 BF16!)
            // Coalesced 16-byte loads: 16 threads per row (8 BF16 each) -> 8 rows per wave, 4 waves = 32 rows!
            int r_in_wave = threadIdx.x >> 4; // 0..7
            int c8 = threadIdx.x & 15;        // 0..15 (uint4 col = 8 BF16s)
            int d0 = c8 * 8;
            #pragma unroll
            for (int wave = 0; wave < 4; wave++) {
                int tl = wave * 8 + r_in_wave;
                if (tl < tile_len) {
                    int slot = (p0 + tl) % ring_cap;
                    size_t base = ((size_t)slot * n_kv + kvh) * 128 + d0;
                    uint4 ku = *reinterpret_cast<const uint4*>(kc + base);
                    uint4 vu = *reinterpret_cast<const uint4*>(vc + base);
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&ku);
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vu);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        s_K[tl][d0 + k] = __float2half(bf16_to_f32(kp[k]));
                        s_VT[d0 + k][tl] = __float2half(bf16_to_f32(vp[k]));
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        s_K[tl][d0 + k] = __float2half(0.0f);
                        s_VT[d0 + k][tl] = __float2half(0.0f);
                    }
                }
            }
        } else {
            // Global INT8 KV: 8 threads per row (16 INT8s = 1 uint4 each) -> 16 rows per wave, 2 waves = 32 rows!
            const int8_t* kc = reinterpret_cast<const int8_t*>(k_cache);
            const int8_t* vc = reinterpret_cast<const int8_t*>(v_cache);
            int r_in_wave = threadIdx.x >> 3; // 0..15
            int c16 = threadIdx.x & 7;        // 0..7
            int d0 = c16 * 16;
            #pragma unroll
            for (int wave = 0; wave < 2; wave++) {
                int tl = wave * 16 + r_in_wave;
                if (tl < tile_len) {
                    int pos = p0 + tl;
                    size_t sc_idx = (size_t)pos * n_kv + kvh;
                    float ksc = __half2float(k_scale[sc_idx]);
                    float vsc = __half2float(v_scale[sc_idx]);
                    if (c16 == 0) s_ksc[tl] = ksc;
                    size_t base = sc_idx * 128 + d0;
                    uint4 ku = *reinterpret_cast<const uint4*>(kc + base);
                    uint4 vu = *reinterpret_cast<const uint4*>(vc + base);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int k = 0; k < 16; k++) {
                        // Store K unscaled (INT8 in [-127..127] exact in FP16!) and multiply by ksc after QK^T!
                        s_K[tl][d0 + k] = __float2half((float)kp[k]);
                        s_VT[d0 + k][tl] = __float2half((float)vp[k] * vsc);
                    }
                } else {
                    if (c16 == 0) s_ksc[tl] = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) {
                        s_K[tl][d0 + k] = __float2half(0.0f);
                        s_VT[d0 + k][tl] = __float2half(0.0f);
                    }
                }
            }
        }
        __syncthreads();

        // 2. Compute S[16, 32] = Q[16, 128] @ K[32, 128]^T using SM86 FP16 Tensor Cores!
        // Warp wid (0..3) computes 8 columns: n_base = wid * 8 .. wid * 8 + 7!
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
        float sc0 = is_sliding ? scale : (scale * s_ksc[c0]);
        float sc1 = is_sliding ? scale : (scale * s_ksc[c1]);
        auto allow_col = [&](int col) -> bool {
            if (col >= tile_len) return false;
            if (!tree_mask) return true;
            int kp = p0 + col;
            if (kp < base_pos) return true;
            int j = kp - base_pos;
            return ((tmask >> j) & 1u) != 0u;
        };
        s_S[gid][c0]     = allow_col(c0) ? (s0 * sc0) : -1e30f;
        s_S[gid][c1]     = allow_col(c1) ? (s1 * sc1) : -1e30f;
        s_S[gid + 8][c0] = allow_col(c0) ? (s2 * sc0) : -1e30f;
        s_S[gid + 8][c1] = allow_col(c1) ? (s3 * sc1) : -1e30f;
        __syncthreads();

        // 3. Online Softmax across the 32 columns for each of the 16 Q rows!
        // 4 warps each process 4 rows (1 warp = 32 lanes = 32 columns -> ZERO block syncs inside!)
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

        // 4. Rescale O accumulators in registers by s_alpha[gid] / s_alpha[gid+8]
        float al0 = s_alpha[gid];
        float al8 = s_alpha[gid + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al8;
            o_acc[ni][3] *= al8;
        }

        // 5. O[16, 128] += P[16, 32] @ V[32, 128] via SM86 FP16 Tensor Cores!
        // Warp wid owns 32 cols of D: d_base = wid * 32, 4 n8 tiles, k = 0..16, 16..32 (2 steps!)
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

    // Write partial (m, l) and O[16, 128] to global scratch!
    if (threadIdx.x < 16) {
        int h = q_base + threadIdx.x;
        size_t ml_off = (((size_t)t * n_q + h) * n_splits + s) * 2;
        part_ml[ml_off] = s_m[threadIdx.x];
        part_ml[ml_off + 1] = s_l[threadIdx.x];
    }
    int h0 = q_base + gid;
    int h8 = q_base + gid + 8;
    size_t o0_base = (((size_t)t * n_q + h0) * n_splits + s) * 128;
    size_t o8_base = (((size_t)t * n_q + h8) * n_splits + s) * 128;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int dc0 = d_base + ni * 8 + 2 * tid;
        part_o[o0_base + dc0]     = o_acc[ni][0];
        part_o[o0_base + dc0 + 1] = o_acc[ni][1];
        part_o[o8_base + dc0]     = o_acc[ni][2];
        part_o[o8_base + dc0 + 1] = o_acc[ni][3];
    }
}

// Fused Stage-2: Merge n_splits + sigmoid(gate) * bf16(O) + Dynamic INT8 Quant + Group-256 Sum!
// Grid: (M), Block: 512 (16 warps; Q_dim = 2048 under TP=2 or 4096 under TP=1)
extern "C" __global__ void attn_merge_gate_quant_i8_g256(
    const float* __restrict__ part_o,    // [M, n_q, n_splits, 128]
    const float* __restrict__ part_ml,   // [M, n_q, n_splits, 2]
    const uint16_t* __restrict__ qkvg,   // [M, 2*Q_dim + 2*KV_dim]
    int8_t* __restrict__ xq,             // [M, Q_dim] i8
    float* __restrict__ x_scale,         // [M] f32
    float* __restrict__ x_gsum,          // [M, Q_dim/256] f32
    int n_q,
    int n_kv,
    int n_splits
) {
    int t = blockIdx.x;
    int q_dim = n_q * 128;
    int kv_dim = n_kv * 128;
    int stride = 2 * q_dim + 2 * kv_dim;
    const uint16_t* gate_row = qkvg + (size_t)t * stride + q_dim + 2 * kv_dim;

    __shared__ float smem[16];
    __shared__ __align__(16) uint16_t s_out[4096]; // 8 KB
    __shared__ float s_invl[32];
    __shared__ float s_ew[32][16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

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
        float o_bf16 = bf16_to_f32(f32_to_bf16(o_sum * s_invl[h]));
        float gate = bf16_to_f32(gate_row[idx]);
        uint16_t gb = f32_to_bf16(o_bf16 / (1.0f + __expf(-gate)));
        s_out[idx] = gb;
        amax = fmaxf(amax, fabsf(bf16_to_f32(gb)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            smem[0] = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / smem[0];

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

// Wave-3B: 2-Token-Per-CTA Prefill SM86 FP16 Tensor Core GQA-16 FlashAttention!
// Processes 2 consecutive tokens (2 x 16 = 32 Q heads) per CTA sharing K/V tiles -> 2x fewer KV reads!
// Reuses the exact same 32-key tile (s_K[32][130], s_VT[128][34]) for BOTH tokens t0 and t1!
// Grid: (n_kv, ceil(M / 2), 1), Block: 128 (4 warps)
extern "C" __global__ void attn_gqa16_tc_prefill2(
    const uint16_t* __restrict__ q,      // [M, n_q, 128] BF16
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    float* __restrict__ part_o,          // [M, n_q, 1, 128]
    float* __restrict__ part_ml,         // [M, n_q, 1, 2]
    const int32_t* __restrict__ pos_ptr,
    int M,
    int n_q,
    int n_kv,
    int ring_cap,
    int swa_window,
    int is_sliding,
    float scale
) {
    int kvh = blockIdx.x;
    // Longest-tiles-first scheduling (Basalt): process later causal tokens first to prevent tail imbalance!
    int pair_idx = (gridDim.y - 1) - blockIdx.y;
    int t0 = pair_idx * 2;
    int t1 = t0 + 1;
    bool has1 = (t1 < M);
    int q_base = kvh * 16;

    int base_pos = pos_ptr[0];
    int pos0 = base_pos + t0;
    int pos1 = has1 ? (base_pos + t1) : pos0;
    int k_start = is_sliding ? max(0, pos0 - swa_window + 1) : 0;
    int k_end = pos1 + 1;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;

    // 2x Q (8.3 KB) + K (8.3 KB) + VT (8.7 KB) + S (4.4 KB) + P (2.2 KB) = 32 KB -> 3 CTAs/SM!
    __shared__ __align__(16) half s_Q[2][16][130];
    __shared__ __align__(16) half s_K[32][130];
    __shared__ __align__(16) half s_VT[128][34];
    __shared__ float s_S[2][16][34];
    __shared__ __align__(16) half s_P[2][16][34];
    __shared__ float s_m[2][16];
    __shared__ float s_l[2][16];
    __shared__ float s_alpha[2][16];
    __shared__ float s_ksc[32];

    for (int qh = 0; qh < 16; qh++) {
        s_Q[0][qh][threadIdx.x] = __float2half(bf16_to_f32(q[((size_t)t0 * n_q + (q_base + qh)) * 128 + threadIdx.x]));
        if (has1) {
            s_Q[1][qh][threadIdx.x] = __float2half(bf16_to_f32(q[((size_t)t1 * n_q + (q_base + qh)) * 128 + threadIdx.x]));
        }
    }
    if (threadIdx.x < 16) {
        s_m[0][threadIdx.x] = -1e30f; s_l[0][threadIdx.x] = 0.0f;
        s_m[1][threadIdx.x] = -1e30f; s_l[1][threadIdx.x] = 0.0f;
    }
    __syncthreads();

    float o_acc[2][4][4];
    #pragma unroll
    for (int ti = 0; ti < 2; ti++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) o_acc[ti][ni][r] = 0.0f;

    int d_base = wid * 32;

    for (int p0 = k_start; p0 < k_end; p0 += 32) {
        int tile_len = min(32, k_end - p0);
        if (is_sliding) {
            const uint16_t* kc = reinterpret_cast<const uint16_t*>(k_cache);
            const uint16_t* vc = reinterpret_cast<const uint16_t*>(v_cache);
            int r_in_wave = threadIdx.x >> 4;
            int c8 = threadIdx.x & 15;
            int d0 = c8 * 8;
            #pragma unroll
            for (int wave = 0; wave < 4; wave++) {
                int tl = wave * 8 + r_in_wave;
                if (tl < tile_len) {
                    int slot = (p0 + tl) % ring_cap;
                    size_t base = ((size_t)slot * n_kv + kvh) * 128 + d0;
                    uint4 ku = *reinterpret_cast<const uint4*>(kc + base);
                    uint4 vu = *reinterpret_cast<const uint4*>(vc + base);
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&ku);
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vu);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        s_K[tl][d0 + k] = __float2half(bf16_to_f32(kp[k]));
                        s_VT[d0 + k][tl] = __float2half(bf16_to_f32(vp[k]));
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        s_K[tl][d0 + k] = __float2half(0.0f);
                        s_VT[d0 + k][tl] = __float2half(0.0f);
                    }
                }
            }
        } else {
            const int8_t* kc = reinterpret_cast<const int8_t*>(k_cache);
            const int8_t* vc = reinterpret_cast<const int8_t*>(v_cache);
            int r_in_wave = threadIdx.x >> 3;
            int c16 = threadIdx.x & 7;
            int d0 = c16 * 16;
            #pragma unroll
            for (int wave = 0; wave < 2; wave++) {
                int tl = wave * 16 + r_in_wave;
                if (tl < tile_len) {
                    int pos = p0 + tl;
                    size_t sc_idx = (size_t)pos * n_kv + kvh;
                    float ksc = __half2float(k_scale[sc_idx]);
                    float vsc = __half2float(v_scale[sc_idx]);
                    if (c16 == 0) s_ksc[tl] = ksc;
                    size_t base = sc_idx * 128 + d0;
                    uint4 ku = *reinterpret_cast<const uint4*>(kc + base);
                    uint4 vu = *reinterpret_cast<const uint4*>(vc + base);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int k = 0; k < 16; k++) {
                        s_K[tl][d0 + k] = __float2half((float)kp[k]);
                        s_VT[d0 + k][tl] = __float2half((float)vp[k] * vsc);
                    }
                } else {
                    if (c16 == 0) s_ksc[tl] = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 16; k++) {
                        s_K[tl][d0 + k] = __float2half(0.0f);
                        s_VT[d0 + k][tl] = __float2half(0.0f);
                    }
                }
            }
        }
        __syncthreads();

        int kn_base = wid * 8;
        float s0[2] = {0.f, 0.f}, s1[2] = {0.f, 0.f}, s2[2] = {0.f, 0.f}, s3[2] = {0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k0 = ks * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[kn_base + gid][k0 + 2 * tid]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[kn_base + gid][k0 + 8 + 2 * tid]);
            #pragma unroll
            for (int ti = 0; ti < 2; ti++) {
                if (ti == 1 && !has1) continue;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[ti][gid][k0 + 2 * tid]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[ti][gid + 8][k0 + 2 * tid]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[ti][gid][k0 + 8 + 2 * tid]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[ti][gid + 8][k0 + 8 + 2 * tid]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(s0[ti]), "+f"(s1[ti]), "+f"(s2[ti]), "+f"(s3[ti])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        int c0 = kn_base + 2 * tid;
        int c1 = c0 + 1;
        float sc0 = is_sliding ? scale : (scale * s_ksc[c0]);
        float sc1 = is_sliding ? scale : (scale * s_ksc[c1]);
        #pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            if (ti == 1 && !has1) continue;
            int my_pos = (ti == 0) ? pos0 : pos1;
            int my_lo = is_sliding ? max(0, my_pos - swa_window + 1) : 0;
            bool ok0 = (c0 < tile_len) && (p0 + c0 >= my_lo) && (p0 + c0 <= my_pos);
            bool ok1 = (c1 < tile_len) && (p0 + c1 >= my_lo) && (p0 + c1 <= my_pos);
            s_S[ti][gid][c0]     = ok0 ? (s0[ti] * sc0) : -1e30f;
            s_S[ti][gid][c1]     = ok1 ? (s1[ti] * sc1) : -1e30f;
            s_S[ti][gid + 8][c0] = ok0 ? (s2[ti] * sc0) : -1e30f;
            s_S[ti][gid + 8][c1] = ok1 ? (s3[ti] * sc1) : -1e30f;
        }
        __syncthreads();

        #pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            if (ti == 1 && !has1) continue;
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                int row = wid * 4 + r;
                float val = s_S[ti][row][lane];
                float row_max = warp_max(val);
                float prev_m = s_m[ti][row];
                float new_m = fmaxf(prev_m, row_max);
                float p = (val > -1e29f) ? __expf(val - new_m) : 0.0f;
                float p_sum = warp_sum(p);
                s_P[ti][row][lane] = __float2half(p);
                if (lane == 0) {
                    float alpha = (prev_m > -1e29f) ? __expf(prev_m - new_m) : 0.0f;
                    s_alpha[ti][row] = alpha;
                    s_l[ti][row] = s_l[ti][row] * alpha + p_sum;
                    s_m[ti][row] = new_m;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ti = 0; ti < 2; ti++) {
            if (ti == 1 && !has1) continue;
            float al0 = s_alpha[ti][gid];
            float al8 = s_alpha[ti][gid + 8];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                o_acc[ti][ni][0] *= al0;
                o_acc[ti][ni][1] *= al0;
                o_acc[ti][ni][2] *= al8;
                o_acc[ti][ni][3] *= al8;
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int k0 = ks * 16;
            uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
            #pragma unroll
            for (int ti = 0; ti < 2; ti++) {
                pa0[ti] = *reinterpret_cast<const uint32_t*>(&s_P[ti][gid][k0 + 2 * tid]);
                pa1[ti] = *reinterpret_cast<const uint32_t*>(&s_P[ti][gid + 8][k0 + 2 * tid]);
                pa2[ti] = *reinterpret_cast<const uint32_t*>(&s_P[ti][gid][k0 + 8 + 2 * tid]);
                pa3[ti] = *reinterpret_cast<const uint32_t*>(&s_P[ti][gid + 8][k0 + 8 + 2 * tid]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int dr = d_base + ni * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][k0 + 2 * tid]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_VT[dr][k0 + 8 + 2 * tid]);
                #pragma unroll
                for (int ti = 0; ti < 2; ti++) {
                    if (ti == 1 && !has1) continue;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(o_acc[ti][ni][0]), "+f"(o_acc[ti][ni][1]), "+f"(o_acc[ti][ni][2]), "+f"(o_acc[ti][ni][3])
                        : "r"(pa0[ti]), "r"(pa1[ti]), "r"(pa2[ti]), "r"(pa3[ti]), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ti = 0; ti < 2; ti++) {
        if (ti == 1 && !has1) continue;
        int tt = (ti == 0) ? t0 : t1;
        if (threadIdx.x < 16) {
            int h = q_base + threadIdx.x;
            size_t ml_off = ((size_t)tt * n_q + h) * 2;
            part_ml[ml_off] = s_m[ti][threadIdx.x];
            part_ml[ml_off + 1] = s_l[ti][threadIdx.x];
        }
        int h0 = q_base + gid;
        int h8 = q_base + gid + 8;
        size_t o0_base = ((size_t)tt * n_q + h0) * 128;
        size_t o8_base = ((size_t)tt * n_q + h8) * 128;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int dc0 = d_base + ni * 8 + 2 * tid;
            part_o[o0_base + dc0]     = o_acc[ti][ni][0];
            part_o[o0_base + dc0 + 1] = o_acc[ti][ni][1];
            part_o[o8_base + dc0]     = o_acc[ti][ni][2];
            part_o[o8_base + dc0 + 1] = o_acc[ti][ni][3];
        }
    }
}

// Compact Verify-16 Tree accepted path KV entries in-place:
// For i = 1..path_len-1, copies slot (base_pos + path[i]) -> (base_pos + i).
// Safe in-place because topological tree order guarantees path[i] >= i!
// Grid: (n_kv, 1, 1), Block: 128
extern "C" __global__ void compact_tree_kv(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    const int32_t* __restrict__ path_nodes, // [path_len] in ascending depth order
    int base_pos,
    int path_len,
    int n_kv,
    int ring_cap,
    int is_sliding
) {
    int kvh = blockIdx.x;
    int d = threadIdx.x;
    for (int i = 1; i < path_len; i++) {
        int src_idx = path_nodes[i];
        if (src_idx == i) continue;
        int src_pos = base_pos + src_idx;
        int dst_pos = base_pos + i;
        if (is_sliding) {
            int s_slot = src_pos % ring_cap;
            int d_slot = dst_pos % ring_cap;
            size_t s_off = ((size_t)s_slot * n_kv + kvh) * 128 + d;
            size_t d_off = ((size_t)d_slot * n_kv + kvh) * 128 + d;
            reinterpret_cast<uint16_t*>(k_cache)[d_off] = reinterpret_cast<const uint16_t*>(k_cache)[s_off];
            reinterpret_cast<uint16_t*>(v_cache)[d_off] = reinterpret_cast<const uint16_t*>(v_cache)[s_off];
        } else {
            size_t s_sc = (size_t)src_pos * n_kv + kvh;
            size_t d_sc = (size_t)dst_pos * n_kv + kvh;
            size_t s_off = s_sc * 128 + d;
            size_t d_off = d_sc * 128 + d;
            reinterpret_cast<int8_t*>(k_cache)[d_off] = reinterpret_cast<const int8_t*>(k_cache)[s_off];
            reinterpret_cast<int8_t*>(v_cache)[d_off] = reinterpret_cast<const int8_t*>(v_cache)[s_off];
            if (d == 0) {
                k_scale[d_sc] = k_scale[s_sc];
                v_scale[d_sc] = v_scale[s_sc];
            }
        }
    }
}
