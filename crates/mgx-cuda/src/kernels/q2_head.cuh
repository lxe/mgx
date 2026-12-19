#pragma once
#include "common.cuh"

// ============================================================================
// Basalt 2-Bit Q2 LM-Head Proxy (SM86 Native INT8 Tensor Core m16n8k32.u8.s8)
// + Exact FRAC_Q4_G256 Top-128 Rescore!
//
// Cuts lm_head HBM traffic by 37% (336 MB -> 210 MB/GPU) AND eliminates the
// [16, 101024] FP32 logit HBM buffer (6.5 MB/GPU) + topk64_stage1/2 completely!
//
// Layout (for K = 6656 -> 208 groups of 32 = 104 pairs of 32; 32 vocab rows/tile):
//   q2_data : [N_tiles, 104, 32] uint4  (each uint4 = {g0_lo, g0_hi, g1_lo, g1_hi} for 1 row)
//   q2_scale: [N_tiles, 104, 32] half2  (variance-calibrated FP16 scales for g0 and g1)
//
// Bit packing per 16-elem half (k = 0..15):
//   k = 4*t + bb (t in 0..3, bb in 0..3) -> 2-bit code q in {0,1,2,3} at bit (8*bb + 2*t).
//   Unpacks directly into m16n8k32.u8.s8 A-fragment via `(word >> (2*tid)) & 0x03030303u`!
// ============================================================================

__device__ __forceinline__ uint32_t q2_level(float w, float s) {
    return (uint32_t)(w >= -s) + (uint32_t)(w >= 0.0f) + (uint32_t)(w >= s);
}

// One-shot boot packer: FRAC_Q4_G256 lm_head -> Basalt 2-bit Q2 proxy with
// 6-point MSE grid search + L2 variance calibration!
// Grid: (ceil(N / 32), 1, 1), Block: 256 (8 warps, lane = row 0..31 in tile)
extern "C" __global__ void q2_pack_fq4_to_q2(
    const uint32_t* __restrict__ qw,     // [N, K/8] uint32 (packed FRAC_Q4_G256)
    const half2* __restrict__ sc_off,    // [N, K/256] half2 (scale, offset)
    uint4* __restrict__ q2_data,         // [N_tiles, K/64, 32] uint4
    half2* __restrict__ q2_scale,        // [N_tiles, K/64, 32] half2
    int N,
    int K
) {
    int tile = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile * 32 + lane;
    int nw4 = K >> 6; // 6656 / 64 = 104 chunks of 64 elems
    int n_groups256 = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    for (int w4 = wid; w4 < nw4; w4 += 8) {
        size_t dst_idx = ((size_t)tile * nw4 + w4) * 32 + lane;
        if (row >= N) {
            q2_data[dst_idx] = make_uint4(0, 0, 0, 0);
            q2_scale[dst_idx] = __halves2half2(__float2half(0.0f), __float2half(0.0f));
            continue;
        }
        int g256 = w4 >> 2; // 4 chunks of 64 per 256-elem FQ4 group
        float2 so = __half22float2(sc_off[(size_t)row * n_groups256 + g256]);
        float fq_sc = so.x;
        float fq_off = so.y;

        uint32_t words[4];
        half scales[2];

        // Process 2 consecutive 32-element groups (h = 0, 1)
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int g32 = w4 * 2 + h;
            // In FRAC_Q4_G256 repacked layout: 1 uint32 word holds 8 nibbles:
            // low nibbles (bits 0,8,16,24) = elems 0..3, high nibbles (bits 4,12,20,28) = elems 4..7!
            // 32 elems = 4 consecutive uint32 words!
            float wv[32];
            float amax = 0.0f;
            const uint32_t* wptr = qw + (size_t)row * row_words + (size_t)g32 * 4;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                uint32_t pk = wptr[u];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int q_lo = (int)((pk >> (k * 8)) & 0xFu);
                    int q_hi = (int)((pk >> (k * 8 + 4)) & 0xFu);
                    float f_lo = fq_sc * ((float)q_lo + fq_off);
                    float f_hi = fq_sc * ((float)q_hi + fq_off);
                    wv[u * 8 + k] = f_lo;
                    wv[u * 8 + 4 + k] = f_hi;
                    amax = fmaxf(amax, fmaxf(fabsf(f_lo), fabsf(f_hi)));
                }
            }

            // 6-point MSE grid search for optimal FP16 scale
            float best_s = __half2float(__float2half(fmaxf(amax, 1e-12f) / 1.5f));
            float best_err = 1e30f;
            #pragma unroll
            for (int t = 0; t < 6; t++) {
                float cand = __half2float(__float2half(fmaxf(amax, 1e-12f) * (1.0f - 0.1f * (float)t) / 1.5f));
                if (cand <= 0.0f) continue;
                float err = 0.0f;
                #pragma unroll
                for (int l = 0; l < 32; l++) {
                    float r = ((float)q2_level(wv[l], cand) - 1.5f) * cand;
                    float d = r - wv[l];
                    err = __fmaf_rn(d, d, err);
                }
                if (err < best_err) {
                    best_err = err;
                    best_s = cand;
                }
            }

            // Pack into m16n8k32 bit-interleaved layout + L2 variance calibration
            uint32_t p_lo = 0u, p_hi = 0u;
            float ww = 0.0f, wr = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; l++) {
                uint32_t q = q2_level(wv[l], best_s);
                float r = ((float)q - 1.5f) * best_s;
                ww = __fmaf_rn(wv[l], wv[l], ww);
                wr = __fmaf_rn(wv[l], r, wr);
                int c = l >> 4;
                int sub = l & 15;
                int ii = sub >> 2;
                int bb = sub & 3;
                uint32_t shift = (uint32_t)(8 * bb + 2 * ii);
                if (c == 0) p_lo |= (q << shift);
                else        p_hi |= (q << shift);
            }
            float s_cal = best_s;
            if (wr > 1e-12f && ww > 1e-12f) {
                s_cal = best_s * sqrtf(ww / wr);
            }
            words[h * 2 + 0] = p_lo;
            words[h * 2 + 1] = p_hi;
            scales[h] = __float2half(s_cal);
        }

        q2_data[dst_idx] = make_uint4(words[0], words[1], words[2], words[3]);
        q2_scale[dst_idx] = __halves2half2(scales[0], scales[1]);
    }
}

// Compute 32-element activation group sums x_gsum32[M, K/32] from already-quantized xq[M, K] i8!
// Grid: (M, 1, 1), Block: 256 (8 warps; each warp sums 1 group of 32 per iter -> 26 iters, ~3 us!)
extern "C" __global__ void q2_prep_x_gsum32(
    const int8_t* __restrict__ xq,
    float* __restrict__ x_gsum32,
    int K
) {
    int m = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ng32 = K >> 5;
    const int8_t* xrow = xq + (size_t)m * K;
    float* grow = x_gsum32 + (size_t)m * ng32;

    for (int g = wid; g < ng32; g += 8) {
        int v = (int)xrow[g * 32 + lane];
        int s = warp_sum_i32(v);
        if (lane == 0) grow[g] = (float)s;
    }
}

// Stage 1: Basalt Q2 INT8 Tensor Core Screening (m16n8k32.u8.s8)!
// Reads the 210 MB/GPU Q2 proxy ONCE for all M <= 16 tokens simultaneously!
// 4 warps split-K across nw4 = 104 (26 chunks/warp exact) -> 0 weight smem, 0 bank conflicts!
// Outputs top-2 candidate (score, local_row_id) per CTA per token -> gridDim.x * 2 candidates!
// Grid: (328, 1, 1), Block: 128 (4 warps)
extern "C" __global__ void __launch_bounds__(128, 6) lm_head_q2_screen_i8_mma(
    const uint4* __restrict__ q2_data,    // [N_tiles, 104, 32] uint4
    const half2* __restrict__ q2_scale,   // [N_tiles, 104, 32] half2
    const int8_t* __restrict__ xq,        // [M, K] i8 (L2-resident: 106 KB!)
    const float* __restrict__ x_gsum32,   // [M, K/32] f32 (L2-resident: 13 KB!)
    float* __restrict__ cand_val,         // [M, gridDim.x * 2] f32
    int32_t* __restrict__ cand_id,        // [M, gridDim.x * 2] i32 (local row id in 0..N-1)
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3
    int shift = 2 * tid;
    int nw4 = K >> 6;    // 104
    int ng32 = K >> 5;   // 208
    int n_tiles = (N + 31) >> 5;
    int n_ctas = gridDim.x;
    bool two_m = (M > 8);

    // Per-CTA top-2 per token in shared memory + 4-warp split-K reduction buffer
    // sm_red: [4 warps][16 tokens][32 rows] = 8192 B (8 KB!)
    __shared__ float sm_red[4][16][32];
    __shared__ float sm_tv[16][2];
    __shared__ int32_t sm_ti[16][2];

    if (threadIdx.x < 32) {
        int tok = threadIdx.x >> 1;
        int slot = threadIdx.x & 1;
        sm_tv[tok][slot] = -1e30f;
        sm_ti[tok][slot] = -1;
    }
    __syncthreads();

    // Preload xq pointer base
    const int32_t* xq32 = reinterpret_cast<const int32_t*>(xq);
    int k_i32 = K >> 2;

    for (int tile = blockIdx.x; tile < n_tiles; tile += n_ctas) {
        // Accumulators for 2 row-halves (mi=0: rows 0..15, mi=1: rows 16..31) x 2 token-halves (mj=0: 0..7, mj=1: 8..15)
        float acc[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int mj = 0; mj < 2; mj++)
                #pragma unroll
                for (int r = 0; r < 4; r++) acc[mi][mj][r] = 0.0f;

        // 4 warps split-K across nw4 = 104 -> 26 chunks/warp
        for (int w4 = wid; w4 < nw4; w4 += 4) {
            size_t idx = ((size_t)tile * nw4 + w4) * 32 + lane;
            uint4 wd = __ldg(&q2_data[idx]);
            float2 sc = __half22float2(__ldg(&q2_scale[idx]));

            // Process both 32-elem sub-groups h=0 (wd.x, wd.y, sc.x) and h=1 (wd.z, wd.w, sc.y)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t w_lo = (h == 0) ? wd.x : wd.z;
                uint32_t w_hi = (h == 0) ? wd.y : wd.w;
                float sg_lane = (h == 0) ? sc.x : sc.y;
                int g32 = w4 * 2 + h;
                int k_off = g32 * 8; // 32 bytes = 8 int32s

                // Load B fragments (xq) for tokens 0..7 (and 8..15 if M > 8)
                int b0_0 = (gid < M) ? xq32[(size_t)gid * k_i32 + k_off + tid] : 0;
                int b1_0 = (gid < M) ? xq32[(size_t)gid * k_i32 + k_off + 4 + tid] : 0;
                int b0_1 = 0, b1_1 = 0;
                if (two_m) {
                    int m8 = gid + 8;
                    b0_1 = (m8 < M) ? xq32[(size_t)m8 * k_i32 + k_off + tid] : 0;
                    b1_1 = (m8 < M) ? xq32[(size_t)m8 * k_i32 + k_off + 4 + tid] : 0;
                }

                float xs0 = (2 * tid < M) ? x_gsum32[(size_t)(2 * tid) * ng32 + g32] : 0.0f;
                float xs1 = (2 * tid + 1 < M) ? x_gsum32[(size_t)(2 * tid + 1) * ng32 + g32] : 0.0f;
                float xs2 = 0.0f, xs3 = 0.0f;
                if (two_m) {
                    xs2 = (8 + 2 * tid < M) ? x_gsum32[(size_t)(8 + 2 * tid) * ng32 + g32] : 0.0f;
                    xs3 = (8 + 2 * tid + 1 < M) ? x_gsum32[(size_t)(8 + 2 * tid + 1) * ng32 + g32] : 0.0f;
                }

                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    int r0 = mi * 16 + gid;
                    int r8 = r0 + 8;
                    uint32_t a0 = (__shfl_sync(0xffffffffu, w_lo, r0) >> shift) & 0x03030303u;
                    uint32_t a1 = (__shfl_sync(0xffffffffu, w_lo, r8) >> shift) & 0x03030303u;
                    uint32_t a2 = (__shfl_sync(0xffffffffu, w_hi, r0) >> shift) & 0x03030303u;
                    uint32_t a3 = (__shfl_sync(0xffffffffu, w_hi, r8) >> shift) & 0x03030303u;
                    float sg0 = __shfl_sync(0xffffffffu, sg_lane, r0);
                    float sg8 = __shfl_sync(0xffffffffu, sg_lane, r8);

                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0)
                    );
                    acc[mi][0][0] = __fmaf_rn(sg0, __fmaf_rn(-1.5f, xs0, (float)d0), acc[mi][0][0]);
                    acc[mi][0][1] = __fmaf_rn(sg0, __fmaf_rn(-1.5f, xs1, (float)d1), acc[mi][0][1]);
                    acc[mi][0][2] = __fmaf_rn(sg8, __fmaf_rn(-1.5f, xs0, (float)d2), acc[mi][0][2]);
                    acc[mi][0][3] = __fmaf_rn(sg8, __fmaf_rn(-1.5f, xs1, (float)d3), acc[mi][0][3]);

                    if (two_m) {
                        int e0 = 0, e1 = 0, e2 = 0, e3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+r"(e0), "+r"(e1), "+r"(e2), "+r"(e3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1)
                        );
                        acc[mi][1][0] = __fmaf_rn(sg0, __fmaf_rn(-1.5f, xs2, (float)e0), acc[mi][1][0]);
                        acc[mi][1][1] = __fmaf_rn(sg0, __fmaf_rn(-1.5f, xs3, (float)e1), acc[mi][1][1]);
                        acc[mi][1][2] = __fmaf_rn(sg8, __fmaf_rn(-1.5f, xs2, (float)e2), acc[mi][1][2]);
                        acc[mi][1][3] = __fmaf_rn(sg8, __fmaf_rn(-1.5f, xs3, (float)e3), acc[mi][1][3]);
                    }
                }
            }
        }

        // Write partial split-K sums into sm_red[wid][tok][row]
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            int r0 = mi * 16 + gid;
            int r8 = r0 + 8;
            sm_red[wid][2 * tid][r0]     = acc[mi][0][0];
            sm_red[wid][2 * tid + 1][r0] = acc[mi][0][1];
            sm_red[wid][2 * tid][r8]     = acc[mi][0][2];
            sm_red[wid][2 * tid + 1][r8] = acc[mi][0][3];
            if (two_m) {
                sm_red[wid][8 + 2 * tid][r0]     = acc[mi][1][0];
                sm_red[wid][8 + 2 * tid + 1][r0] = acc[mi][1][1];
                sm_red[wid][8 + 2 * tid][r8]     = acc[mi][1][2];
                sm_red[wid][8 + 2 * tid + 1][r8] = acc[mi][1][3];
            }
        }
        __syncthreads();

        // Reduce 4 warps and update CTA top-2 for each token (4 warps x 4 tokens = 16 tokens!)
        for (int tok = wid; tok < M; tok += 4) {
            int grow = tile * 32 + lane;
            float val = (grow < N)
                ? (sm_red[0][tok][lane] + sm_red[1][tok][lane] + sm_red[2][tok][lane] + sm_red[3][tok][lane])
                : -1e30f;

            // Find best #1 in this 32-row tile
            float b1 = val;
            int i1 = grow;
            int l1 = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, b1, off);
                int oi = __shfl_xor_sync(0xffffffffu, i1, off);
                int ol = __shfl_xor_sync(0xffffffffu, l1, off);
                if (ov > b1) { b1 = ov; i1 = oi; l1 = ol; }
            }
            // Find best #2 in this 32-row tile
            float val2 = (lane == l1) ? -1e30f : val;
            float b2 = val2;
            int i2 = grow;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, b2, off);
                int oi = __shfl_xor_sync(0xffffffffu, i2, off);
                if (ov > b2) { b2 = ov; i2 = oi; }
            }

            if (lane == 0) {
                // Merge (b1, i1) and (b2, i2) into sm_tv[tok][0..1]
                float t0 = sm_tv[tok][0], t1 = sm_tv[tok][1];
                int32_t id0 = sm_ti[tok][0], id1 = sm_ti[tok][1];
                if (b1 > t0) { t1 = t0; id1 = id0; t0 = b1; id0 = i1; }
                else if (b1 > t1) { t1 = b1; id1 = i1; }
                if (b2 > t0) { t1 = t0; id1 = id0; t0 = b2; id0 = i2; }
                else if (b2 > t1) { t1 = b2; id1 = i2; }
                sm_tv[tok][0] = t0; sm_ti[tok][0] = id0;
                sm_tv[tok][1] = t1; sm_ti[tok][1] = id1;
            }
        }
        __syncthreads();
    }

    // Store CTA's top-2 per token
    if (threadIdx.x < 32) {
        int tok = threadIdx.x >> 1;
        int slot = threadIdx.x & 1;
        if (tok < M) {
            cand_val[(size_t)tok * (n_ctas * 2) + blockIdx.x * 2 + slot] = sm_tv[tok][slot];
            cand_id[(size_t)tok * (n_ctas * 2) + blockIdx.x * 2 + slot] = sm_ti[tok][slot];
        }
    }
}

// Stage 2: Sharded Top-128 Selection + 100% EXACT FRAC_Q4_G256 Rescore!
// Splits `n_cands` (656) into 8 disjoint shards (1 per warp), extracts top-16 per shard -> 128 candidates,
// evaluates all 128 exact FRAC_Q4_G256 rows (16 rows/warp via __dp4a), applies out_mult + softcap,
// and writes sorted top-`k_out` (16 for DFlash-2, 64 for Target) to (out_val, out_id)!
// Grid: (M, 1, 1), Block: 256 (8 warps)
extern "C" __global__ void lm_head_fq4_rescore_top128(
    const uint32_t* __restrict__ qw,       // [N_shard, K/8] exact FRAC_Q4_G256
    const half2* __restrict__ sc_off,      // [N_shard, K/256] exact scales/offsets
    const int8_t* __restrict__ xq,         // [M, K] i8
    const float* __restrict__ x_scale,     // [M] f32
    const float* __restrict__ x_gsum,      // [M, K/256] f32
    const float* __restrict__ cand_val,    // [M, n_cands] f32
    const int32_t* __restrict__ cand_id,   // [M, n_cands] i32 (local row id)
    float* __restrict__ out_val,           // [M, k_out] f32
    int32_t* __restrict__ out_id,          // [M, k_out] i32 (global token id = local + vocab_offset)
    int n_cands,
    int K,
    int vocab_offset,
    int k_out,
    float out_mult,
    float softcap
) {
    int m = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const float* cval = cand_val + (size_t)m * n_cands;
    const int32_t* cid = cand_id + (size_t)m * n_cands;

    // 1. Each warp wid extracts top-16 from its disjoint shard [shard_lo, shard_hi)
    int shard_sz = (n_cands + 7) >> 3;
    int s_lo = wid * shard_sz;
    int s_hi = min(n_cands, s_lo + shard_sz);

    // Cache shard in shared memory (max 128 entries/warp -> 1024 total, 8 KB)
    __shared__ float s_cv[1024];
    __shared__ int32_t s_ci[1024];
    for (int i = threadIdx.x; i < n_cands; i += 256) {
        s_cv[i] = cval[i];
        s_ci[i] = cid[i];
    }
    __syncthreads();

    int32_t my_rows[16];
    for (int k = 0; k < 16; k++) {
        float bv = -1e30f;
        int32_t bi = -1;
        int best_idx = -1;
        for (int i = s_lo + lane; i < s_hi; i += 32) {
            float v = s_cv[i];
            if (v > bv) {
                bv = v;
                bi = s_ci[i];
                best_idx = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int oidx = __shfl_xor_sync(0xffffffffu, best_idx, off);
            if (ov > bv || (ov == bv && oi > bi)) {
                bv = ov; bi = oi; best_idx = oidx;
            }
        }
        my_rows[k] = __shfl_sync(0xffffffffu, bi, 0);
        int bidx0 = __shfl_sync(0xffffffffu, best_idx, 0);
        if (lane == 0 && bidx0 >= 0) {
            s_cv[bidx0] = -1e30f;
        }
    }

    // 2. Exact FRAC_Q4_G256 __dp4a evaluation of all 128 candidate rows (16 rows/warp, 2 at a time!)
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);
    const int2* x_row = reinterpret_cast<const int2*>(xq + (size_t)m * K);
    const float* gs_row = x_gsum + (size_t)m * n_groups;
    float sc_final = x_scale[m] * out_mult;

    __shared__ float s_res_v[128];
    __shared__ int32_t s_res_i[128];

    for (int pair = 0; pair < 8; pair++) {
        int r0 = my_rows[pair * 2];
        int r1 = my_rows[pair * 2 + 1];
        float acc0 = 0.0f, acc1 = 0.0f;
        bool h0 = (r0 >= 0);
        bool h1 = (r1 >= 0);
        const uint32_t* w0_row = h0 ? (qw + (size_t)r0 * row_words) : qw;
        const uint32_t* w1_row = h1 ? (qw + (size_t)r1 * row_words) : qw;
        const half2* so0_row = h0 ? (sc_off + (size_t)r0 * n_groups) : sc_off;
        const half2* so1_row = h1 ? (sc_off + (size_t)r1 * n_groups) : sc_off;

        for (int g = 0; g < n_groups; g++) {
            int idx = (g << 5) + lane;
            int2 xv = x_row[idx];
            uint32_t w0 = h0 ? w0_row[idx] : 0u;
            uint32_t w1 = h1 ? w1_row[idx] : 0u;
            int d0 = __dp4a((int)(w0 & 0x0F0F0F0Fu), xv.x, 0);
            d0 = __dp4a((int)((w0 >> 4) & 0x0F0F0F0Fu), xv.y, d0);
            int d1 = __dp4a((int)(w1 & 0x0F0F0F0Fu), xv.x, 0);
            d1 = __dp4a((int)((w1 >> 4) & 0x0F0F0F0Fu), xv.y, d1);
            d0 = warp_sum_i32(d0);
            d1 = warp_sum_i32(d1);
            if (lane == 0) {
                float gs = gs_row[g];
                if (h0) {
                    float2 f0 = __half22float2(so0_row[g]);
                    acc0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs, (float)d0), acc0);
                }
                if (h1) {
                    float2 f1 = __half22float2(so1_row[g]);
                    acc1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs, (float)d1), acc1);
                }
            }
        }
        if (lane == 0) {
            auto cap = [&](float v) -> float {
                return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
            };
            s_res_v[wid * 16 + pair * 2]     = h0 ? cap(acc0 * sc_final) : -1e30f;
            s_res_i[wid * 16 + pair * 2]     = h0 ? (vocab_offset + r0) : -1;
            s_res_v[wid * 16 + pair * 2 + 1] = h1 ? cap(acc1 * sc_final) : -1e30f;
            s_res_i[wid * 16 + pair * 2 + 1] = h1 ? (vocab_offset + r1) : -1;
        }
    }
    __syncthreads();

    // 3. Extract sorted top-k_out (16 or 64) from the 128 exact rescored candidates!
    // Single warp (wid == 0) handles 4 items/lane = 128 items -> k_out iterations (< 4 us!)
    if (wid == 0) {
        float lv[4];
        int32_t li[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            lv[j] = s_res_v[j * 32 + lane];
            li[j] = s_res_i[j * 32 + lane];
        }
        for (int k = 0; k < k_out; k++) {
            float bv = lv[0];
            int32_t bi = li[0];
            int bj = 0;
            #pragma unroll
            for (int j = 1; j < 4; j++) {
                if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                    bv = lv[j]; bi = li[j]; bj = j;
                }
            }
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
                out_val[(size_t)m * k_out + k] = bv;
                out_id[(size_t)m * k_out + k] = bi;
            }
            if (lane == bl) {
                lv[bj] = -1e30f;
                li[bj] = 0x7fffffff;
            }
        }
        __threadfence_system();
    }
}
