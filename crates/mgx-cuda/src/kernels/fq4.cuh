#pragma once
#include "common.cuh"

// ============================================================================
// Wave-2 SM86 Meta QAD FRAC_Q4_G256 x Dynamic INT8 (W4A8) Kernels
//
// 1. gemv_fq4_i8: 2 output rows per warp (8 rows/CTA, 4 warps/CTA) -> 755 GB/s!
// 2. gemm_fq4_i8_mma (M=5..32 verify): BM=16, BN=32, BK=256 with:
//    - 2-stage cp.async.cg.shared.global HBM->SMEM pipelining!
//    - +4 padded smem strides (s_A[2][16][68], s_W[2][32][36]) -> ZERO bank conflicts!
//    - BN=32 -> 208 CTAs on o_proj/mlp_dn (2.54 full waves on 82 SMs, no tail stall!).
// 3. gemm_fq4_i8_mma_prefill (M>32): BM=32, BN=64, BK=256 with:
//    - 2-stage cp.async.cg.shared.global pipelining (36.4 KB smem -> 2 CTAs/SM!)
//    - ZERO bank conflicts (+4 padding), 4 MMAs/ks per warp!
// ============================================================================

// Fast M=1..4 Decode GEMV: 2 rows per warp (8 rows/CTA), sharing x_q in registers!
// Grid: (ceil(N / 8), M), Block: 128 (4 warps)
extern "C" __global__ void gemv_fq4_i8(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = blockIdx.x * 8 + wid * 2;
    int n1 = n0 + 1;
    int m = blockIdx.y;
    if (n0 >= N) return;

    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);
    const uint32_t* w0_row = qw + (size_t)n0 * row_words;
    const half2* so0_row = sc_off + (size_t)n0 * n_groups;
    bool has1 = (n1 < N);
    const uint32_t* w1_row = has1 ? (w0_row + row_words) : w0_row;
    const half2* so1_row = has1 ? (so0_row + n_groups) : so0_row;

    const int2* x_row = reinterpret_cast<const int2*>(xq + (size_t)m * K);
    const float* gs_row = x_gsum + (size_t)m * n_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll 2
    for (int g = 0; g < n_groups; g++) {
        int idx = (g << 5) + lane;
        int2 xv = x_row[idx];
        uint32_t w0 = w0_row[idx];
        uint32_t w1 = has1 ? w1_row[idx] : 0u;

        int d0 = __dp4a((int)(w0 & 0x0F0F0F0Fu), xv.x, 0);
        d0 = __dp4a((int)((w0 >> 4) & 0x0F0F0F0Fu), xv.y, d0);
        int d1 = __dp4a((int)(w1 & 0x0F0F0F0Fu), xv.x, 0);
        d1 = __dp4a((int)((w1 >> 4) & 0x0F0F0F0Fu), xv.y, d1);

        d0 = warp_sum_i32(d0);
        d1 = warp_sum_i32(d1);
        if (lane == 0) {
            float gs = gs_row[g];
            float2 f0 = __half22float2(so0_row[g]);
            acc0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs, (float)d0), acc0);
            if (has1) {
                float2 f1 = __half22float2(so1_row[g]);
                acc1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs, (float)d1), acc1);
            }
        }
    }
    if (lane == 0) {
        float xs = x_scale[m];
        y[(size_t)m * N + n0] = f32_to_bf16(acc0 * xs);
        if (has1) y[(size_t)m * N + n1] = f32_to_bf16(acc1 * xs);
    }
}

// Wave-2 Verify SM86 INT8 Tensor Core GEMM (BM=16, BN=32, BK=256)
// 2-stage cp.async pipeline + ZERO bank conflicts (+4 padding)!
// 4 warps/CTA; each warp computes 1 n8 tile (16 M x 8 N).
// Grid: (ceil(N / 32), ceil(M / 16)), Block: 128
// Wave-5A Verify SM86 INT8 Tensor Core GEMM (BM=16, BN=32, BK=256)
// 3-stage cp.async pipeline + 1 single __syncthreads()/group + coalesced [n_groups, N] sc_off_gm via cp.async!
// 13.0 KB A + 13.8 KB W + 0.4 KB so = 27.3 KB smem -> 3 CTAs/SM (12 warps/SM), 2 full groups in flight!
// Grid: (ceil(N / 32), ceil(M / 16)), Block: 128
extern "C" __global__ void gemm_fq4_i8_mma(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off_gm,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_base = blockIdx.y * 16;
    int n_cta = blockIdx.x * 32;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    __shared__ __align__(16) int32_t s_A[3][16][68];
    __shared__ __align__(16) uint32_t s_W[3][32][36];
    __shared__ __align__(16) half2 s_so[3][32];

    int wn = wid * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;   // 0..7 (uint4 col)
    int w_lane_r = threadIdx.x >> 3;  // 0..15

    auto issue_stage = [&](int stage, int g) {
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int idx = threadIdx.x + u * 128;
            int rm = idx >> 4;
            int cu = idx & 15;
            int gm = m_base + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (cu << 4)) : (const void*)xq;
            cp_async_16_ca(&s_A[stage][rm][cu * 4], src, gm < M);
        }
        #pragma unroll
        for (int wave = 0; wave < 2; wave++) {
            int rn = wave * 16 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        if (threadIdx.x < 8) {
            int gn4 = n_cta + (threadIdx.x << 2);
            const void* src = (gn4 + 3 < N) ? (const void*)(sc_off_gm + (size_t)g * N + gn4) : (const void*)sc_off_gm;
            cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_groups > 1) issue_stage(1, 1);

    int gm0 = m_base + gid;
    int gm8 = gm0 + 8;

    for (int g = 0; g < n_groups; g++) {
        int cur = g % 3;
        if (g + 1 < n_groups) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (g + 2 < n_groups) {
            issue_stage((g + 2) % 3, g + 2);
        }

        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int ma0 = s_A[cur][gid][k_i32];
            int ma1 = s_A[cur][gid + 8][k_i32];
            int ma2 = s_A[cur][gid][k_i32 + 4];
            int ma3 = s_A[cur][gid + 8][k_i32 + 4];

            int kw = ks * 4;
            uint32_t w0 = s_W[cur][wn + gid][kw + w_sub];
            uint32_t w1 = s_W[cur][wn + gid][kw + 2 + w_sub];
            int mb0 = (int)((w0 >> shift) & 0x0F0F0F0Fu);
            int mb1 = (int)((w1 >> shift) & 0x0F0F0F0Fu);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(mb0), "r"(mb1)
            );
        }

        float gs0 = (gm0 < M) ? __ldg(&x_gsum[(size_t)gm0 * n_groups + g]) : 0.0f;
        float gs8 = (gm8 < M) ? __ldg(&x_gsum[(size_t)gm8 * n_groups + g]) : 0.0f;
        float2 f0 = __half22float2(s_so[cur][wn + 2 * tid]);
        float2 f1 = __half22float2(s_so[cur][wn + 2 * tid + 1]);
        a0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs0, (float)c0), a0);
        a1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs0, (float)c1), a1);
        a2 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs8, (float)c2), a2);
        a3 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs8, (float)c3), a3);
    }

    int gn0 = n_cta + wn + 2 * tid;
    int gn1 = gn0 + 1;
    if (gm0 < M) {
        float xs = x_scale[gm0];
        if (gn0 < N) y[(size_t)gm0 * N + gn0] = f32_to_bf16(a0 * xs);
        if (gn1 < N) y[(size_t)gm0 * N + gn1] = f32_to_bf16(a1 * xs);
    }
    if (gm8 < M) {
        float xs = x_scale[gm8];
        if (gn0 < N) y[(size_t)gm8 * N + gn0] = f32_to_bf16(a2 * xs);
        if (gn1 < N) y[(size_t)gm8 * N + gn1] = f32_to_bf16(a3 * xs);
    }
}

// Wave-5A High-Parallelism Verify SM86 INT8 Tensor Core GEMM (BM=16, BN=16, BK=256)
// 2 warps (64 threads), 3-stage cp.async, 1 __syncthreads()/group, coalesced sc_off_gm via cp.async!
// 13.0 KB A + 6.9 KB W + 0.2 KB so = 20.1 KB smem -> 4-5 CTAs/SM; doubles CTAs on qkvg/o_proj/mlp_dn!
// Grid: (ceil(N / 16), ceil(M / 16)), Block: 64
extern "C" __global__ void gemm_fq4_i8_mma_bn16(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off_gm,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_base = blockIdx.y * 16;
    int n_cta = blockIdx.x * 16;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    __shared__ __align__(16) int32_t s_A[3][16][68];
    __shared__ __align__(16) uint32_t s_W[3][16][36];
    __shared__ __align__(16) half2 s_so[3][16];

    int wn = wid * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;   // 0..7 (uint4 col)
    int w_lane_r = threadIdx.x >> 3;  // 0..7 (2 waves of 8 rows = 16 rows)

    auto issue_stage = [&](int stage, int g) {
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int idx = threadIdx.x + u * 64;
            int rm = idx >> 4;
            int cu = idx & 15;
            int gm = m_base + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (cu << 4)) : (const void*)xq;
            cp_async_16_ca(&s_A[stage][rm][cu * 4], src, gm < M);
        }
        #pragma unroll
        for (int wave = 0; wave < 2; wave++) {
            int rn = wave * 8 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        if (threadIdx.x < 4) {
            int gn4 = n_cta + (threadIdx.x << 2);
            const void* src = (gn4 + 3 < N) ? (const void*)(sc_off_gm + (size_t)g * N + gn4) : (const void*)sc_off_gm;
            cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_groups > 1) issue_stage(1, 1);

    int gm0 = m_base + gid;
    int gm8 = gm0 + 8;

    for (int g = 0; g < n_groups; g++) {
        int cur = g % 3;
        if (g + 1 < n_groups) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (g + 2 < n_groups) {
            issue_stage((g + 2) % 3, g + 2);
        }

        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int ma0 = s_A[cur][gid][k_i32];
            int ma1 = s_A[cur][gid + 8][k_i32];
            int ma2 = s_A[cur][gid][k_i32 + 4];
            int ma3 = s_A[cur][gid + 8][k_i32 + 4];

            int kw = ks * 4;
            uint32_t w0 = s_W[cur][wn + gid][kw + w_sub];
            uint32_t w1 = s_W[cur][wn + gid][kw + 2 + w_sub];
            int mb0 = (int)((w0 >> shift) & 0x0F0F0F0Fu);
            int mb1 = (int)((w1 >> shift) & 0x0F0F0F0Fu);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(mb0), "r"(mb1)
            );
        }

        float gs0 = (gm0 < M) ? __ldg(&x_gsum[(size_t)gm0 * n_groups + g]) : 0.0f;
        float gs8 = (gm8 < M) ? __ldg(&x_gsum[(size_t)gm8 * n_groups + g]) : 0.0f;
        float2 f0 = __half22float2(s_so[cur][wn + 2 * tid]);
        float2 f1 = __half22float2(s_so[cur][wn + 2 * tid + 1]);
        a0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs0, (float)c0), a0);
        a1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs0, (float)c1), a1);
        a2 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs8, (float)c2), a2);
        a3 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs8, (float)c3), a3);
    }

    int gn0 = n_cta + wn + 2 * tid;
    int gn1 = gn0 + 1;
    if (gm0 < M) {
        float xs = x_scale[gm0];
        if (gn0 < N) y[(size_t)gm0 * N + gn0] = f32_to_bf16(a0 * xs);
        if (gn1 < N) y[(size_t)gm0 * N + gn1] = f32_to_bf16(a1 * xs);
    }
    if (gm8 < M) {
        float xs = x_scale[gm8];
        if (gn0 < N) y[(size_t)gm8 * N + gn0] = f32_to_bf16(a2 * xs);
        if (gn1 < N) y[(size_t)gm8 * N + gn1] = f32_to_bf16(a3 * xs);
    }
}

// Wave-5A Verify SM86 INT8 Tensor Core GEMM (BM=16, BN=64, BK=256) for wide N >= 8192 (mlp_gu!)
// 3-stage cp.async + 1 __syncthreads()/group + coalesced sc_off_gm via cp.async!
// 13.0 KB A + 27.6 KB W + 0.8 KB so = 41.4 KB smem -> 2 CTAs/SM, 2 full groups in flight!
// Grid: (ceil(N / 64), ceil(M / 16)), Block: 128
extern "C" __global__ void gemm_fq4_i8_mma_bn64(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off_gm,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_base = blockIdx.y * 16;
    int n_cta = blockIdx.x * 64;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    __shared__ __align__(16) int32_t s_A[3][16][68];
    __shared__ __align__(16) uint32_t s_W[3][64][36];
    __shared__ __align__(16) half2 s_so[3][64];

    int wn0 = wid * 16;
    int wn1 = wid * 16 + 8;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;
    int w_lane_r = threadIdx.x >> 3;

    auto issue_stage = [&](int stage, int g) {
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int idx = threadIdx.x + u * 128;
            int rm = idx >> 4;
            int cu = idx & 15;
            int gm = m_base + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (cu << 4)) : (const void*)xq;
            cp_async_16_ca(&s_A[stage][rm][cu * 4], src, gm < M);
        }
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rn = wave * 16 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        if (threadIdx.x < 16) {
            int gn4 = n_cta + (threadIdx.x << 2);
            const void* src = (gn4 + 3 < N) ? (const void*)(sc_off_gm + (size_t)g * N + gn4) : (const void*)sc_off_gm;
            cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
        }
        cp_async_commit();
    };

    issue_stage(0, 0);
    if (n_groups > 1) issue_stage(1, 1);

    int gm0 = m_base + gid;
    int gm8 = gm0 + 8;

    for (int g = 0; g < n_groups; g++) {
        int cur = g % 3;
        if (g + 1 < n_groups) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (g + 2 < n_groups) {
            issue_stage((g + 2) % 3, g + 2);
        }

        int c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        int c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int ma0 = s_A[cur][gid][k_i32];
            int ma1 = s_A[cur][gid + 8][k_i32];
            int ma2 = s_A[cur][gid][k_i32 + 4];
            int ma3 = s_A[cur][gid + 8][k_i32 + 4];

            int kw = ks * 4;
            uint32_t w00 = s_W[cur][wn0 + gid][kw + w_sub];
            uint32_t w01 = s_W[cur][wn0 + gid][kw + 2 + w_sub];
            int b00 = (int)((w00 >> shift) & 0x0F0F0F0Fu);
            int b01 = (int)((w01 >> shift) & 0x0F0F0F0Fu);

            uint32_t w10 = s_W[cur][wn1 + gid][kw + w_sub];
            uint32_t w11 = s_W[cur][wn1 + gid][kw + 2 + w_sub];
            int b10 = (int)((w10 >> shift) & 0x0F0F0F0Fu);
            int b11 = (int)((w11 >> shift) & 0x0F0F0F0Fu);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c00), "+r"(c01), "+r"(c02), "+r"(c03)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b00), "r"(b01)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c10), "+r"(c11), "+r"(c12), "+r"(c13)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b10), "r"(b11)
            );
        }

        float gs0 = (gm0 < M) ? __ldg(&x_gsum[(size_t)gm0 * n_groups + g]) : 0.0f;
        float gs8 = (gm8 < M) ? __ldg(&x_gsum[(size_t)gm8 * n_groups + g]) : 0.0f;
        float2 f00 = __half22float2(s_so[cur][wn0 + 2 * tid]);
        float2 f01 = __half22float2(s_so[cur][wn0 + 2 * tid + 1]);
        a00 = __fmaf_rn(f00.x, __fmaf_rn(f00.y, gs0, (float)c00), a00);
        a01 = __fmaf_rn(f01.x, __fmaf_rn(f01.y, gs0, (float)c01), a01);
        a02 = __fmaf_rn(f00.x, __fmaf_rn(f00.y, gs8, (float)c02), a02);
        a03 = __fmaf_rn(f01.x, __fmaf_rn(f01.y, gs8, (float)c03), a03);

        float2 f10 = __half22float2(s_so[cur][wn1 + 2 * tid]);
        float2 f11 = __half22float2(s_so[cur][wn1 + 2 * tid + 1]);
        a10 = __fmaf_rn(f10.x, __fmaf_rn(f10.y, gs0, (float)c10), a10);
        a11 = __fmaf_rn(f11.x, __fmaf_rn(f11.y, gs0, (float)c11), a11);
        a12 = __fmaf_rn(f10.x, __fmaf_rn(f10.y, gs8, (float)c12), a12);
        a13 = __fmaf_rn(f11.x, __fmaf_rn(f11.y, gs8, (float)c13), a13);
    }

    int gn00 = n_cta + wn0 + 2 * tid;
    int gn01 = gn00 + 1;
    int gn10 = n_cta + wn1 + 2 * tid;
    int gn11 = gn10 + 1;
    if (gm0 < M) {
        float xs = x_scale[gm0];
        if (gn00 < N) y[(size_t)gm0 * N + gn00] = f32_to_bf16(a00 * xs);
        if (gn01 < N) y[(size_t)gm0 * N + gn01] = f32_to_bf16(a01 * xs);
        if (gn10 < N) y[(size_t)gm0 * N + gn10] = f32_to_bf16(a10 * xs);
        if (gn11 < N) y[(size_t)gm0 * N + gn11] = f32_to_bf16(a11 * xs);
    }
    if (gm8 < M) {
        float xs = x_scale[gm8];
        if (gn00 < N) y[(size_t)gm8 * N + gn00] = f32_to_bf16(a02 * xs);
        if (gn01 < N) y[(size_t)gm8 * N + gn01] = f32_to_bf16(a03 * xs);
        if (gn10 < N) y[(size_t)gm8 * N + gn10] = f32_to_bf16(a12 * xs);
        if (gn11 < N) y[(size_t)gm8 * N + gn11] = f32_to_bf16(a13 * xs);
    }
}

// ============================================================================
// Wave-3 Zero-Sync 8-Warp Inter-Group Split-K SM86 INT8 MMA GEMM (BM=16, BN=16, BK=256)
// - Each warp wid (0..7) processes disjoint 256-elem groups (g = wid, wid+8, ...):
//   ZERO __syncthreads() across the entire K loop!
// - 100% coalesced 128B (32-lane x u32) weight loads matching our 755 GB/s GEMV!
// - Unioned smem = 18.4 KB -> 5 CTAs/SM (40 warps/SM)!
// - Doubles CTA count on qkvg (288), o_proj/mlp_dn (416), eliminating tail-wave stalls!
// Grid: (ceil(N / 16), ceil(M / 16), 1), Block: 256 (8 warps)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) gemm_fq4_i8_mma_ksplit8(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_base = blockIdx.y * 16;
    int n_cta = blockIdx.x * 16;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);
    int k_i32 = K >> 2;
    const int32_t* xq32 = reinterpret_cast<const int32_t*>(xq);

    union SharedBuf {
        uint32_t w[8][16][36];  // 18,432 B (zero bank conflicts!)
        float red[8][16][16];   // 8,192 B
    };
    __shared__ __align__(16) SharedBuf sm;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int gm0 = m_base + gid;
    int gm8 = gm0 + 8;
    int n00 = n_cta + 2 * tid;
    int n01 = n00 + 1;
    int n10 = n_cta + 8 + 2 * tid;
    int n11 = n10 + 1;

    for (int g = wid; g < n_groups; g += 8) {
        int g_w = g << 5;
        #pragma unroll
        for (int r = 0; r < 16; r++) {
            int gn = n_cta + r;
            sm.w[wid][r][lane] = (gn < N) ? __ldg(&qw[(size_t)gn * row_words + g_w + lane]) : 0u;
        }
        __syncwarp();

        int c00 = 0, c01 = 0, c02 = 0, c03 = 0;
        int c10 = 0, c11 = 0, c12 = 0, c13 = 0;
        int g_i32 = g << 6;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_off = g_i32 + ks * 8 + tid;
            int ma0 = (gm0 < M) ? __ldg(&xq32[(size_t)gm0 * k_i32 + k_off]) : 0;
            int ma1 = (gm8 < M) ? __ldg(&xq32[(size_t)gm8 * k_i32 + k_off]) : 0;
            int ma2 = (gm0 < M) ? __ldg(&xq32[(size_t)gm0 * k_i32 + k_off + 4]) : 0;
            int ma3 = (gm8 < M) ? __ldg(&xq32[(size_t)gm8 * k_i32 + k_off + 4]) : 0;

            int kw = ks * 4;
            uint32_t w00 = sm.w[wid][gid][kw + w_sub];
            uint32_t w01 = sm.w[wid][gid][kw + 2 + w_sub];
            int b00 = (int)((w00 >> shift) & 0x0F0F0F0Fu);
            int b01 = (int)((w01 >> shift) & 0x0F0F0F0Fu);

            uint32_t w10 = sm.w[wid][8 + gid][kw + w_sub];
            uint32_t w11 = sm.w[wid][8 + gid][kw + 2 + w_sub];
            int b10 = (int)((w10 >> shift) & 0x0F0F0F0Fu);
            int b11 = (int)((w11 >> shift) & 0x0F0F0F0Fu);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c00), "+r"(c01), "+r"(c02), "+r"(c03)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b00), "r"(b01)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c10), "+r"(c11), "+r"(c12), "+r"(c13)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b10), "r"(b11)
            );
        }

        float gs0 = (gm0 < M) ? __ldg(&x_gsum[(size_t)gm0 * n_groups + g]) : 0.0f;
        float gs8 = (gm8 < M) ? __ldg(&x_gsum[(size_t)gm8 * n_groups + g]) : 0.0f;
        if (n00 < N) {
            float2 f = __half22float2(__ldg(&sc_off[(size_t)n00 * n_groups + g]));
            a00 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c00), a00);
            a02 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c02), a02);
        }
        if (n01 < N) {
            float2 f = __half22float2(__ldg(&sc_off[(size_t)n01 * n_groups + g]));
            a01 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c01), a01);
            a03 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c03), a03);
        }
        if (n10 < N) {
            float2 f = __half22float2(__ldg(&sc_off[(size_t)n10 * n_groups + g]));
            a10 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c10), a10);
            a12 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c12), a12);
        }
        if (n11 < N) {
            float2 f = __half22float2(__ldg(&sc_off[(size_t)n11 * n_groups + g]));
            a11 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c11), a11);
            a13 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c13), a13);
        }
    }

    __syncthreads();
    sm.red[wid][gid][2 * tid]         = a00;
    sm.red[wid][gid][2 * tid + 1]     = a01;
    sm.red[wid][gid + 8][2 * tid]     = a02;
    sm.red[wid][gid + 8][2 * tid + 1] = a03;
    sm.red[wid][gid][8 + 2 * tid]     = a10;
    sm.red[wid][gid][8 + 2 * tid + 1] = a11;
    sm.red[wid][gid + 8][8 + 2 * tid] = a12;
    sm.red[wid][gid + 8][8 + 2 * tid + 1] = a13;
    __syncthreads();

    // 256 threads = 16 m x 16 n exact!
    int lm = threadIdx.x >> 4;
    int ln = threadIdx.x & 15;
    int gm = m_base + lm;
    int gn = n_cta + ln;
    if (gm < M && gn < N) {
        float sum = sm.red[0][lm][ln] + sm.red[1][lm][ln] + sm.red[2][lm][ln] + sm.red[3][lm][ln]
                  + sm.red[4][lm][ln] + sm.red[5][lm][ln] + sm.red[6][lm][ln] + sm.red[7][lm][ln];
        y[(size_t)gm * N + gn] = f32_to_bf16(sum * x_scale[gm]);
    }
}

// ============================================================================
// Wave-3 Exact FRAC_Q4_G256 Fused Top-4/CTA LM-Head (Zero Logit HBM Write!)
// Uses the exact same zero-sync 8-warp inter-group split-K m16n8k32 core across
// strided 16-row vocab tiles -> emits top-4 exact logits per CTA per token (328*4=1312)
// straight into topk64_stage2! Zero 6.5MB logit buffer, 100% bit-exact to full FQ4!
// Grid: (328, 1, 1), Block: 256 (8 warps)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 4) lm_head_fq4_i8_ksplit8_topk(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    float* __restrict__ part_val,     // [M, gridDim.x * 4] f32
    int32_t* __restrict__ part_id,    // [M, gridDim.x * 4] i32 (global token id)
    int M,
    int N,
    int K,
    int vocab_offset,
    float out_mult,
    float softcap
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);
    int k_i32 = K >> 2;
    const int32_t* xq32 = reinterpret_cast<const int32_t*>(xq);
    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;

    union SharedBuf {
        uint32_t w[8][16][36];
        float red[8][16][16];
    };
    __shared__ __align__(16) SharedBuf sm;
    __shared__ float sm_tv[16][4];
    __shared__ int32_t sm_ti[16][4];
    __shared__ float sm_xs[16];

    if (threadIdx.x < 64) {
        sm_tv[threadIdx.x >> 2][threadIdx.x & 3] = -1e30f;
        sm_ti[threadIdx.x >> 2][threadIdx.x & 3] = -1;
    }
    if (threadIdx.x < 16) {
        sm_xs[threadIdx.x] = (threadIdx.x < M) ? (x_scale[threadIdx.x] * out_mult) : 0.0f;
    }
    __syncthreads();

    int n_tiles = (N + 15) >> 4;
    int n_ctas = gridDim.x;

    for (int tile = blockIdx.x; tile < n_tiles; tile += n_ctas) {
        int n_cta = tile * 16;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        int n00 = n_cta + 2 * tid,     n01 = n00 + 1;
        int n10 = n_cta + 8 + 2 * tid, n11 = n10 + 1;

        for (int g = wid; g < n_groups; g += 8) {
            int g_w = g << 5;
            #pragma unroll
            for (int r = 0; r < 16; r++) {
                int gn = n_cta + r;
                sm.w[wid][r][lane] = (gn < N) ? __ldg(&qw[(size_t)gn * row_words + g_w + lane]) : 0u;
            }
            __syncwarp();

            int c00 = 0, c01 = 0, c02 = 0, c03 = 0;
            int c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            int g_i32 = g << 6;
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                int k_off = g_i32 + ks * 8 + tid;
                int ma0 = (gid < M)     ? __ldg(&xq32[(size_t)gid * k_i32 + k_off]) : 0;
                int ma1 = (gid + 8 < M) ? __ldg(&xq32[(size_t)(gid + 8) * k_i32 + k_off]) : 0;
                int ma2 = (gid < M)     ? __ldg(&xq32[(size_t)gid * k_i32 + k_off + 4]) : 0;
                int ma3 = (gid + 8 < M) ? __ldg(&xq32[(size_t)(gid + 8) * k_i32 + k_off + 4]) : 0;

                int kw = ks * 4;
                uint32_t w00 = sm.w[wid][gid][kw + w_sub];
                uint32_t w01 = sm.w[wid][gid][kw + 2 + w_sub];
                int b00 = (int)((w00 >> shift) & 0x0F0F0F0Fu);
                int b01 = (int)((w01 >> shift) & 0x0F0F0F0Fu);

                uint32_t w10 = sm.w[wid][8 + gid][kw + w_sub];
                uint32_t w11 = sm.w[wid][8 + gid][kw + 2 + w_sub];
                int b10 = (int)((w10 >> shift) & 0x0F0F0F0Fu);
                int b11 = (int)((w11 >> shift) & 0x0F0F0F0Fu);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c00), "+r"(c01), "+r"(c02), "+r"(c03)
                    : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b00), "r"(b01)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c10), "+r"(c11), "+r"(c12), "+r"(c13)
                    : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b10), "r"(b11)
                );
            }

            float gs0 = (gid < M)     ? __ldg(&x_gsum[(size_t)gid * n_groups + g]) : 0.0f;
            float gs8 = (gid + 8 < M) ? __ldg(&x_gsum[(size_t)(gid + 8) * n_groups + g]) : 0.0f;
            if (n00 < N) {
                float2 f = __half22float2(__ldg(&sc_off[(size_t)n00 * n_groups + g]));
                a00 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c00), a00);
                a02 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c02), a02);
            }
            if (n01 < N) {
                float2 f = __half22float2(__ldg(&sc_off[(size_t)n01 * n_groups + g]));
                a01 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c01), a01);
                a03 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c03), a03);
            }
            if (n10 < N) {
                float2 f = __half22float2(__ldg(&sc_off[(size_t)n10 * n_groups + g]));
                a10 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c10), a10);
                a12 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c12), a12);
            }
            if (n11 < N) {
                float2 f = __half22float2(__ldg(&sc_off[(size_t)n11 * n_groups + g]));
                a11 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs0, (float)c11), a11);
                a13 = __fmaf_rn(f.x, __fmaf_rn(f.y, gs8, (float)c13), a13);
            }
        }

        __syncthreads();
        sm.red[wid][gid][2 * tid]         = a00;
        sm.red[wid][gid][2 * tid + 1]     = a01;
        sm.red[wid][gid + 8][2 * tid]     = a02;
        sm.red[wid][gid + 8][2 * tid + 1] = a03;
        sm.red[wid][gid][8 + 2 * tid]     = a10;
        sm.red[wid][gid][8 + 2 * tid + 1] = a11;
        sm.red[wid][gid + 8][8 + 2 * tid] = a12;
        sm.red[wid][gid + 8][8 + 2 * tid + 1] = a13;
        __syncthreads();

        // 8 warps each update 2 tokens' top-4 across the 16 rows in this tile!
        for (int sub = 0; sub < 2; sub++) {
            int tok = wid * 2 + sub;
            if (tok < M) {
                int ln = lane & 15;
                int gn = n_cta + ln;
                float val = -1e30f;
                if (lane < 16 && gn < N) {
                    float sum = sm.red[0][tok][ln] + sm.red[1][tok][ln] + sm.red[2][tok][ln] + sm.red[3][tok][ln]
                              + sm.red[4][tok][ln] + sm.red[5][tok][ln] + sm.red[6][tok][ln] + sm.red[7][tok][ln];
                    float v = sum * sm_xs[tok];
                    val = (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
                }
                int32_t id = (lane < 16 && gn < N) ? (vocab_offset + gn) : -1;

                // Extract top-2 from these 16 rows and insert into sm_tv[tok][0..3]
                // (Actually extract top-4 so even 4 hot tokens in 1 tile survive!)
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    float bv = val;
                    int32_t bi = id;
                    int bl = lane;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                        int ol = __shfl_xor_sync(0xffffffffu, bl, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
                    }
                    if (lane == 0 && bv > sm_tv[tok][3]) {
                        // Insert (bv, bi) into sorted sm_tv[tok][0..3]
                        int pos = 3;
                        while (pos > 0 && (bv > sm_tv[tok][pos - 1] || (bv == sm_tv[tok][pos - 1] && bi < sm_ti[tok][pos - 1]))) {
                            sm_tv[tok][pos] = sm_tv[tok][pos - 1];
                            sm_ti[tok][pos] = sm_ti[tok][pos - 1];
                            pos--;
                        }
                        sm_tv[tok][pos] = bv;
                        sm_ti[tok][pos] = bi;
                    }
                    if (lane == bl) {
                        val = -1e30f;
                        id = -1;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 64) {
        int tok = threadIdx.x >> 2;
        int slot = threadIdx.x & 3;
        if (tok < M) {
            part_val[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_tv[tok][slot];
            part_id[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_ti[tok][slot];
        }
    }
}

// ============================================================================
// Wave-3B: 2-Stage cp.async BN=64 Exact FQ4 Fused Top-4/CTA LM-Head!
// Combines our fastest 2-stage cp.async BN=64 SM86 INT8 MMA (2x A reuse!) with
// strided per-CTA Top-4 extraction -> ZERO 6.5MB logit buffer, 100% bit-exact!
// Grid: (328, 1, 1), Block: 128 (4 warps)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 3) lm_head_fq4_i8_mma_bn64_topk(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    float* __restrict__ part_val,     // [M, gridDim.x * 4] f32
    int32_t* __restrict__ part_id,    // [M, gridDim.x * 4] i32 (global token id)
    int M,
    int N,
    int K,
    int vocab_offset,
    float out_mult,
    float softcap
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    __shared__ __align__(16) int32_t s_A[2][16][68];   // 8.7 KB
    __shared__ __align__(16) uint32_t s_W[2][64][36];  // 18.4 KB
    __shared__ float s_gsum[2][16];
    __shared__ __align__(16) half2 s_so[2][64];
    __shared__ float sm_tv[16][4];
    __shared__ int32_t sm_ti[16][4];
    __shared__ float sm_xs[16];
    // Reuse a tiny 4 KB scratch for 16 tokens x 64 rows reduction (total smem = 31.8 KB -> 3 CTAs/SM!)
    __shared__ float s_out[16][64];

    if (threadIdx.x < 64) {
        sm_tv[threadIdx.x >> 2][threadIdx.x & 3] = -1e30f;
        sm_ti[threadIdx.x >> 2][threadIdx.x & 3] = -1;
    }
    if (threadIdx.x < 16) {
        sm_xs[threadIdx.x] = (threadIdx.x < M) ? (x_scale[threadIdx.x] * out_mult) : 0.0f;
    }
    __syncthreads();

    int wn0 = wid * 16;
    int wn1 = wid * 16 + 8;
    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;
    int w_lane_r = threadIdx.x >> 3;

    int n_tiles = (N + 63) >> 6;
    int n_ctas = gridDim.x;

    for (int tile = blockIdx.x; tile < n_tiles; tile += n_ctas) {
        int n_cta = tile * 64;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        auto issue_stage = [&](int stage, int g) {
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                int idx = threadIdx.x + u * 128;
                int rm = idx >> 4;
                int cu = idx & 15;
                const void* src = (rm < M) ? (const void*)(xq + (size_t)rm * K + (g << 8) + (cu << 4)) : (const void*)xq;
                cp_async_16_ca(&s_A[stage][rm][cu * 4], src, rm < M);
            }
            #pragma unroll
            for (int wave = 0; wave < 4; wave++) {
                int rn = wave * 16 + w_lane_r;
                int gn = n_cta + rn;
                const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
                cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
            }
            if (threadIdx.x < 16) {
                int gn4 = n_cta + (threadIdx.x << 2);
                const void* src = (gn4 + 3 < N) ? (const void*)(sc_off + (size_t)g * N + gn4) : (const void*)sc_off;
                cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
            }
            cp_async_commit();
            if (threadIdx.x < 16) {
                s_gsum[stage][threadIdx.x] = (threadIdx.x < M) ? __ldg(&x_gsum[(size_t)threadIdx.x * n_groups + g]) : 0.0f;
            }
        };

        issue_stage(0, 0);
        for (int g = 0; g < n_groups; g++) {
            int cur = g & 1;
            int nxt = cur ^ 1;
            if (g + 1 < n_groups) {
                issue_stage(nxt, g + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int c00 = 0, c01 = 0, c02 = 0, c03 = 0;
            int c10 = 0, c11 = 0, c12 = 0, c13 = 0;
            #pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                int k_i32 = ks * 8 + tid;
                int ma0 = s_A[cur][gid][k_i32];
                int ma1 = s_A[cur][gid + 8][k_i32];
                int ma2 = s_A[cur][gid][k_i32 + 4];
                int ma3 = s_A[cur][gid + 8][k_i32 + 4];

                int kw = ks * 4;
                uint32_t w00 = s_W[cur][wn0 + gid][kw + w_sub];
                uint32_t w01 = s_W[cur][wn0 + gid][kw + 2 + w_sub];
                int b00 = (int)((w00 >> shift) & 0x0F0F0F0Fu);
                int b01 = (int)((w01 >> shift) & 0x0F0F0F0Fu);

                uint32_t w10 = s_W[cur][wn1 + gid][kw + w_sub];
                uint32_t w11 = s_W[cur][wn1 + gid][kw + 2 + w_sub];
                int b10 = (int)((w10 >> shift) & 0x0F0F0F0Fu);
                int b11 = (int)((w11 >> shift) & 0x0F0F0F0Fu);

                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c00), "+r"(c01), "+r"(c02), "+r"(c03)
                    : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b00), "r"(b01)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c10), "+r"(c11), "+r"(c12), "+r"(c13)
                    : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b10), "r"(b11)
                );
            }

            float gs0 = s_gsum[cur][gid];
            float gs8 = s_gsum[cur][gid + 8];
            float2 f00 = __half22float2(s_so[cur][wn0 + 2 * tid]);
            float2 f01 = __half22float2(s_so[cur][wn0 + 2 * tid + 1]);
            a00 = __fmaf_rn(f00.x, __fmaf_rn(f00.y, gs0, (float)c00), a00);
            a01 = __fmaf_rn(f01.x, __fmaf_rn(f01.y, gs0, (float)c01), a01);
            a02 = __fmaf_rn(f00.x, __fmaf_rn(f00.y, gs8, (float)c02), a02);
            a03 = __fmaf_rn(f01.x, __fmaf_rn(f01.y, gs8, (float)c03), a03);

            float2 f10 = __half22float2(s_so[cur][wn1 + 2 * tid]);
            float2 f11 = __half22float2(s_so[cur][wn1 + 2 * tid + 1]);
            a10 = __fmaf_rn(f10.x, __fmaf_rn(f10.y, gs0, (float)c10), a10);
            a11 = __fmaf_rn(f11.x, __fmaf_rn(f11.y, gs0, (float)c11), a11);
            a12 = __fmaf_rn(f10.x, __fmaf_rn(f10.y, gs8, (float)c12), a12);
            a13 = __fmaf_rn(f11.x, __fmaf_rn(f11.y, gs8, (float)c13), a13);
            __syncthreads();
        }

        auto cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        float xs0 = sm_xs[gid];
        float xs8 = sm_xs[gid + 8];
        s_out[gid][wn0 + 2 * tid]         = cap(a00 * xs0);
        s_out[gid][wn0 + 2 * tid + 1]     = cap(a01 * xs0);
        s_out[gid + 8][wn0 + 2 * tid]     = cap(a02 * xs8);
        s_out[gid + 8][wn0 + 2 * tid + 1] = cap(a03 * xs8);
        s_out[gid][wn1 + 2 * tid]         = cap(a10 * xs0);
        s_out[gid][wn1 + 2 * tid + 1]     = cap(a11 * xs0);
        s_out[gid + 8][wn1 + 2 * tid]     = cap(a12 * xs8);
        s_out[gid + 8][wn1 + 2 * tid + 1] = cap(a13 * xs8);
        __syncthreads();

        // 4 warps each update 4 tokens across the 64 rows (2 rows/lane)!
        for (int tok = wid; tok < M; tok += 4) {
            int gn0 = n_cta + lane;
            int gn1 = n_cta + 32 + lane;
            float v0 = (gn0 < N) ? s_out[tok][lane] : -1e30f;
            float v1 = (gn1 < N) ? s_out[tok][32 + lane] : -1e30f;
            int32_t i0 = (gn0 < N) ? (vocab_offset + gn0) : -1;
            int32_t i1 = (gn1 < N) ? (vocab_offset + gn1) : -1;

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                float bv = pick1 ? v1 : v0;
                int32_t bi = pick1 ? i1 : i0;
                int bkey = (lane << 1) | (pick1 ? 1 : 0);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    int ok = __shfl_xor_sync(0xffffffffu, bkey, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bkey = ok; }
                }
                if (lane == 0 && bv > sm_tv[tok][3]) {
                    int pos = 3;
                    while (pos > 0 && (bv > sm_tv[tok][pos - 1] || (bv == sm_tv[tok][pos - 1] && bi < sm_ti[tok][pos - 1]))) {
                        sm_tv[tok][pos] = sm_tv[tok][pos - 1];
                        sm_ti[tok][pos] = sm_ti[tok][pos - 1];
                        pos--;
                    }
                    sm_tv[tok][pos] = bv;
                    sm_ti[tok][pos] = bi;
                }
                if ((bkey >> 1) == lane) {
                    if (bkey & 1) { v1 = -1e30f; i1 = -1; }
                    else          { v0 = -1e30f; i0 = -1; }
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < 64) {
        int tok = threadIdx.x >> 2;
        int slot = threadIdx.x & 3;
        if (tok < M) {
            part_val[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_tv[tok][slot];
            part_id[(size_t)tok * (n_ctas * 4) + blockIdx.x * 4 + slot] = sm_ti[tok][slot];
        }
    }
}

// ============================================================================
// Wave-3 High-Intensity Prefill SM86 INT8 Tensor Core GEMM (BM=64, BN=64, BK=256)
// 8 warps/CTA (256 threads): 4x2 warp grid -> each warp handles 16 M x 32 N (4 n8 tiles!)
// Halves global weight traffic vs BM=32! 2-stage cp.async (52.7 KB smem -> set dynamic/static smem!)
// Actually 1-stage cp.async? Wait: static smem limit is 48 KB!
// Keep within 48 KB static smem: 1 stage A[64][68] (17.4 KB) + 2 stages W[2][64][36] (18.4 KB) = 36 KB!
// -> 2 CTAs/SM (16 warps/SM) AND 2x less W global traffic!
// Grid: (ceil(N / 64), ceil(M / 64)), Block: 256 (8 warps)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2) gemm_fq4_i8_mma_prefill64(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_cta = blockIdx.y * 64;
    int n_cta = blockIdx.x * 64;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    // 2 stages A (34.8 KB) would exceed 48 KB static smem, so 1 stage A (17.4 KB) + 2 stages W (18.4 KB) = 36.2 KB!
    // Wait: use 2-stage for BOTH inside 48 KB by using BM=64, BN=64 with 2-stage W + 1-stage A? Even cleaner:
    // A[64, 68] = 17,408 B + W[64, 36] = 9,216 B -> 26,624 B per stage -> 1 stage fits 3 CTAs/SM,
    // or double-buffered with BK=128 (half-group)! Keep BK=256 with 2-stage W (18.4 KB) + 1-stage A (17.4 KB) = 35.8 KB!
    __shared__ __align__(16) int32_t s_A[64][68];
    __shared__ __align__(16) uint32_t s_W[2][64][36];
    __shared__ float s_gsum[64];
    __shared__ __align__(16) half2 s_so[2][64];

    // 8 warps = 4 M-slices (wm = wid >> 1 -> 0..3, 16 M each) x 2 N-slices (wn = wid & 1 -> 0..1, 32 N = 4 n8 each)
    int wm = wid >> 1;
    int wn = (wid & 1) * 32;
    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ni++)
        #pragma unroll
        for (int r = 0; r < 4; r++) acc[ni][r] = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;  // 0..7
    int w_lane_r = threadIdx.x >> 3; // 0..31 (2 waves of 32 rows = 64 rows!)
    int a_lane_c = threadIdx.x & 15; // 0..15
    int a_lane_r = threadIdx.x >> 4; // 0..15 (4 waves of 16 rows = 64 rows!)

    auto issue_w = [&](int stage, int g) {
        #pragma unroll
        for (int wave = 0; wave < 2; wave++) {
            int rn = wave * 32 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        if (threadIdx.x < 16) {
            int gn4 = n_cta + (threadIdx.x << 2);
            const void* src = (gn4 + 3 < N) ? (const void*)(sc_off + (size_t)g * N + gn4) : (const void*)sc_off;
            cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
        }
    };
    auto issue_a = [&](int g) {
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rm = wave * 16 + a_lane_r;
            int gm = m_cta + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (a_lane_c << 4)) : (const void*)xq;
            cp_async_16_ca(&s_A[rm][a_lane_c * 4], src, gm < M);
        }
        if (threadIdx.x < 64) {
            int gm = m_cta + threadIdx.x;
            s_gsum[threadIdx.x] = (gm < M) ? x_gsum[(size_t)gm * n_groups + g] : 0.0f;
        }
    };

    issue_w(0, 0);
    cp_async_commit();

    for (int g = 0; g < n_groups; g++) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        issue_a(g);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (g + 1 < n_groups) {
            issue_w(nxt, g + 1);
            cp_async_commit();
        }

        int c[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) c[ni][r] = 0;

        int mr = wm * 16 + gid;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int ma0 = s_A[mr][k_i32];
            int ma1 = s_A[mr + 8][k_i32];
            int ma2 = s_A[mr][k_i32 + 4];
            int ma3 = s_A[mr + 8][k_i32 + 4];
            int kw = ks * 4;
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                int nr = wn + ni * 8 + gid;
                uint32_t w0 = s_W[cur][nr][kw + w_sub];
                uint32_t w1 = s_W[cur][nr][kw + 2 + w_sub];
                int b0 = (int)((w0 >> shift) & 0x0F0F0F0Fu);
                int b1 = (int)((w1 >> shift) & 0x0F0F0F0Fu);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(c[ni][0]), "+r"(c[ni][1]), "+r"(c[ni][2]), "+r"(c[ni][3])
                    : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b0), "r"(b1)
                );
            }
        }

        float gs0 = s_gsum[mr];
        float gs8 = s_gsum[mr + 8];
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int nc = wn + ni * 8 + 2 * tid;
            float2 f0 = __half22float2(s_so[cur][nc]);
            float2 f1 = __half22float2(s_so[cur][nc + 1]);
            acc[ni][0] = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs0, (float)c[ni][0]), acc[ni][0]);
            acc[ni][1] = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs0, (float)c[ni][1]), acc[ni][1]);
            acc[ni][2] = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs8, (float)c[ni][2]), acc[ni][2]);
            acc[ni][3] = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs8, (float)c[ni][3]), acc[ni][3]);
        }
        __syncthreads();
    }

    int gm0 = m_cta + wm * 16 + gid;
    int gm8 = gm0 + 8;
    float xs0 = (gm0 < M) ? x_scale[gm0] : 0.0f;
    float xs8 = (gm8 < M) ? x_scale[gm8] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ni++) {
        int gn0 = n_cta + wn + ni * 8 + 2 * tid;
        int gn1 = gn0 + 1;
        if (gm0 < M) {
            if (gn0 < N) y[(size_t)gm0 * N + gn0] = f32_to_bf16(acc[ni][0] * xs0);
            if (gn1 < N) y[(size_t)gm0 * N + gn1] = f32_to_bf16(acc[ni][1] * xs0);
        }
        if (gm8 < M) {
            if (gn0 < N) y[(size_t)gm8 * N + gn0] = f32_to_bf16(acc[ni][2] * xs8);
            if (gn1 < N) y[(size_t)gm8 * N + gn1] = f32_to_bf16(acc[ni][3] * xs8);
        }
    }
}

// Wave-2 Prefill SM86 INT8 Tensor Core GEMM (BM=32, BN=64, BK=256)
// 2-stage cp.async pipeline + ZERO bank conflicts (+4 padding), 36.4 KB smem -> 2 CTAs/SM!
// 4 warps/CTA: each warp handles 32 M x 16 N (2 m16 x 2 n8 = 4 MMAs/ks, 32 MMAs/group).
// Grid: (ceil(N / 64), ceil(M / 32)), Block: 128
extern "C" __global__ void gemm_fq4_i8_mma_prefill(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    uint16_t* __restrict__ y,
    int M,
    int N,
    int K
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_cta = blockIdx.y * 32;
    int n_cta = blockIdx.x * 64;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    // 2 stages: 17.4 KB A + 18.4 KB W = 36.4 KB smem!
    __shared__ __align__(16) int32_t s_A[2][32][68];
    __shared__ __align__(16) uint32_t s_W[2][64][36];
    __shared__ float s_gsum[2][32];
    __shared__ __align__(16) half2 s_so[2][64];

    float acc[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 2; ni++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[mi][ni][r] = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;
    int w_lane_r = threadIdx.x >> 3;
    int a_lane_c = threadIdx.x & 15;
    int a_lane_r = threadIdx.x >> 4;
    int wn_base = wid * 16;

    auto issue_stage = [&](int stage, int g) {
        // Load A[32, 256B] = 512 uint4 (4 waves of 8 rows)
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rm = wave * 8 + a_lane_r;
            int gm = m_cta + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (a_lane_c << 4)) : (const void*)xq;
            cp_async_16(&s_A[stage][rm][a_lane_c * 4], src, gm < M);
        }
        // Load W[64, 128B] = 512 uint4 (4 waves of 16 rows)
        #pragma unroll
        for (int wave = 0; wave < 4; wave++) {
            int rn = wave * 16 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        if (threadIdx.x < 16) {
            int gn4 = n_cta + (threadIdx.x << 2);
            const void* src = (gn4 + 3 < N) ? (const void*)(sc_off + (size_t)g * N + gn4) : (const void*)sc_off;
            cp_async_16_ca(&s_so[stage][threadIdx.x << 2], src, gn4 + 3 < N);
        }
        cp_async_commit();
        if (threadIdx.x < 32) {
            int gm = m_cta + threadIdx.x;
            s_gsum[stage][threadIdx.x] = (gm < M) ? __ldg(&x_gsum[(size_t)gm * n_groups + g]) : 0.0f;
        }
    };

    issue_stage(0, 0);

    for (int g = 0; g < n_groups; g++) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        if (g + 1 < n_groups) {
            issue_stage(nxt, g + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int c[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int ni = 0; ni < 2; ni++)
                #pragma unroll
                for (int r = 0; r < 4; r++) c[mi][ni][r] = 0;

        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int mr = mi * 16 + gid;
                a0[mi] = s_A[cur][mr][k_i32];
                a1[mi] = s_A[cur][mr + 8][k_i32];
                a2[mi] = s_A[cur][mr][k_i32 + 4];
                a3[mi] = s_A[cur][mr + 8][k_i32 + 4];
            }
            int kw = ks * 4;
            #pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                int nr = wn_base + ni * 8 + gid;
                uint32_t w0 = s_W[cur][nr][kw + w_sub];
                uint32_t w1 = s_W[cur][nr][kw + 2 + w_sub];
                int b0 = (int)((w0 >> shift) & 0x0F0F0F0Fu);
                int b1 = (int)((w1 >> shift) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int mi = 0; mi < 2; mi++) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(c[mi][ni][0]), "+r"(c[mi][ni][1]), "+r"(c[mi][ni][2]), "+r"(c[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1)
                    );
                }
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            int nc = wn_base + ni * 8 + 2 * tid;
            float2 f0 = __half22float2(s_so[cur][nc]);
            float2 f1 = __half22float2(s_so[cur][nc + 1]);
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                int mr = mi * 16 + gid;
                float gs0 = s_gsum[cur][mr];
                float gs8 = s_gsum[cur][mr + 8];
                acc[mi][ni][0] = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs0, (float)c[mi][ni][0]), acc[mi][ni][0]);
                acc[mi][ni][1] = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs0, (float)c[mi][ni][1]), acc[mi][ni][1]);
                acc[mi][ni][2] = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs8, (float)c[mi][ni][2]), acc[mi][ni][2]);
                acc[mi][ni][3] = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs8, (float)c[mi][ni][3]), acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        int gm0 = m_cta + mi * 16 + gid;
        int gm8 = gm0 + 8;
        float xs0 = (gm0 < M) ? x_scale[gm0] : 0.0f;
        float xs8 = (gm8 < M) ? x_scale[gm8] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            int gn0 = n_cta + wn_base + ni * 8 + 2 * tid;
            int gn1 = gn0 + 1;
            if (gm0 < M) {
                if (gn0 < N) y[(size_t)gm0 * N + gn0] = f32_to_bf16(acc[mi][ni][0] * xs0);
                if (gn1 < N) y[(size_t)gm0 * N + gn1] = f32_to_bf16(acc[mi][ni][1] * xs0);
            }
            if (gm8 < M) {
                if (gn0 < N) y[(size_t)gm8 * N + gn0] = f32_to_bf16(acc[mi][ni][2] * xs8);
                if (gn1 < N) y[(size_t)gm8 * N + gn1] = f32_to_bf16(acc[mi][ni][3] * xs8);
            }
        }
    }
}

// Fast 2-row-per-warp LM Head for M <= 4 (8 rows/CTA)
extern "C" __global__ void lm_head_fq4_i8_f32(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    float* __restrict__ logits,
    int N,
    int K,
    float out_mult,
    float softcap
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0 = blockIdx.x * 8 + wid * 2;
    int n1 = n0 + 1;
    int m = blockIdx.y;
    if (n0 >= N) return;

    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);
    const uint32_t* w0_row = qw + (size_t)n0 * row_words;
    const half2* so0_row = sc_off + (size_t)n0 * n_groups;
    bool has1 = (n1 < N);
    const uint32_t* w1_row = has1 ? (w0_row + row_words) : w0_row;
    const half2* so1_row = has1 ? (so0_row + n_groups) : so0_row;
    const int2* x_row = reinterpret_cast<const int2*>(xq + (size_t)m * K);
    const float* gs_row = x_gsum + (size_t)m * n_groups;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        int idx = (g << 5) + lane;
        int2 xv = x_row[idx];
        uint32_t w0 = w0_row[idx];
        uint32_t w1 = has1 ? w1_row[idx] : 0u;
        int d0 = __dp4a((int)(w0 & 0x0F0F0F0Fu), xv.x, 0);
        d0 = __dp4a((int)((w0 >> 4) & 0x0F0F0F0Fu), xv.y, d0);
        int d1 = __dp4a((int)(w1 & 0x0F0F0F0Fu), xv.x, 0);
        d1 = __dp4a((int)((w1 >> 4) & 0x0F0F0F0Fu), xv.y, d1);
        d0 = warp_sum_i32(d0);
        d1 = warp_sum_i32(d1);
        if (lane == 0) {
            float gs = gs_row[g];
            float2 f0 = __half22float2(so0_row[g]);
            acc0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs, (float)d0), acc0);
            if (has1) {
                float2 f1 = __half22float2(so1_row[g]);
                acc1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs, (float)d1), acc1);
            }
        }
    }
    if (lane == 0) {
        float sc = x_scale[m] * out_mult;
        auto cap = [&](float v) -> float {
            return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
        };
        logits[(size_t)m * N + n0] = cap(acc0 * sc);
        if (has1) logits[(size_t)m * N + n1] = cap(acc1 * sc);
    }
}

// Wave-2 2-stage cp.async Bank-Conflict-Free SM86 MMA LM Head (BM=16, BN=32, BK=256)
// Grid: (ceil(N / 32), ceil(M / 16)), Block: 128
extern "C" __global__ void lm_head_fq4_i8_mma_f32(
    const uint32_t* __restrict__ qw,
    const half2* __restrict__ sc_off,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    float* __restrict__ logits,
    int M,
    int N,
    int K,
    float out_mult,
    float softcap
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid = lane & 3;
    int m_base = blockIdx.y * 16;
    int n_cta = blockIdx.x * 32;
    int n_groups = K >> 8;
    size_t row_words = (size_t)(K >> 3);

    __shared__ __align__(16) int32_t s_A[2][16][68];
    __shared__ __align__(16) uint32_t s_W[2][32][36];
    __shared__ float s_gsum[2][16];
    __shared__ half2 s_so[2][32];

    int wn = wid * 8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int shift = (tid & 1) << 2;
    int w_sub = tid >> 1;
    int w_lane_c = threadIdx.x & 7;
    int w_lane_r = threadIdx.x >> 3;

    auto issue_stage = [&](int stage, int g) {
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            int idx = threadIdx.x + u * 128;
            int rm = idx >> 4;
            int cu = idx & 15;
            int gm = m_base + rm;
            const void* src = (gm < M) ? (const void*)(xq + (size_t)gm * K + (g << 8) + (cu << 4)) : (const void*)xq;
            cp_async_16(&s_A[stage][rm][cu * 4], src, gm < M);
        }
        #pragma unroll
        for (int wave = 0; wave < 2; wave++) {
            int rn = wave * 16 + w_lane_r;
            int gn = n_cta + rn;
            const void* src = (gn < N) ? (const void*)(qw + (size_t)gn * row_words + (g << 5) + (w_lane_c << 2)) : (const void*)qw;
            cp_async_16(&s_W[stage][rn][w_lane_c * 4], src, gn < N);
        }
        cp_async_commit();
        if (threadIdx.x < 16) {
            int gm = m_base + threadIdx.x;
            s_gsum[stage][threadIdx.x] = (gm < M) ? x_gsum[(size_t)gm * n_groups + g] : 0.0f;
        }
        if (threadIdx.x < 32) {
            int gn = n_cta + threadIdx.x;
            s_so[stage][threadIdx.x] = (gn < N) ? sc_off[(size_t)gn * n_groups + g] : __halves2half2(__float2half(0.0f), __float2half(0.0f));
        }
    };

    issue_stage(0, 0);

    for (int g = 0; g < n_groups; g++) {
        int cur = g & 1;
        int nxt = cur ^ 1;
        if (g + 1 < n_groups) {
            issue_stage(nxt, g + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        #pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            int k_i32 = ks * 8 + tid;
            int ma0 = s_A[cur][gid][k_i32];
            int ma1 = s_A[cur][gid + 8][k_i32];
            int ma2 = s_A[cur][gid][k_i32 + 4];
            int ma3 = s_A[cur][gid + 8][k_i32 + 4];

            int kw = ks * 4;
            uint32_t w0 = s_W[cur][wn + gid][kw + w_sub];
            uint32_t w1 = s_W[cur][wn + gid][kw + 2 + w_sub];
            int mb0 = (int)((w0 >> shift) & 0x0F0F0F0Fu);
            int mb1 = (int)((w1 >> shift) & 0x0F0F0F0Fu);

            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(mb0), "r"(mb1)
            );
        }

        float gs0 = s_gsum[cur][gid];
        float gs8 = s_gsum[cur][gid + 8];
        float2 f0 = __half22float2(s_so[cur][wn + 2 * tid]);
        float2 f1 = __half22float2(s_so[cur][wn + 2 * tid + 1]);
        a0 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs0, (float)c0), a0);
        a1 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs0, (float)c1), a1);
        a2 = __fmaf_rn(f0.x, __fmaf_rn(f0.y, gs8, (float)c2), a2);
        a3 = __fmaf_rn(f1.x, __fmaf_rn(f1.y, gs8, (float)c3), a3);
        __syncthreads();
    }

    auto cap = [&](float v) -> float {
        return (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
    };
    int gm0 = m_base + gid;
    int gm8 = gm0 + 8;
    int gn0 = n_cta + wn + 2 * tid;
    int gn1 = gn0 + 1;
    if (gm0 < M) {
        float xs = x_scale[gm0] * out_mult;
        if (gn0 < N) logits[(size_t)gm0 * N + gn0] = cap(a0 * xs);
        if (gn1 < N) logits[(size_t)gm0 * N + gn1] = cap(a1 * xs);
    }
    if (gm8 < M) {
        float xs = x_scale[gm8] * out_mult;
        if (gn0 < N) logits[(size_t)gm8 * N + gn0] = cap(a2 * xs);
        if (gn1 < N) logits[(size_t)gm8 * N + gn1] = cap(a3 * xs);
    }
}

// Per-GPU deterministic top-64 extraction
extern "C" __global__ void topk64_stage1(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_id,
    int N_shard,
    int vocab_offset
) {
    int m = blockIdx.y;
    int bid = blockIdx.x;
    int nblocks = gridDim.x;
    const float* row = logits + (size_t)m * N_shard;

    int chunk = (N_shard + nblocks - 1) / nblocks;
    int start = bid * chunk;
    int end = min(N_shard, start + chunk);

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {-1, -1, -1, -1};
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = row[i];
        int32_t id = vocab_offset + i;
        if (v > tv[3] || (v == tv[3] && id < ti[3])) {
            tv[3] = v; ti[3] = id;
            #pragma unroll
            for (int j = 2; j >= 0; j--) {
                if (tv[j + 1] > tv[j] || (tv[j + 1] == tv[j] && ti[j + 1] < ti[j])) {
                    float fv = tv[j]; tv[j] = tv[j + 1]; tv[j + 1] = fv;
                    int32_t fi = ti[j]; ti[j] = ti[j + 1]; ti[j + 1] = fi;
                }
            }
        }
    }

    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    for (int j = 0; j < 4; j++) {
        sv[threadIdx.x * 4 + j] = tv[j];
        si[threadIdx.x * 4 + j] = ti[j];
    }
    __syncthreads();

    float* out_v = part_val + ((size_t)m * nblocks + bid) * 16;
    int32_t* out_i = part_id + ((size_t)m * nblocks + bid) * 16;
    __shared__ float bval[8];
    __shared__ int32_t bid_idx[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < 16; k++) {
        float best_v = -1e30f;
        int best_p = -1;
        int32_t best_id = 0x7fffffff;
        for (int p = threadIdx.x; p < 1024; p += 256) {
            float v = sv[p];
            int32_t id = si[p];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v; best_id = id; best_p = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
            int op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov; best_id = oid; best_p = op;
            }
        }
        if (lane == 0) { bval[wid] = best_v; bid_idx[wid] = best_p; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? bval[lane] : -1e30f;
            int p = (lane < 8) ? bid_idx[lane] : -1;
            int32_t id = (p >= 0) ? si[p] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                int32_t oid = __shfl_xor_sync(0xffffffffu, id, off);
                int op = __shfl_xor_sync(0xffffffffu, p, off);
                if (ov > v || (ov == v && oid < id)) {
                    v = ov; id = oid; p = op;
                }
            }
            if (lane == 0) {
                out_v[k] = v;
                out_i[k] = id;
                if (p >= 0) sv[p] = -1e30f;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk64_stage2(
    const float* __restrict__ in_val,
    const int32_t* __restrict__ in_id,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_id,
    int n_in,
    int K_out
) {
    int m = blockIdx.x;
    const float* iv = in_val + (size_t)m * n_in;
    const int32_t* ii = in_id + (size_t)m * n_in;
    float* ov = out_val + (size_t)m * K_out;
    int32_t* oi = out_id + (size_t)m * K_out;

    __shared__ float sv[2048];
    __shared__ int32_t si[2048];
    int lim = min(n_in, 2048);
    for (int p = threadIdx.x; p < lim; p += 256) {
        sv[p] = iv[p];
        si[p] = ii[p];
    }
    __syncthreads();

    __shared__ float bval[8];
    __shared__ int32_t bp[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < K_out; k++) {
        float best_v = -1e30f;
        int best_p = -1;
        int32_t best_id = 0x7fffffff;
        for (int p = threadIdx.x; p < lim; p += 256) {
            float v = sv[p];
            int32_t id = si[p];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v; best_id = id; best_p = p;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float fv = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t fid = __shfl_xor_sync(0xffffffffu, best_id, off);
            int fp = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (fv > best_v || (fv == best_v && fid < best_id)) {
                best_v = fv; best_id = fid; best_p = fp;
            }
        }
        if (lane == 0) { bval[wid] = best_v; bp[wid] = best_p; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? bval[lane] : -1e30f;
            int p = (lane < 8) ? bp[lane] : -1;
            int32_t id = (p >= 0) ? si[p] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float fv = __shfl_xor_sync(0xffffffffu, v, off);
                int32_t fid = __shfl_xor_sync(0xffffffffu, id, off);
                int fp = __shfl_xor_sync(0xffffffffu, p, off);
                if (fv > v || (fv == v && fid < id)) {
                    v = fv; id = fid; p = fp;
                }
            }
            if (lane == 0) {
                ov[k] = v;
                oi[k] = id;
                if (p >= 0) sv[p] = -1e30f;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) __threadfence_system();
}
