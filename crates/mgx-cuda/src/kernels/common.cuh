#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Precomputed NeoX RoPE inverse frequencies for theta = 500,000.0 (head_dim = 128 -> 64 pairs)
// Eliminates hundreds of slow per-thread powf() calls on every SWA & DFlash-2 layer!
__constant__ float c_rope_inv_freq_500k[64] = {
    1.000000000e+00f, 8.146172339e-01f, 6.636012377e-01f, 5.405810046e-01f,
    4.403666027e-01f, 3.587302238e-01f, 2.922278226e-01f, 2.380538205e-01f,
    1.939227447e-01f, 1.579728099e-01f, 1.286873734e-01f, 1.048309522e-01f,
    8.539710029e-02f, 6.956594961e-02f, 5.666962145e-02f, 4.616405027e-02f,
    3.760603093e-02f, 3.063452089e-02f, 2.495540867e-02f, 2.032910598e-02f,
    1.656044008e-02f, 1.349041989e-02f, 1.098952853e-02f, 8.952259336e-03f,
    7.292664737e-03f, 5.940730376e-03f, 4.839421346e-03f, 3.942276030e-03f,
    3.211445995e-03f, 2.616099253e-03f, 2.131119537e-03f, 1.736046702e-03f,
    1.414213562e-03f, 1.152042740e-03f, 9.384738704e-04f, 7.644969883e-04f,
    6.227724219e-04f, 5.073211477e-04f, 4.132725500e-04f, 3.366589415e-04f,
    2.742481757e-04f, 2.234072903e-04f, 1.819914288e-04f, 1.482533543e-04f,
    1.207697374e-04f, 9.838110942e-05f, 8.014294722e-05f, 6.528582598e-05f,
    5.318295897e-05f, 4.332375492e-05f, 3.529227740e-05f, 2.874969739e-05f,
    2.341999896e-05f, 1.907833477e-05f, 1.554154030e-05f, 1.266040657e-05f,
    1.031338538e-05f, 8.401461468e-06f, 6.843975301e-06f, 5.575220228e-06f,
    4.541670481e-06f, 3.699723044e-06f, 3.013858152e-06f, 2.455140791e-06f,
};

__device__ __forceinline__ float rope_inv_freq(int half_d, float theta) {
    return (theta == 500000.0f) ? c_rope_inv_freq_500k[half_d] : powf(theta, -(float)half_d / 64.0f);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(s), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_16_ca(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(s), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

extern "C" __global__ void reset_u32_buf(uint32_t* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0u;
}

// Parameter-free RMSNorm on BF16 token embeddings: x = x * rsqrt(mean(x^2) + eps)
// Grid: (T), Block: 256
extern "C" __global__ void embed_norm_bf16(uint16_t* __restrict__ x, int H, float eps) {
    int t = blockIdx.x;
    uint16_t* row = x + (size_t)t * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = bf16_to_f32(row[i]);
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv);
    }
}

// Fast lock-free warp-per-group-256 RMSNorm + Dynamic Symmetric INT8 Quant + Group-256 Sum.
// Grid: (T), Block: 256 (8 warps)
extern "C" __global__ void rmsnorm_quant_i8_g256(
    const uint16_t* __restrict__ x,
    const float* __restrict__ weight,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint16_t* row = x + (size_t)t * H;
    int8_t* qrow = xq + (size_t)t * H;
    int n_groups = H >> 8;
    float* gs_row = x_gsum + (size_t)t * n_groups;

    __shared__ float smem[8];
    __shared__ float s_inv_rms;
    __shared__ float s_scale;
    __shared__ __align__(16) uint16_t s_y[6656];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    for (int v = threadIdx.x; v < (H >> 3); v += 256) {
        uint4 u = reinterpret_cast<const uint4*>(row)[v];
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float fv = bf16_to_f32(p[k]);
            ss = __fmaf_rn(fv, fv, ss);
        }
    }
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_inv_rms = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(row[i]) * inv_rms * weight[i]);
        s_y[i] = yb;
        amax = fmaxf(amax, fabsf(bf16_to_f32(yb)));
    }
    amax = warp_max(amax);
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0) {
            float sc = fmaxf(v, 1e-12f) / 127.0f;
            s_scale = sc;
            x_scale[t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_y[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(s_y[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Single-pass smem-cached vectorized SwiGLU + Dynamic INT8 Quant + Group-256 Sum!
// Computes exp once using __expf, caches BF16 act in smem (up to I_half=19968 -> 39.9 KB),
// then quantizes with 16 warps (Block: 512) with ZERO second HBM read or second exp!
// Grid: (T), Block: 512
extern "C" __global__ void swiglu_quant_i8_g256(
    const uint16_t* __restrict__ gu,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int I_half
) {
    int t = blockIdx.x;
    const uint16_t* g_row = gu + (size_t)t * (2 * I_half);
    const uint16_t* u_row = g_row + I_half;
    int8_t* qrow = xq + (size_t)t * I_half;
    int n_groups = I_half >> 8;
    float* gs_row = x_gsum + (size_t)t * n_groups;

    __shared__ float smem[16];
    __shared__ __align__(16) uint16_t s_act[19968]; // 39.9 KB: supports both TP=2 (9984) and TP=1 (19968)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float amax = 0.0f;
    const uint4* gv4 = reinterpret_cast<const uint4*>(g_row);
    const uint4* uv4 = reinterpret_cast<const uint4*>(u_row);
    uint4* sv4 = reinterpret_cast<uint4*>(s_act);
    int n_vec = I_half >> 3;
    for (int v = threadIdx.x; v < n_vec; v += 512) {
        uint4 gu_v = gv4[v];
        uint4 uu_v = uv4[v];
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(&gu_v);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(&uu_v);
        uint16_t out8[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up[k]);
            uint16_t ab = f32_to_bf16((g / (1.0f + __expf(-g))) * u);
            out8[k] = ab;
            amax = fmaxf(amax, fabsf(bf16_to_f32(ab)));
        }
        sv4[v] = *reinterpret_cast<const uint4*>(out8);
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

    for (int g = wid; g < n_groups; g += 16) {
        int base = (g << 8) + (lane << 3);
        uint4 a8 = *reinterpret_cast<const uint4*>(s_act + base);
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(&a8);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(ap[k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(ap[4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}

// Fast lock-free warp-per-group-256 BF16 -> INT8 quant + g256 sum
extern "C" __global__ void quant_bf16_to_i8_g256(
    const uint16_t* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ x_scale,
    float* __restrict__ x_gsum,
    int K
) {
    int t = blockIdx.x;
    const uint16_t* row = x + (size_t)t * K;
    int8_t* qrow = xq + (size_t)t * K;
    int n_groups = K >> 8;
    float* gs_row = x_gsum + (size_t)t * n_groups;

    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < K; i += 256) {
        amax = fmaxf(amax, fabsf(bf16_to_f32(row[i])));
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

    for (int g = wid; g < n_groups; g += 8) {
        int base = (g << 8) + (lane << 3);
        int gsum = 0;
        uint32_t p0 = 0, p1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(row[base + k]) * inv_sc)));
            gsum += q;
            p0 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int q = max(-127, min(127, __float2int_rn(bf16_to_f32(row[base + 4 + k]) * inv_sc)));
            gsum += q;
            p1 |= ((uint32_t)(uint8_t)(int8_t)q) << (k * 8);
        }
        reinterpret_cast<uint2*>(qrow + base)[0] = make_uint2(p0, p1);
        gsum = warp_sum_i32(gsum);
        if (lane == 0) gs_row[g] = (float)gsum;
    }
}
