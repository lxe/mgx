#pragma once
#include "common.cuh"

// ============================================================================
// NCCL-Free Asymmetric TP=2 Exchange Kernels (WC Mapped Host Memory)
//
// Wave-2 Upgrades:
// 1. 100% uint4 (16B) coalesced PCIe WC reads & writes for BOTH BF16 (8 elems/load)
//    and Q8_0 (16 elems/load -> 16x fewer PCIe transactions on PCIe 3.0 x4 PCH!).
// 2. FUSED All-Reduce + PostNorm (eps=1e-8) + Residual Add + NEXT PreNorm (eps=1e-5)
//    + Dynamic INT8 Quant + Group-256 Sum in ONE kernel!
//    Eliminates 104 kernel launches & 104 full HBM read/write passes of `h`!
// ============================================================================

__device__ __forceinline__ uint4 ld_global_cv_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Coalesced 128-bit (uint4 = 8 BF16 elements) write-combined publish.
// Only threads that wrote execute __threadfence_system() to avoid PCIe fence congestion!
// Grid: (ceil(M * H / (256 * 8))), Block: 256
extern "C" __global__ void tp2_publish_bf16_wc(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ wc_dst,
    int total_elems
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_vec = total_elems >> 3;
    if (idx < n_vec) {
        reinterpret_cast<uint4*>(wc_dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
        __threadfence_system();
    }
}

// Block-32 Q8_0 compressed WC publish: [M, H] BF16 -> qs [M, H] int8 + sc [M, H/32] fp16.
// 8 warps = 256 elements/CTA -> 16 x uint4 (256B = 2 full 128B PCIe WC lines!) + 1 x uint4 (16B) scales!
// Only the 16 writer lanes call __threadfence_system() (16x fewer PCIe system fences than before!).
// Grid: (ceil(H / 256), M), Block: 256
extern "C" __global__ void tp2_publish_q8_wc(
    const uint16_t* __restrict__ src,
    int8_t* __restrict__ wc_qs,
    half* __restrict__ wc_sc,
    int H
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int g32 = blockIdx.x * 8 + wid;
    int lane = threadIdx.x & 31;
    if (g32 * 32 >= H) return;

    const uint16_t* row = src + (size_t)m * H;
    int i = g32 * 32 + lane;
    float v = bf16_to_f32(row[i]);
    float amax = warp_max(fabsf(v));
    float sc = fmaxf(amax, 1e-12f) / 127.0f;
    half sc_h = __float2half(sc);
    float inv_sc = 1.0f / fmaxf(__half2float(sc_h), 1e-12f);
    int8_t q = (int8_t)max(-127, min(127, __float2int_rn(v * inv_sc)));

    __shared__ __align__(16) int8_t sq[256];
    __shared__ __align__(16) half s_sc[8];
    sq[threadIdx.x] = q;
    if (lane == 0) s_sc[wid] = sc_h;
    __syncthreads();
    if (threadIdx.x < 16) {
        reinterpret_cast<uint4*>(wc_qs + (size_t)m * H + blockIdx.x * 256)[threadIdx.x] =
            reinterpret_cast<const uint4*>(sq)[threadIdx.x];
        if (threadIdx.x == 0) {
            reinterpret_cast<uint4*>(wc_sc + (size_t)m * (H >> 5) + blockIdx.x * 8)[0] =
                *reinterpret_cast<const uint4*>(s_sc);
        }
        __threadfence_system();
    }
}

// Block-32 symmetric Q4_0 quantizer -> Write-Combined mapped host memory!
// Cuts TP=2 PCIe activation traffic by 47.1% vs Q8_0 (3,744 B/tok vs 7,072 B/tok)
// and 71.9% vs BF16 (13,312 B/tok)!
// Packed format: 16 bytes (1 uint4) per 32-element block; byte k = (u_even & 0xF) | (u_odd << 4),
// where u = q + 8 in [1, 15], q in [-7, 7], dequant = (float(u) - 8.0f) * sc.
// Grid: (ceil(H / 256), M), Block: 256 (8 warps = 8 blocks of 32 elements -> 8 uint4s + 1 uint4 scales!)
extern "C" __global__ void tp2_publish_q4_wc(
    const uint16_t* __restrict__ src,         // [M, H] bf16
    int8_t* __restrict__ wc_qs,               // [M, H/2] packed u4 (2 nibbles/byte)
    half* __restrict__ wc_sc,                 // [M, H/32] f16
    int H
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int g32 = blockIdx.x * 8 + wid;
    int lane = threadIdx.x & 31;
    if (g32 * 32 >= H) return;

    const uint16_t* row = src + (size_t)m * H;
    int i = g32 * 32 + lane;
    float v = bf16_to_f32(row[i]);
    float amax = warp_max(fabsf(v));
    float sc = fmaxf(amax, 1e-12f) / 7.0f;
    half sc_h = __float2half(sc);
    float inv_sc = 1.0f / fmaxf(__half2float(sc_h), 1e-12f);
    int q = max(-7, min(7, __float2int_rn(v * inv_sc)));
    uint32_t uq = (uint32_t)(q + 8);
    uint32_t uq_next = __shfl_down_sync(0xffffffffu, uq, 1);

    __shared__ __align__(16) uint8_t sq[128];
    __shared__ __align__(16) half s_sc[8];
    if ((lane & 1) == 0) {
        sq[wid * 16 + (lane >> 1)] = (uint8_t)((uq & 0xFu) | ((uq_next & 0xFu) << 4));
    }
    if (lane == 0) s_sc[wid] = sc_h;
    __syncthreads();
    if (threadIdx.x < 8) {
        reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(wc_qs) + (size_t)m * (H >> 1) + blockIdx.x * 128)[threadIdx.x] =
            reinterpret_cast<const uint4*>(sq)[threadIdx.x];
        if (threadIdx.x == 0) {
            reinterpret_cast<uint4*>(wc_sc + (size_t)m * (H >> 5) + blockIdx.x * 8)[0] =
                *reinterpret_cast<const uint4*>(s_sc);
        }
        __threadfence_system();
    }
}

// Broadcast DFlash-2 quantized activations [15, H] i8 + x_scale[15] + x_gsum[15, H/256]
// from GPU0 HBM to WC mapped host memory so GPU1 can run lm_head_hi in parallel!
// Grid: (ceil(15 * H / (256 * 16))), Block: 256
extern "C" __global__ void tp2_publish_df_xq_wc(
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_gsum,
    int8_t* __restrict__ wc_xq,
    float* __restrict__ wc_xsc,
    float* __restrict__ wc_xgs,
    int M,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_vec = (M * H) >> 4;
    bool wrote = false;
    if (idx < n_vec) {
        reinterpret_cast<uint4*>(wc_xq)[idx] = reinterpret_cast<const uint4*>(xq)[idx];
        wrote = true;
    }
    if (blockIdx.x == 0) {
        if (threadIdx.x < M) {
            wc_xsc[threadIdx.x] = x_scale[threadIdx.x];
            wrote = true;
        }
        int n_gs = M * (H >> 8);
        for (int i = threadIdx.x; i < n_gs; i += blockDim.x) {
            wc_xgs[i] = x_gsum[i];
            wrote = true;
        }
    }
    if (wrote) __threadfence_system();
}

// Pull DFlash-2 quantized activations from mapped host WC buffer into GPU1 HBM ONCE (~30 us)
// so GPU1 lm_head reads GPU1 L2 cache instead of PCIe 3.0 x4!
// Grid: (ceil(15 * H / (256 * 16))), Block: 256
extern "C" __global__ void tp2_pull_df_xq_to_vram(
    const int8_t* __restrict__ wc_xq,
    const float* __restrict__ wc_xsc,
    const float* __restrict__ wc_xgs,
    int8_t* __restrict__ dst_xq,
    float* __restrict__ dst_xsc,
    float* __restrict__ dst_xgs,
    int M,
    int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_vec = (M * H) >> 4;
    if (idx < n_vec) {
        reinterpret_cast<uint4*>(dst_xq)[idx] = ld_global_cv_u4(&reinterpret_cast<const uint4*>(wc_xq)[idx]);
    }
    if (blockIdx.x == 0) {
        if (threadIdx.x < M) {
            dst_xsc[threadIdx.x] = wc_xsc[threadIdx.x];
        }
        int n_gs = M * (H >> 8);
        for (int i = threadIdx.x; i < n_gs; i += blockDim.x) {
            dst_xgs[i] = wc_xgs[i];
        }
    }
}

// Fused TP=2 All-Reduce (uint4 coalesced PCIe read!) + PostNorm (eps=1e-8) + Residual Add
// + optional fused Next PreNorm (eps=1e-5) + INT8 Quant + Group-256 Sum!
// When `next_pre_norm_w == nullptr`: stops after updating `residual` (used for last layer when !compute_logits).
// Grid: (M), Block: 256 (8 warps)
extern "C" __global__ void tp2_reduce_postnorm_res_fused(
    uint16_t* __restrict__ residual,          // [M, H] BF16 (updated in-place!)
    const uint16_t* __restrict__ local_part,  // [M, H] BF16
    const uint16_t* __restrict__ peer_bf16,   // [M, H] BF16 (mode 1)
    const int8_t* __restrict__ peer_qs,       // [M, H] int8 (mode 2)
    const half* __restrict__ peer_sc,         // [M, H/32] fp16 (mode 2)
    const float* __restrict__ post_norm_w,    // [H] F32 (pre-offset 1+w)
    const float* __restrict__ next_pre_norm_w,// [H] F32 (optional: next pre-norm or final_norm)
    int8_t* __restrict__ xq,                  // [M, H] i8 (if next_pre_norm_w != null)
    float* __restrict__ x_scale,              // [M] f32
    float* __restrict__ x_gsum,               // [M, H/256] f32
    int H,
    float post_eps,
    float next_eps,
    int peer_mode,
    int quant_last_only                       // if 1, only quantize token t == M-1 into slot 0!
) {
    int t = blockIdx.x;
    uint16_t* res_row = residual + (size_t)t * H;
    const uint16_t* loc_row = local_part + (size_t)t * H;
    const uint16_t* pb_row = peer_bf16 ? (peer_bf16 + (size_t)t * H) : nullptr;
    const int8_t* pq_row = peer_qs ? (peer_qs + (size_t)t * H) : nullptr;
    const half* ps_row = peer_sc ? (peer_sc + (size_t)t * (H >> 5)) : nullptr;

    __shared__ float smem[8];
    __shared__ float s_inv_post;
    __shared__ float s_inv_pre;
    __shared__ float s_scale;
    __shared__ float s_ps[208];      // H/32 = 208 scales for Q8_0
    __shared__ __align__(16) uint16_t s_v[6656];   // 13.3 KB smem (16B aligned for uint4!)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Pass 1: Coalesced uint4 read of local + peer ONCE over PCIe into s_v, compute PostNorm RMS
    float ss = 0.0f;
    if (peer_mode == 0) {
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 u = lv4[v];
            sv4[v] = u;
            const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float fv = bf16_to_f32(p[k]);
                ss = __fmaf_rn(fv, fv, ss);
            }
        }
    } else if (peer_mode == 1 || peer_mode == 3) {
        // peer_mode == 1: mapped host BF16 (ld_global_cv_u4); peer_mode == 3: local VRAM BF16 (PP=2 prefill!)
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* pv4 = reinterpret_cast<const uint4*>(pb_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n8 = H >> 3;
        for (int v = threadIdx.x; v < n8; v += 256) {
            uint4 lu = lv4[v];
            uint4 pu = (peer_mode == 1) ? ld_global_cv_u4(&pv4[v]) : pv4[v];
            const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
            const uint16_t* pp = reinterpret_cast<const uint16_t*>(&pu);
            uint16_t out8[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint16_t sb = f32_to_bf16(bf16_to_f32(lp[k]) + bf16_to_f32(pp[k]));
                out8[k] = sb;
                float fv = bf16_to_f32(sb);
                ss = __fmaf_rn(fv, fv, ss);
            }
            sv4[v] = *reinterpret_cast<const uint4*>(out8);
        }
    } else if (peer_mode == 4) {
        // peer_mode == 4: Q4_0 WC -> ONE coherent 16-byte PCIe read per 32-element block (208 threads, 1 pass!)
        if (threadIdx.x < 26) {
            uint4 sc8 = ld_global_cv_u4(&reinterpret_cast<const uint4*>(ps_row)[threadIdx.x]);
            const half* hp = reinterpret_cast<const half*>(&sc8);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                s_ps[threadIdx.x * 8 + k] = __half2float(hp[k]);
            }
        }
        __syncthreads();
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint8_t* pq4_row = reinterpret_cast<const uint8_t*>(peer_qs) + (size_t)t * (H >> 1);
        const uint4* pq4 = reinterpret_cast<const uint4*>(pq4_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n32 = H >> 5; // 208 blocks of 32 elements
        for (int v = threadIdx.x; v < n32; v += 256) {
            uint4 qu = ld_global_cv_u4(&pq4[v]); // 16 bytes = 32 4-bit nibbles in ONE 16B PCIe transaction!
            float sc = s_ps[v];
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qu);
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                uint4 lu = lv4[v * 4 + c];
                const uint16_t* lp = reinterpret_cast<const uint16_t*>(&lu);
                uint16_t out8[8];
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    uint8_t packed = qb[c * 4 + b];
                    float p0 = (float)((int)(packed & 0xFu) - 8) * sc;
                    float p1 = (float)((int)(packed >> 4) - 8) * sc;
                    uint16_t sb0 = f32_to_bf16(bf16_to_f32(lp[b * 2]) + p0);
                    uint16_t sb1 = f32_to_bf16(bf16_to_f32(lp[b * 2 + 1]) + p1);
                    out8[b * 2] = sb0;
                    out8[b * 2 + 1] = sb1;
                    float f0 = bf16_to_f32(sb0);
                    float f1 = bf16_to_f32(sb1);
                    ss = __fmaf_rn(f0, f0, ss);
                    ss = __fmaf_rn(f1, f1, ss);
                }
                sv4[v * 4 + c] = *reinterpret_cast<const uint4*>(out8);
            }
        }
    } else {
        // peer_mode == 2: Q8_0 WC -> coalesced uint4 (16 bytes = 16 int8s!) PCIe read!
        // First load 208 FP16 scales (416 bytes = 26 uint4s) coalesced!
        if (threadIdx.x < 26) {
            uint4 sc8 = ld_global_cv_u4(&reinterpret_cast<const uint4*>(ps_row)[threadIdx.x]);
            const half* hp = reinterpret_cast<const half*>(&sc8);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                s_ps[threadIdx.x * 8 + k] = __half2float(hp[k]);
            }
        }
        __syncthreads();
        const uint4* lv4 = reinterpret_cast<const uint4*>(loc_row);
        const uint4* pq4 = reinterpret_cast<const uint4*>(pq_row);
        uint4* sv4 = reinterpret_cast<uint4*>(s_v);
        int n16 = H >> 4; // 416 vectors of 16 elements
        for (int v = threadIdx.x; v < n16; v += 256) {
            uint4 qu = ld_global_cv_u4(&pq4[v]); // 16 int8s in ONE coherent 16-byte PCIe transaction!
            uint4 l0 = lv4[v * 2];
            uint4 l1 = lv4[v * 2 + 1];
            float sc = s_ps[v >> 1];
            const int8_t* qp = reinterpret_cast<const int8_t*>(&qu);
            const uint16_t* lp0 = reinterpret_cast<const uint16_t*>(&l0);
            const uint16_t* lp1 = reinterpret_cast<const uint16_t*>(&l1);
            uint16_t o0[8], o1[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint16_t sb0 = f32_to_bf16(bf16_to_f32(lp0[k]) + (float)qp[k] * sc);
                uint16_t sb1 = f32_to_bf16(bf16_to_f32(lp1[k]) + (float)qp[8 + k] * sc);
                o0[k] = sb0;
                o1[k] = sb1;
                float f0 = bf16_to_f32(sb0);
                float f1 = bf16_to_f32(sb1);
                ss = __fmaf_rn(f0, f0, ss);
                ss = __fmaf_rn(f1, f1, ss);
            }
            sv4[v * 2] = *reinterpret_cast<const uint4*>(o0);
            sv4[v * 2 + 1] = *reinterpret_cast<const uint4*>(o1);
        }
    }

    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv_post = rsqrtf(s / (float)H + post_eps);
    }
    __syncthreads();
    float inv_rms_post = s_inv_post;

    // Pass 2: Apply post_norm_w, add to residual, store updated residual to HBM AND s_v,
    // and accumulate ss_pre for fused next PreNorm!
    float ss_pre = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        float normed = bf16_to_f32(f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms_post * post_norm_w[i]));
        uint16_t r_new = f32_to_bf16(bf16_to_f32(res_row[i]) + normed);
        res_row[i] = r_new;
        s_v[i] = r_new;
        float rf = bf16_to_f32(r_new);
        ss_pre = __fmaf_rn(rf, rf, ss_pre);
    }

    if (!next_pre_norm_w) return;
    if (quant_last_only && t != (int)(gridDim.x - 1)) return;
    int q_t = quant_last_only ? 0 : t;

    ss_pre = warp_sum(ss_pre);
    if (lane == 0) smem[wid] = ss_pre;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) s_inv_pre = rsqrtf(s / (float)H + next_eps);
    }
    __syncthreads();
    float inv_rms_pre = s_inv_pre;

    // Pass 3: Next PreNorm + amax (pure on-chip s_v!)
    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms_pre * next_pre_norm_w[i]);
        s_v[i] = yb;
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
            x_scale[q_t] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_scale;

    // Pass 4: Lock-free warp-per-group-256 INT8 quant + gsum directly from s_v!
    int n_groups = H >> 8;
    int8_t* qrow = xq + (size_t)q_t * H;
    float* gs_row = x_gsum + (size_t)q_t * n_groups;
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

// Wave-5B PP=2 Prefill Handoff: GPU1 pulls [M, H] BF16 hidden state from mapped host memory
// into local VRAM `dst_h`, AND computes Layer 26 input_norm + INT8 quant + gsum in ONE fused kernel!
// Grid: (M), Block: 256
extern "C" __global__ void tp2_pull_bf16_rmsnorm_quant(
    const uint16_t* __restrict__ src_host,  // [M, H] BF16 in mapped host memory
    uint16_t* __restrict__ dst_h,           // [M, H] BF16 in GPU1 local VRAM
    const float* __restrict__ norm_w,       // [H] F32 (pre-offset 1+w)
    int8_t* __restrict__ xq,                // [M, H] i8
    float* __restrict__ x_scale,            // [M] f32
    float* __restrict__ x_gsum,             // [M, H/256] f32
    int H,
    float eps
) {
    int t = blockIdx.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(src_host + (size_t)t * H);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_h + (size_t)t * H);
    __shared__ __align__(16) uint16_t s_v[6656];
    __shared__ float smem[8];
    __shared__ float s_inv;
    __shared__ float s_scale;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    float ss = 0.0f;
    int n8 = H >> 3;
    uint4* sv4 = reinterpret_cast<uint4*>(s_v);
    for (int v = threadIdx.x; v < n8; v += 256) {
        uint4 u = ld_global_cv_u4(&src4[v]);
        dst4[v] = u;
        sv4[v] = u;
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
        if (lane == 0) s_inv = rsqrtf(v / (float)H + eps);
    }
    __syncthreads();
    float inv_rms = s_inv;

    float amax = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        uint16_t yb = f32_to_bf16(bf16_to_f32(s_v[i]) * inv_rms * norm_w[i]);
        s_v[i] = yb;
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

    int n_groups = H >> 8;
    int8_t* qrow = xq + (size_t)t * H;
    float* gs_row = x_gsum + (size_t)t * n_groups;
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

// Compact 2-tap capture on GPU1 (layers 37 & 49 -> slots 0 & 1 of [M, 2, H])
// Grid: (ceil((H/8)/256), M), Block: 256
extern "C" __global__ void capture_tap_compact2_bf16(
    const uint16_t* __restrict__ h_in,
    uint16_t* __restrict__ tap_out2,
    int H,
    int slot2
) {
    int t = blockIdx.y;
    int v = blockIdx.x * 256 + threadIdx.x;
    int n8 = H >> 3;
    if (v < n8) {
        const uint4* src = reinterpret_cast<const uint4*>(h_in + (size_t)t * H);
        uint4* dst = reinterpret_cast<uint4*>(tap_out2 + ((size_t)t * 2 + slot2) * H);
        dst[v] = src[v];
    }
}

// Scatter GPU1's compact [M, 2, H] taps (37 & 49) into GPU0's [M, 5, H] tap_buf at slots 3 & 4!
// Grid: (ceil((H/8)/256), M, 2), Block: 256
extern "C" __global__ void scatter_taps_34_bf16(
    const uint16_t* __restrict__ tap_in2,
    uint16_t* __restrict__ tap_out5,
    int H
) {
    int t = blockIdx.y;
    int slot2 = blockIdx.z;
    int v = blockIdx.x * 256 + threadIdx.x;
    int n8 = H >> 3;
    if (v < n8) {
        const uint4* src = reinterpret_cast<const uint4*>(tap_in2 + ((size_t)t * 2 + slot2) * H);
        uint4* dst = reinterpret_cast<uint4*>(tap_out5 + ((size_t)t * 5 + 3 + slot2) * H);
        dst[v] = src[v];
    }
}
