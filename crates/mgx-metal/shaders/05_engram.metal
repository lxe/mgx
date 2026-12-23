// ============================================================================
// 05_engram.metal: Metal 4.1 NAX Layer-1 Sparse Engram Graft for Muse-Glimmer-1.5
//
// Clean-room Apache-2.0 adapter (`muse_engram_l1_graft_v3.safetensors`):
//   1. engram_norm_bf16:            e_n = rms_norm(e_raw, norm_e, eps)   [M, 6144]
//   2. engram_bf16_gemv / _nax:     k = e_n @ W_key^T, v = e_n @ W_val^T [M, 6656]
//      (both projections run CONCURRENTLY inside the same Metal 4.1 encoder!)
//   3. engram_gate_add_prenorm_gsum: fused RMS(h), RMS(k), dot(hn, kn)/sqrt(H) + bias,
//      g = valid * max(sigmoid(z) - tau, 0), h += (alpha * gamma * g) * v,
//      AND fused Layer-1 input_norm(h) -> x_norm + x_gsum!
// ============================================================================

struct EngramParams {
    uint  M;
    uint  H;          // 6656
    uint  D_eng;      // 6144
    float eps_eng;    // 1e-5 (adapter RMSNorm eps)
    float eps_pre;    // Layer-1 input_norm eps
    float tau;        // 0.40
    float gate_bias;  // 0.03641
    float alpha_gamma;// alpha * gamma
};

// 1. Weighted RMSNorm on [M, D_eng] BF16 -> BF16 (1 TG of 256 threads per token, zero-fills tail M..M_pad)
// Grid: (M_pad, 1, 1), TG: (256, 1, 1)
kernel void engram_norm_bf16(
    device const bfloat* e_raw  [[buffer(0)]],
    device const float*  norm_e [[buffer(1)]],
    device bfloat*       e_out  [[buffer(2)]],
    constant EngramParams& P    [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    const uint D = P.D_eng;
    const uint n4 = D >> 2;
    device bfloat* yrow = e_out + ulong(m) * D;
    if (m >= P.M) {
        for (uint v = tid; v < n4; v += 256u) {
            reinterpret_cast<device bfloat4*>(yrow)[v] = bfloat4(float4(0.0f));
        }
        return;
    }
    device const bfloat* xrow = e_raw + ulong(m) * D;

    float ss = 0.0f;
    for (uint v = tid; v < n4; v += 256u) {
        float4 fv = float4(reinterpret_cast<device const bfloat4*>(xrow)[v]);
        ss += dot(fv, fv);
    }
    ss = simd_sum(ss);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? smem[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(D) + P.eps_eng);

    for (uint v = tid; v < n4; v += 256u) {
        float4 fv = float4(reinterpret_cast<device const bfloat4*>(xrow)[v]);
        float4 wv = reinterpret_cast<device const float4*>(norm_e)[v];
        reinterpret_cast<device bfloat4*>(yrow)[v] = bfloat4(fv * inv * wv);
    }
}

// 2a. Multi-M BF16 GEMV (M <= 4): loads W [N, K] ONCE across all M tokens with low register pressure!
// 4 SGs x 2 rows/SG = 8 rows/TG -> 832 TGs at N=6656 (10.4 TGs/core on 80-core M5 Ultra!)
// Grid: (ceil(N / 8), 1, 1), TG: (128, 1, 1)
kernel void engram_bf16_gemv(
    device const bfloat* X [[buffer(0)]], // [M, K]
    device const bfloat* W [[buffer(1)]], // [N, K]
    device bfloat*       Y [[buffer(2)]], // [M, N]
    constant EngramParams& P [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint r0 = tgid * 8u + sg * 2u;
    const uint N = P.H;
    const uint K = P.D_eng;
    const uint M = min(P.M, 4u);
    if (r0 >= N) return;
    const uint r1 = min(r0 + 1u, N - 1u);

    device const bfloat* wp0 = W + ulong(r0) * K;
    device const bfloat* wp1 = W + ulong(r1) * K;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0a = float4(*reinterpret_cast<device const bfloat4*>(wp0 + k));
        float4 w0b = float4(*reinterpret_cast<device const bfloat4*>(wp0 + k + 4u));
        float4 w1a = float4(*reinterpret_cast<device const bfloat4*>(wp1 + k));
        float4 w1b = float4(*reinterpret_cast<device const bfloat4*>(wp1 + k + 4u));
        for (uint m = 0u; m < M; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            a0[m] += dot(x0, w0a) + dot(x1, w0b);
            a1[m] += dot(x0, w1a) + dot(x1, w1b);
        }
    }

    for (uint m = 0u; m < M; ++m) {
        float s0 = simd_sum(a0[m]);
        float s1 = simd_sum(a1[m]);
        if (lane == 0u) {
            Y[ulong(m) * N + r0] = bfloat(s0);
            if (r0 + 1u < N) Y[ulong(m) * N + r1] = bfloat(s1);
        }
    }
}

// 2b. Zero-SMEM Metal 4.1 NAX 64x64 BF16 GEMM for M = 5..512 (DFlash-2 Verify-16 + BurstEdit + Prefill!)
// Grid: (ceil(N / 64), ceil(M / 64), 1), TG: (128, 1, 1) (4 SGs)
kernel void engram_bf16_gemm_nax(
    device const bfloat* X [[buffer(0)]], // [M_pad, K]
    device const bfloat* W [[buffer(1)]], // [N, K]
    device bfloat*       Y [[buffer(2)]], // [M, N]
    constant EngramParams& P [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    const uint n0 = tgid.x << 6;
    const uint m0 = tgid.y << 6;
    const uint N = P.H;
    const uint K = P.D_eng;
    if (n0 >= N || m0 >= P.M) return;

    const int iK = int(K);
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    using AT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using BT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto ta = AT(const_cast<device bfloat*>(X + ulong(m0) * K), dextents<int, 2>{iK, 64}, array<int, 2>{1, iK});
    auto tb = BT(const_cast<device bfloat*>(W + ulong(n0) * K), dextents<int, 2>{iK, 64}, array<int, 2>{1, iK});
    auto c_acc = op.template get_destination_cooperative_tensor<AT, BT, float>();
    op.run(ta, tb, c_acc);

    #pragma unroll
    for (ushort i = 0; i < c_acc.get_capacity(); ++i) {
        if (!c_acc.is_valid_element(i)) continue;
        auto idx = c_acc.get_multidimensional_index(i);
        uint n = n0 + uint(idx[0]);
        uint m = m0 + uint(idx[1]);
        if (m < P.M && n < N) {
            Y[ulong(m) * N + n] = bfloat(c_acc[i]);
        }
    }
}

// 3. Fused Sparse Engram Gate + Residual Add + Layer-1 PreNorm + Group-256 Sum!
// Matches `run_engram_pytorch.py` bit-for-bit:
//   hn = rms_norm(h, norm_h, eps_eng), kn = rms_norm(k, norm_k, eps_eng)
//   z  = sum(hn * kn) / sqrt(H) + gate_bias
//   g  = valid[m] ? max(sigmoid(z) - tau, 0.0) : 0.0
//   h  = bf16(h + bf16(alpha * gamma * g) * v)
//   x_norm, x_gsum = rms_norm_gsum(h, l1_input_norm, eps_pre)
// Grid: (M, 1, 1), TG: (256, 1, 1) (8 SGs)
kernel void engram_gate_add_prenorm_gsum(
    device bfloat*       h_res     [[buffer(0)]], // [M, H] in-out
    device const bfloat* k_buf     [[buffer(1)]], // [M, H]
    device const bfloat* v_buf     [[buffer(2)]], // [M, H]
    device const uchar*  valid_buf [[buffer(3)]], // [M]
    device const float*  norm_h    [[buffer(4)]], // [H]
    device const float*  norm_k    [[buffer(5)]], // [H]
    device const float*  next_w    [[buffer(6)]], // [H] (layers[1].input_norm)
    device bfloat*       x_norm    [[buffer(7)]], // [M, H]
    device float*        x_gsum    [[buffer(8)]], // [M, H/256]
    constant EngramParams& P       [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint n4 = H >> 2;
    const uint n_groups = H >> 8;
    device bfloat*       hrow = h_res + ulong(m) * H;
    device const bfloat* krow = k_buf + ulong(m) * H;
    device const bfloat* vrow = v_buf + ulong(m) * H;

    threadgroup float smem[16];
    const bool is_valid = (valid_buf[m] != 0u);

    float scale_v = 0.0f;
    float ss_pre = 0.0f;

    if (is_valid) {
        // Pass 1: RMS(h) and RMS(k)
        float ss_h = 0.0f, ss_k = 0.0f;
        for (uint v = tid; v < n4; v += 256u) {
            float4 hv = float4(reinterpret_cast<device const bfloat4*>(hrow)[v]);
            float4 kv = float4(reinterpret_cast<device const bfloat4*>(krow)[v]);
            ss_h += dot(hv, hv);
            ss_k += dot(kv, kv);
        }
        ss_h = simd_sum(ss_h);
        ss_k = simd_sum(ss_k);
        if (lane == 0u) { smem[sg] = ss_h; smem[8u + sg] = ss_k; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_h = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
        float tot_k = simd_sum((lane < 8u) ? smem[8u + lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_h = rsqrt(tot_h / float(H) + P.eps_eng);
        float inv_k = rsqrt(tot_k / float(H) + P.eps_eng);

        // Pass 2: dot(hn, kn)
        float dp = 0.0f;
        for (uint v = tid; v < n4; v += 256u) {
            float4 hv = float4(reinterpret_cast<device const bfloat4*>(hrow)[v]) * inv_h * reinterpret_cast<device const float4*>(norm_h)[v];
            float4 kv = float4(reinterpret_cast<device const bfloat4*>(krow)[v]) * inv_k * reinterpret_cast<device const float4*>(norm_k)[v];
            dp += dot(hv, kv);
        }
        dp = simd_sum(dp);
        if (lane == 0u) smem[sg] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dp = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float z = tot_dp * rsqrt(float(H)) + P.gate_bias;
        float g = max((1.0f / (1.0f + exp(-z))) - P.tau, 0.0f);
        scale_v = float(bfloat(P.alpha_gamma * g));

        if (scale_v != 0.0f) {
            for (uint v = tid; v < n4; v += 256u) {
                float4 hv = float4(reinterpret_cast<device const bfloat4*>(hrow)[v]);
                float4 vv = float4(reinterpret_cast<device const bfloat4*>(vrow)[v]);
                bfloat4 hnew = bfloat4(hv + scale_v * vv);
                reinterpret_cast<device bfloat4*>(hrow)[v] = hnew;
                float4 fh = float4(hnew);
                ss_pre += dot(fh, fh);
            }
            ss_pre = simd_sum(ss_pre);
            if (lane == 0u) smem[sg] = ss_pre;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ss_pre = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            ss_pre = tot_h;
        }
    } else {
        for (uint v = tid; v < n4; v += 256u) {
            float4 hv = float4(reinterpret_cast<device const bfloat4*>(hrow)[v]);
            ss_pre += dot(hv, hv);
        }
        ss_pre = simd_sum(ss_pre);
        if (lane == 0u) smem[sg] = ss_pre;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ss_pre = simd_sum((lane < 8u) ? smem[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 3: Layer-1 input_norm(h_res) -> x_norm + x_gsum
    float inv_pre = rsqrt(ss_pre / float(H) + P.eps_pre);
    device bfloat* yrow = x_norm + ulong(m) * H;
    device float*  gs   = x_gsum + ulong(m) * n_groups;
    for (uint g = sg; g < n_groups; g += 8u) {
        uint base = (g << 8) + (lane << 3);
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(hrow + base));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(hrow + base + 4u));
        float4 w0 = *reinterpret_cast<device const float4*>(next_w + base);
        float4 w1 = *reinterpret_cast<device const float4*>(next_w + base + 4u);
        bfloat4 y0 = bfloat4(r0 * inv_pre * w0);
        bfloat4 y1 = bfloat4(r1 * inv_pre * w1);
        *reinterpret_cast<device bfloat4*>(yrow + base)      = y0;
        *reinterpret_cast<device bfloat4*>(yrow + base + 4u) = y1;
        float4 fy0 = float4(y0);
        float4 fy1 = float4(y1);
        float gsum = simd_sum((fy0.x + fy0.y + fy0.z + fy0.w) + (fy1.x + fy1.y + fy1.z + fy1.w));
        if (lane == 0u) gs[g] = gsum;
    }
}
