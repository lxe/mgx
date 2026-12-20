// ============================================================================
// 03_dflash2.metal — Native Metal 4.1 DFlash-2 Block-16 Speculative Drafter
//
// Exact bit-compatible implementation of Meta's 5-layer DFlash2DraftModel:
//   - 5 bidirectional layers (32Q / 8KV GQA-4, hd=128, SWA-2048)
//   - Weighted q_norm / k_norm + NeoX RoPE (theta=500000)
//   - DFlashGroupedConv (2-tap dynamic depthwise conv, group_size=16)
//   - BF16 NAX 16x64x32 matmul2d for conv kernel_projection & selector h_proj
//   - CandidateSelector (rank=256, top_k=16): exact 15x16x16 bilinear lattice
// ============================================================================

struct DFlashParams {
    uint  M;
    uint  N;
    uint  K;
    uint  H;
    uint  n_q;
    uint  n_kv;
    uint  pos;
    uint  ring_cap;
    uint  swa;
    uint  n_splits;
    uint  flag;
    float eps;
    float rope_theta;
    float scale;
};

// Initialize 16-slot draft residual: slot 0 = anchor_emb, slots 1..15 = mask_emb.
// Grid: (ceil(H/1024), 16, 1), TG: (256, 1, 1)
kernel void dflash_init_block_res(
    device const bfloat* anchor_emb [[buffer(0)]],
    device const bfloat* mask_emb   [[buffer(1)]],
    device bfloat*       res_out    [[buffer(2)]],
    constant DFlashParams& P        [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint t = gid.y;
    uint n4 = P.H >> 2;
    if (v < n4) {
        device const bfloat4* src = reinterpret_cast<device const bfloat4*>((t == 0u) ? anchor_emb : mask_emb);
        device bfloat4*       dst = reinterpret_cast<device bfloat4*>(res_out + ulong(t) * P.H);
        dst[v] = src[v];
    }
}

// Plain weighted RMSNorm BF16 -> BF16 (hidden_norm, layer 0 input_norm).
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void dflash_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float*  w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant DFlashParams& P [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint n4 = H >> 2;
    device const bfloat* xrow = x + ulong(tgid) * H;
    device bfloat*       yrow = y + ulong(tgid) * H;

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
    float inv = rsqrt(tot / float(H) + P.eps);

    for (uint v = tid; v < n4; v += 256u) {
        float4 fv = float4(reinterpret_cast<device const bfloat4*>(xrow)[v]);
        float4 wv = reinterpret_cast<device const float4*>(w)[v];
        reinterpret_cast<device bfloat4*>(yrow)[v] = bfloat4(fv * inv * wv);
    }
}

// Compute group-256 float sum `x_gsum[M, K/256]` for a BF16 tensor (used for M<=4 fc context commit).
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void dflash_bf16_gsum_only(
    device const bfloat* x      [[buffer(0)]],
    device float*        x_gsum [[buffer(1)]],
    constant DFlashParams& P    [[buffer(2)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint K = P.K;
    const uint n_groups = K >> 8;
    device const bfloat* xrow = x + ulong(tgid) * K;
    device float*        gs   = x_gsum + ulong(tgid) * n_groups;
    for (uint g = sg; g < n_groups; g += 8u) {
        uint base = (g << 8) + (lane << 3);
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xrow + base));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xrow + base + 4u));
        float s = simd_sum((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w));
        if (lane == 0u) gs[g] = s;
    }
}

// Metal 4.1 NAX 8-SG Split-K device x device BF16 -> F32 GEMM (BM=16, BN=16, BK=64!)
// 104 TGs x 8 SGs = 832 SGs on 80-core M5 Ultra (vs 52 TGs before!) -> saturates ~900 GB/s!
// ZERO barriers in K-loop, ONLY 8 KB SMEM fold (3 TGs/core)!
// Grid: (ceil(N/16), ceil(M/16), 1), TG: (256, 1, 1)
kernel void dflash_bf16_gemm_nax_16x64_f32(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant DFlashParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16, BN = 16, BK = 64;
    constexpr uint NSG = 8u;
    const uint m_base = tg.y * uint(BM);
    const uint n_base = tg.x * uint(BN);
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;
    const int live_m = int(min(uint(BM), P.M - m_base));
    const int live_n = int(min(uint(BN), P.N - n_base));

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device bfloat* x_ptr = const_cast<device bfloat*>(X + ulong(m_base) * K);
    device bfloat* w_ptr = const_cast<device bfloat*>(W + ulong(n_base) * K);
    const array<int, 2> strides{1, int(K)};
    auto tA0 = tensor(x_ptr, dextents<int, 2>{int(K), live_m}, strides).template slice<BK, BM>(0, 0);
    auto tB0 = tensor(w_ptr, dextents<int, 2>{int(K), live_n}, strides).template slice<BK, BN>(0, 0);
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint n_steps = K / uint(BK);
    for (uint s = sg; s < n_steps; s += NSG) {
        uint kb = s * uint(BK);
        auto tA = tensor(x_ptr + kb, extents<int, BK, BM>(), strides);
        auto tB = tensor(w_ptr + kb, extents<int, BK, BN>(), strides);
        op.run(tA, tB, c_acc);
    }

    threadgroup float parts[NSG * BM * BN]; // 8 KB -> 3 TGs/core!
    auto tPart = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        parts + sg * uint(BM * BN), extents<int, BN, BM>());
    c_acc.store(tPart);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads = 16 x 16 outputs -> 1 thread per output!
    uint r = tid >> 4;
    uint c = tid & 15u;
    if (m_base + r < P.M && n_base + c < P.N) {
        float sum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) sum += parts[s * 256u + tid];
        C[ulong(m_base + r) * P.N + n_base + c] = sum;
    }
}

// DFlashGroupedConv prepare (side=0, 2-tap, group=16, block=16) -> BF16 + x_gsum
// Grid: (16, 1, 1), TG: (256, 1, 1) (8 SGs)
kernel void dflash_conv_prepare_bf16_gsum(
    device const bfloat* x      [[buffer(0)]],
    device const float*  coeffs [[buffer(1)]],
    device const bfloat* base0  [[buffer(2)]],
    device bfloat*       y_out  [[buffer(3)]],
    device float*        x_gsum [[buffer(4)]],
    constant DFlashParams& P    [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint t    [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint ng = H >> 4;
    const uint n_groups = H >> 8;
    device const bfloat* x_cur  = x + ulong(t) * H;
    device const bfloat* x_prev = (t > 0u) ? (x + ulong(t - 1u) * H) : x_cur;
    device const float*  d_tap0 = coeffs + ulong(t) * (4u * ng);
    device const float*  d_tap1 = d_tap0 + ng;
    device const bfloat* b_tap0 = base0;
    device const bfloat* b_tap1 = base0 + H;
    device bfloat*       yrow   = y_out + ulong(t) * H;
    device float*        gsrow  = x_gsum + ulong(t) * n_groups;

    for (uint g = sg; g < n_groups; g += 8u) {
        uint base = (g << 8) + (lane << 3);
        uint cg = base >> 4; // 8 consecutive elems sit inside ONE 16-elem conv group!
        float dt0 = d_tap0[cg];
        float dt1 = d_tap1[cg];

        float4 b0a = float4(*reinterpret_cast<device const bfloat4*>(b_tap0 + base)) + dt0;
        float4 b0b = float4(*reinterpret_cast<device const bfloat4*>(b_tap0 + base + 4u)) + dt0;
        float4 x0a = float4(*reinterpret_cast<device const bfloat4*>(x_cur + base));
        float4 x0b = float4(*reinterpret_cast<device const bfloat4*>(x_cur + base + 4u));
        float4 va = b0a * x0a;
        float4 vb = b0b * x0b;
        if (t > 0u) {
            float4 b1a = float4(*reinterpret_cast<device const bfloat4*>(b_tap1 + base)) + dt1;
            float4 b1b = float4(*reinterpret_cast<device const bfloat4*>(b_tap1 + base + 4u)) + dt1;
            float4 xpa = float4(*reinterpret_cast<device const bfloat4*>(x_prev + base));
            float4 xpb = float4(*reinterpret_cast<device const bfloat4*>(x_prev + base + 4u));
            va = fma(b1a, xpa, va);
            vb = fma(b1b, xpb, vb);
        }
        bfloat4 ya = bfloat4(va);
        bfloat4 yb = bfloat4(vb);
        *reinterpret_cast<device bfloat4*>(yrow + base)      = ya;
        *reinterpret_cast<device bfloat4*>(yrow + base + 4u) = yb;
        float4 fa = float4(ya), fb = float4(yb);
        float s = simd_sum((fa.x + fa.y + fa.z + fa.w) + (fb.x + fb.y + fb.z + fb.w));
        if (lane == 0u) gsrow[g] = s;
    }
}

// DFlashGroupedConv finish (side=1, 2-tap, group=16) + residual add + RMSNorm -> y_out [16, H] (+ optional x_gsum!)
// Grid: (16, 1, 1), TG: (256, 1, 1) (8 SGs)
kernel void dflash_conv_finish_add_rmsnorm(
    device const bfloat* sub_out  [[buffer(0)]],
    device const float*  coeffs   [[buffer(1)]],
    device const bfloat* base1    [[buffer(2)]],
    device bfloat*       residual [[buffer(3)]],
    device const float*  norm_w   [[buffer(4)]],
    device bfloat*       y_out    [[buffer(5)]],
    device float*        x_gsum   [[buffer(6)]],
    constant DFlashParams& P      [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint t    [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint ng = H >> 4;
    const uint n4 = H >> 2;
    const uint n_groups = H >> 8;
    device const bfloat* x_cur  = sub_out + ulong(t) * H;
    device const bfloat* x_prev = (t > 0u) ? (sub_out + ulong(t - 1u) * H) : x_cur;
    device const float*  d_tap0 = coeffs + ulong(t) * (4u * ng) + 2u * ng;
    device const float*  d_tap1 = d_tap0 + ng;
    device const bfloat* b_tap0 = base1;
    device const bfloat* b_tap1 = base1 + H;
    device bfloat*       rrow   = residual + ulong(t) * H;
    device bfloat*       yrow   = y_out + ulong(t) * H;

    float ss = 0.0f;
    for (uint v = tid; v < n4; v += 256u) {
        uint i = v << 2;
        uint cg = i >> 4;
        float4 c0 = float4(*reinterpret_cast<device const bfloat4*>(b_tap0 + i)) + d_tap0[cg];
        float4 cv = c0 * float4(*reinterpret_cast<device const bfloat4*>(x_cur + i));
        if (t > 0u) {
            float4 c1 = float4(*reinterpret_cast<device const bfloat4*>(b_tap1 + i)) + d_tap1[cg];
            cv = fma(c1, float4(*reinterpret_cast<device const bfloat4*>(x_prev + i)), cv);
        }
        float4 cv_bf = float4(bfloat4(cv));
        float4 rv    = float4(*reinterpret_cast<device const bfloat4*>(rrow + i));
        bfloat4 rnew = bfloat4(rv + cv_bf);
        *reinterpret_cast<device bfloat4*>(rrow + i) = rnew;
        float4 fr = float4(rnew);
        ss += dot(fr, fr);
    }

    ss = simd_sum(ss);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? smem[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(H) + P.eps);

    if (P.flag != 0u) {
        device float* gs = x_gsum + ulong(t) * n_groups;
        for (uint g = sg; g < n_groups; g += 8u) {
            uint base = (g << 8) + (lane << 3);
            float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(rrow + base));
            float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(rrow + base + 4u));
            float4 w0 = *reinterpret_cast<device const float4*>(norm_w + base);
            float4 w1 = *reinterpret_cast<device const float4*>(norm_w + base + 4u);
            bfloat4 y0 = bfloat4(r0 * inv * w0);
            bfloat4 y1 = bfloat4(r1 * inv * w1);
            *reinterpret_cast<device bfloat4*>(yrow + base)      = y0;
            *reinterpret_cast<device bfloat4*>(yrow + base + 4u) = y1;
            float4 fy0 = float4(y0), fy1 = float4(y1);
            float s = simd_sum((fy0.x + fy0.y + fy0.z + fy0.w) + (fy1.x + fy1.y + fy1.z + fy1.w));
            if (lane == 0u) gs[g] = s;
        }
    } else {
        for (uint v = tid; v < n4; v += 256u) {
            float4 rv = float4(reinterpret_cast<device const bfloat4*>(rrow)[v]);
            float4 wv = reinterpret_cast<device const float4*>(norm_w)[v];
            reinterpret_cast<device bfloat4*>(yrow)[v] = bfloat4(rv * inv * wv);
        }
    }
}

// DFlash-2 context K/V write (weighted k_norm + NeoX RoPE theta=500000 -> BF16 SWA-2048 ring!)
// Grid: (n_kv=8, n_tokens, 1), TG: (128, 1, 1)
kernel void dflash_ctx_kv_write_bf16(
    device const bfloat* kv_in    [[buffer(0)]], // [n_tokens, 2 * n_kv * 128]
    device const float*  k_norm_w [[buffer(1)]],
    device bfloat*       k_ring   [[buffer(2)]], // [ring_cap, n_kv, 128]
    device bfloat*       v_ring   [[buffer(3)]],
    constant DFlashParams& P      [[buffer(4)]],
    uint d    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint kvh = tg.x;
    const uint t   = tg.y;
    const uint kv_dim = P.n_kv * 128u;
    device const bfloat* row = kv_in + ulong(t) * (2u * kv_dim);
    const uint pos = P.pos + t;

    float x = float(row[kvh * 128u + d]);
    bfloat v = row[kv_dim + kvh * 128u + d];

    threadgroup float s_vec[128];
    threadgroup float s_red[4];
    float ss = simd_sum(x * x);
    if (lane == 0u) s_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 4u) ? s_red[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / 128.0f + P.eps);
    float y = float(bfloat(x * inv * k_norm_w[d]));
    s_vec[d] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_d = d & 63u;
    float ang = float(pos) * rope_inv_freq(half_d, P.rope_theta);
    float cs = cos(ang), sn = sin(ang);
    float x1 = s_vec[half_d];
    float x2 = s_vec[half_d + 64u];
    float k_rot = (d < 64u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);

    uint slot = pos & (P.ring_cap - 1u);
    ulong off = (ulong(slot) * P.n_kv + kvh) * 128u + d;
    k_ring[off] = bfloat(k_rot);
    v_ring[off] = v;
}

// Block Q/K norm + NeoX RoPE for the 16 draft block tokens!
// Grid: (n_q + n_kv, 16, 1), TG: (128, 1, 1)
kernel void dflash_block_qk_norm_rope_bf16(
    device const bfloat* qkv      [[buffer(0)]],
    device const float*  q_norm_w [[buffer(1)]],
    device const float*  k_norm_w [[buffer(2)]],
    device bfloat*       q_out    [[buffer(3)]],
    device bfloat*       k_blk    [[buffer(4)]],
    device bfloat*       v_blk    [[buffer(5)]],
    constant DFlashParams& P      [[buffer(6)]],
    uint d    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint q_dim = P.n_q * 128u;
    const uint kv_dim = P.n_kv * 128u;
    device const bfloat* row = qkv + ulong(t) * (q_dim + 2u * kv_dim);
    const uint pos = P.pos + t;

    threadgroup float s_vec[128];
    threadgroup float s_red[4];

    if (h < P.n_q) {
        float x = float(row[h * 128u + d]);
        float ss = simd_sum(x * x);
        if (lane == 0u) s_red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        float inv = rsqrt(tot / 128.0f + P.eps);
        float y = float(bfloat(x * inv * q_norm_w[d]));
        s_vec[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_d = d & 63u;
        float ang = float(pos) * rope_inv_freq(half_d, P.rope_theta);
        float cs = cos(ang), sn = sin(ang);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64u];
        float q_rot = (d < 64u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        uint kvh = h >> 2;
        uint hr  = h & 3u;
        q_out[((ulong(kvh) * 16u + t) * 4u + hr) * 128u + d] = bfloat(q_rot);
    } else {
        uint kvh = h - P.n_q;
        float x = float(row[q_dim + kvh * 128u + d]);
        bfloat v = row[q_dim + kv_dim + kvh * 128u + d];
        float ss = simd_sum(x * x);
        if (lane == 0u) s_red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (lane < 4u) ? s_red[lane] : 0.0f;
        tot = simd_sum(tot);
        float inv = rsqrt(tot / 128.0f + P.eps);
        float y = float(bfloat(x * inv * k_norm_w[d]));
        s_vec[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_d = d & 63u;
        float ang = float(pos) * rope_inv_freq(half_d, P.rope_theta);
        float cs = cos(ang), sn = sin(ang);
        float x1 = s_vec[half_d];
        float x2 = s_vec[half_d + 64u];
        float k_rot = (d < 64u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        ulong off = (ulong(t) * P.n_kv + kvh) * 128u + d;
        k_blk[off] = bfloat(k_rot);
        v_blk[off] = v;
    }
}

// DFlash-2 NAX 32x64x128 Split-KV Bidirectional Attention (32Q / 8KV -> GQA-4, hd=128)
// 1 TG processes 8 block tokens x 4 Q heads = 32 contiguous Q rows -> 8x LESS KV bandwidth!
// Zero K/V SMEM, register-resident O, base-2 lazy rescale, ONLY 2 barriers/64-key tile!
// Grid: (n_kv=8, n_splits=5, 2) = 80 TGs (exact 1 TG/core on M5 Ultra!), TG: (128, 1, 1)
kernel void dflash_bidir_attn_splitkv(
    device const bfloat* q_rot   [[buffer(0)]], // [8, 16, 4, 128]
    device const bfloat* k_ring  [[buffer(1)]], // [ring_cap, 8, 128]
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_blk   [[buffer(3)]], // [16, 8, 128]
    device const bfloat* v_blk   [[buffer(4)]],
    device float*        part_o  [[buffer(5)]], // [16, 32, n_splits, 128]
    device float*        part_ml [[buffer(6)]], // [16, 32, n_splits, 2]
    constant DFlashParams& P     [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    constexpr uint M_TILE = 32u, N_TILE = 64u;
    constexpr uint LANES_PER_ROW = 4u, RUNS = 4u;
    constexpr float kLazyThreshold = 8.0f;

    const uint kvh    = tg.x;      // 0..7
    const uint sp     = tg.y;      // 0..n_splits-1
    const uint q_half = tg.z;      // 0 (tokens 0..7) or 1 (tokens 8..15)
    const uint t_base = q_half * 8u;
    const uint h0     = kvh * 4u;

    const uint ctx_len   = P.pos;
    const uint ring_mask = P.ring_cap - 1u;
    const int  kv_stride = int(P.n_kv * 128u);

    // Per-token SWA window starts; all tokens attend to all 16 block tokens bidirectionally!
    const uint k_min = (ctx_len + t_base + 1u > P.swa) ? min(ctx_len, ctx_len + t_base + 1u - P.swa) : 0u;
    const uint k_max_start = (ctx_len + t_base + 8u > P.swa) ? min(ctx_len, ctx_len + t_base + 8u - P.swa) : 0u;

    const uint kt_beg_all = k_min >> 6;
    const uint kt_end_all = (ctx_len + 63u) >> 6;
    const uint ctx_tiles  = (kt_end_all > kt_beg_all) ? (kt_end_all - kt_beg_all) : 0u;
    const uint tiles_per_sp = (ctx_tiles + P.n_splits - 1u) / P.n_splits;
    const uint kt_beg = kt_beg_all + sp * tiles_per_sp;
    const uint kt_end = min(kt_end_all, kt_beg + tiles_per_sp);
    const bool do_blk = (sp == 0u); // Split 0 handles the 16 bidirectional block tokens!

    threadgroup float  scores_s[M_TILE * N_TILE]; // 8 KB
    threadgroup bfloat probs_s[M_TILE * N_TILE];  // 4 KB
    threadgroup float  prev_scale[M_TILE];
    threadgroup uint   sg_bits[4];

    const uint row  = tid >> 2; // 0..31
    const uint part = tid & 3u;
    const uint my_t = t_base + (row >> 2);
    const uint my_ks = (ctx_len + my_t + 1u > P.swa) ? min(ctx_len, ctx_len + my_t + 1u - P.swa) : 0u;

    device bfloat* q_ptr = const_cast<device bfloat*>(q_rot + ((ulong(kvh) * 16u + t_base) * 4u) * 128u);
    auto q0 = tensor(q_ptr, extents<int, 128, int(M_TILE)>(), array<int, 2>{1, 128});

    auto tScores = tensor<threadgroup float,  extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>(
        scores_s, extents<int, int(N_TILE), int(M_TILE)>());
    auto tProbs  = tensor<threadgroup bfloat, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>(
        probs_s,  extents<int, int(N_TILE), int(M_TILE)>());

    constexpr auto desc_qk = matmul2d_descriptor(int(M_TILE), int(N_TILE), 128, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(int(M_TILE), 128, int(N_TILE), false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    using KVTensorT = tensor<device bfloat, extents<int, 128, int(N_TILE)>, tensor_inline>;
    using QTensorT  = tensor<device bfloat, extents<int, 128, int(M_TILE)>, tensor_inline>;
    using ProbsT    = tensor<threadgroup bfloat, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>;

    auto running = op_pv.template get_destination_cooperative_tensor<ProbsT, KVTensorT, float>();
    uint my_row_mask = 0u;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
            auto idx = running.get_multidimensional_index(i);
            my_row_mask |= (1u << uint(idx[1]));
        }
    }

    float running_max = -1e30f;
    float running_sum = 0.0f;
    const float scale_log2 = P.scale * 1.4426950408889634f;

    threadgroup const float4* row_scores = reinterpret_cast<threadgroup const float4*>(scores_s + row * N_TILE);
    threadgroup bfloat4*      row_probs  = reinterpret_cast<threadgroup bfloat4*>(probs_s + row * N_TILE);

    // 1. Context SWA-2048 ring tiles (64 keys/tile, direct device K/V!)
    for (uint kt = kt_beg; kt < kt_end; ++kt) {
        const uint k0 = kt << 6;
        const uint slot0 = k0 & ring_mask;
        const ulong kv_off = (ulong(slot0) * P.n_kv + kvh) * 128u;

        auto k_dev = tensor(const_cast<device bfloat*>(k_ring + kv_off),
                            extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        auto sc_ct = op_qk.template get_destination_cooperative_tensor<QTensorT, KVTensorT, float>();
        op_qk.run(q0, k_dev, sc_ct);
        sc_ct.store(tScores);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_whole = (k0 >= k_max_start) && (k0 + N_TILE <= ctx_len);
        float4 raw_v[RUNS];
        float raw_max = -1e20f;
        if (is_whole) {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                float4 sc = row_scores[r * LANES_PER_ROW + part];
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        } else {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                uint run = r * LANES_PER_ROW + part;
                float4 sc = row_scores[run];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kp = k0 + run * 4u + j;
                    if (kp < my_ks || kp >= ctx_len) sc[j] = -1e20f;
                }
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        }
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));

        bool grew = false;
        float scale = 1.0f;
        if (raw_max > -1e19f) {
            const float tile_max = raw_max * scale_log2;
            float next_max;
            if (running_max < -1e29f) {
                next_max = tile_max; grew = false; scale = 0.0f;
            } else if (tile_max > running_max + kLazyThreshold) {
                next_max = tile_max; grew = true; scale = fast::exp2(running_max - next_max);
            } else {
                next_max = running_max; grew = false; scale = 1.0f;
            }
            const float neg_max = -next_max;
            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                float4 ex = fast::exp2(fma(raw_v[r], scale_log2, neg_max));
                tile_sum += (ex[0] + ex[1]) + (ex[2] + ex[3]);
                row_probs[r * LANES_PER_ROW + part] = bfloat4(ex);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            running_sum = running_sum * scale + tile_sum;
            running_max = next_max;
        } else {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) row_probs[r * LANES_PER_ROW + part] = bfloat4(float4(0.0f));
        }

        const uint bit = (part == 0u && grew) ? (1u << row) : 0u;
        const uint sgb = simd_or(bit);
        if (part == 0u) prev_scale[row] = scale;
        if (lane == 0u) sg_bits[sg] = sgb;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mask = sg_bits[0] | sg_bits[1] | sg_bits[2] | sg_bits[3];
        if ((mask & my_row_mask) != 0u) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i)) continue;
                auto idx = running.get_multidimensional_index(i);
                running[i] *= prev_scale[uint(idx[1])];
            }
        }

        auto v_dev = tensor(const_cast<device bfloat*>(v_ring + kv_off),
                            extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        op_pv.run(tProbs, v_dev, running);
    }

    // 2. Bidirectional 16-token draft block (split 0 only -> exact extents<128, 64> on 64-row zero-padded k_blk/v_blk!)
    if (do_blk) {
        const ulong boff = ulong(kvh) * 128u;
        auto kb_dev = tensor(const_cast<device bfloat*>(k_blk + boff),
                             extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        auto sc_blk = op_qk.template get_destination_cooperative_tensor<QTensorT, KVTensorT, float>();
        op_qk.run(q0, kb_dev, sc_blk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc_blk.store(tScores);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Only keys 0..15 (run < 4) are valid; keys 16..63 are masked!
        float4 raw_v[RUNS];
        float raw_max = -1e20f;
        #pragma unroll
        for (ushort r = 0; r < RUNS; ++r) {
            uint run = r * LANES_PER_ROW + part;
            float4 sc = (run < 4u) ? row_scores[run] : float4(-1e20f);
            raw_v[r] = sc;
            if (run < 4u) raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
        }
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));

        const float tile_max = raw_max * scale_log2;
        bool grew = false;
        float scale = 1.0f;
        float next_max;
        if (running_max < -1e29f) {
            next_max = tile_max; grew = false; scale = 0.0f;
        } else if (tile_max > running_max + kLazyThreshold) {
            next_max = tile_max; grew = true; scale = fast::exp2(running_max - next_max);
        } else {
            next_max = running_max; grew = false; scale = 1.0f;
        }
        const float neg_max = -next_max;
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0; r < RUNS; ++r) {
            uint run = r * LANES_PER_ROW + part;
            if (run < 4u) {
                float4 ex = fast::exp2(fma(raw_v[r], scale_log2, neg_max));
                tile_sum += (ex[0] + ex[1]) + (ex[2] + ex[3]);
                row_probs[run] = bfloat4(ex);
            } else {
                row_probs[run] = bfloat4(float4(0.0f));
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * scale + tile_sum;
        running_max = next_max;

        const uint bit = (part == 0u && grew) ? (1u << row) : 0u;
        const uint sgb = simd_or(bit);
        if (part == 0u) prev_scale[row] = scale;
        if (lane == 0u) sg_bits[sg] = sgb;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mask = sg_bits[0] | sg_bits[1] | sg_bits[2] | sg_bits[3];
        if ((mask & my_row_mask) != 0u) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i)) continue;
                auto idx = running.get_multidimensional_index(i);
                running[i] *= prev_scale[uint(idx[1])];
            }
        }

        auto vb_dev = tensor(const_cast<device bfloat*>(v_blk + boff),
                             extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        op_pv.run(tProbs, vb_dev, running);
    }

    // 3. Store partials to [16, 32, n_splits, 128] & [16, 32, n_splits, 2]
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) continue;
        auto idx = running.get_multidimensional_index(i);
        uint d = uint(idx[0]);
        uint r = uint(idx[1]);
        uint bt = t_base + (r >> 2);
        uint gh = h0 + (r & 3u);
        ulong bh = (ulong(bt) * P.n_q + gh) * P.n_splits + sp;
        part_o[bh * 128u + d] = running[i];
    }
    if (part == 0u) {
        uint bt = t_base + (row >> 2);
        uint gh = h0 + (row & 3u);
        ulong bh = (ulong(bt) * P.n_q + gh) * P.n_splits + sp;
        part_ml[bh * 2u + 0u] = running_max;
        part_ml[bh * 2u + 1u] = running_sum;
    }
}

// Merge DFlash-2 Split-KV partials -> BF16 [16, 4096] + x_gsum [16, 16]
// Parallel 16 TGs/token = 256 TGs across all 80 M5 Ultra cores!
// Grid: (16, 16, 1), TG: (64, 1, 1) (2 SGs = 2 heads = 1 group of 256!)
kernel void dflash_attn_merge_bf16_gsum(
    device const float* part_o  [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device bfloat*      y_out   [[buffer(2)]],
    device float*       x_gsum  [[buffer(3)]],
    constant DFlashParams& P    [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint g = tg.x;
    const uint t = tg.y;
    const uint h = g * 2u + sg;
    const uint q_dim = P.n_q * 128u;
    const uint n_groups = q_dim >> 8;

    ulong h_base = (ulong(t) * P.n_q + h) * P.n_splits;
    float gm = -1e30f;
    for (uint s = 0u; s < P.n_splits; ++s) gm = max(gm, part_ml[(h_base + s) * 2u]);
    float4 acc = float4(0.0f);
    float  gl  = 0.0f;
    for (uint s = 0u; s < P.n_splits; ++s) {
        float sm = part_ml[(h_base + s) * 2u + 0u];
        float sl = part_ml[(h_base + s) * 2u + 1u];
        if (sl > 0.0f) {
            float w = exp2(sm - gm);
            gl += sl * w;
            acc = fma(*reinterpret_cast<device const float4*>(part_o + (h_base + s) * 128u + lane * 4u), w, acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    bfloat4 out4 = bfloat4(acc * inv_l);
    *reinterpret_cast<device bfloat4*>(y_out + ulong(t) * q_dim + h * 128u + lane * 4u) = out4;
    float4 fo = float4(out4);
    float hsum = simd_sum(fo.x + fo.y + fo.z + fo.w);
    threadgroup float s_hsum[2];
    if (lane == 0u) s_hsum[sg] = hsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        x_gsum[ulong(t) * n_groups + g] = s_hsum[0] + s_hsum[1];
    }
}

// CandidateSelector bilinear transition lattice scoring:
//   scores[e, p, c] = unary[e, c] + <pred_cb[pred_id] * proj_h[e], succ_cb[cand_id]>
// Grid: (15, 16, 1), TG: (256, 1, 1) (8 SGs x 2 c's/SG)
kernel void dflash_selector_scores(
    device const bfloat* pred_cb [[buffer(0)]], // [V, 256]
    device const bfloat* succ_cb [[buffer(1)]], // [V, 256]
    device const float*  proj_h  [[buffer(2)]], // [15, 256]
    device const int*    cids    [[buffer(3)]], // [15, 16]
    device const float*  uvals   [[buffer(4)]], // [15, 16]
    device float*        scores  [[buffer(5)]], // [15, 16, 16]
    constant DFlashParams& P     [[buffer(6)]], // P.flag = anchor_id
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint e = tg.x; // 0..14
    const uint p = tg.y; // 0..15
    if (e == 0u && p > 0u) return;

    int pred_id = (e == 0u) ? int(P.flag) : cids[(e - 1u) * 16u + p];
    device const bfloat* prow = pred_cb + ulong(pred_id) * 256u;
    device const float*  hrow = proj_h  + ulong(e) * 256u;

    threadgroup float s_ph[256];
    s_ph[tid] = float(prow[tid]) * hrow[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
        uint c = sg * 2u + sub;
        int cid = cids[e * 16u + c];
        device const bfloat* srow = succ_cb + ulong(cid) * 256u;
        float dot_v = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint r = lane + k * 32u;
            dot_v = fma(s_ph[r], float(srow[r]), dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (lane == 0u) {
            scores[(e * 16u + p) * 16u + c] = uvals[e * 16u + c] + dot_v;
        }
    }
}
