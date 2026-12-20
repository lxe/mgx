// ============================================================================
// 04_vision.metal: Metal 4.1 NAX 50-layer ViT-G/14 Vision Tower for Muse-Glimmer-1.5
//
// Zero-SMEM device x device BF16 NAX GEMMs (64x64x32) with register-direct fused
// epilogues (bias, bias+residual, bias+exact GELU, exact GELU), fused PatchEmbed +
// 2D bilinear pos_embed + ln_pre + window permutation, zero-SMEM-KV NAX Bidirectional
// FlashAttention (head_dim=96 via 3x32 unrolled NAX tiles, base-2 lazy rescale,
// 2 barriers/64-key tile), and fused reverse_permute + ln_post + channel-major 2x2
// pixel_shuffle — all dispatched in ONE single Metal command buffer!
// ============================================================================

struct VisGemmParams {
    uint M;
    uint N;
    uint K;
    uint epilogue; // 0=plain, 1=+bias, 2=+bias+res, 3=+bias+gelu, 4=gelu(no bias)
};

struct VisPreParams {
    uint  N;
    uint  D;
    float eps;
    uint  pad;
};

struct VisRopeParams {
    uint N;
    uint N_pad;
    uint n_heads;
    uint hd;
};

struct VisAttnTile {
    uint q_start;
    uint seg_start;
    uint seg_end;
    uint pad;
};

struct VisAttnParams {
    uint  N_pad;
    uint  n_heads;
    float scale;
    uint  n_tiles;
};

struct VisShuffleParams {
    uint  grid_h;
    uint  grid_w;
    uint  D;
    float eps;
};

// High-accuracy exact GELU (Abramowitz & Stegun 7.1.26 erf, max |err| < 1.5e-7, single-SFU exp2)
inline float vis_gelu_exact(float x) {
    float z = x * 0.7071067811865475f;
    float ax = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float e = 1.0f - poly * fast::exp2(-1.4426950408889634f * ax * ax);
    float erf_z = (z >= 0.0f) ? e : -e;
    return 0.5f * x * (1.0f + erf_z);
}

// ----------------------------------------------------------------------------
// 1. Zero-SMEM, Zero-Barrier Device x Device BF16 NAX GEMM (64x128, dynamic_extent K,
//    4 SGs, SLC tile-swizzled) with register-direct fused epilogue!
//    Grid: (N / 128, (M + 63) / 64, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_bf16_gemm_nax_64x64(
    device const bfloat* A    [[buffer(0)]], // [M_pad, K]
    device const bfloat* B    [[buffer(1)]], // [N, K]
    device const float*  bias [[buffer(2)]], // [N] (optional, dummy when epilogue 0/4)
    device const bfloat* res  [[buffer(3)]], // [M_pad, N] (optional, dummy unless epilogue 2)
    device bfloat*       Y    [[buffer(4)]], // [M_pad, N]
    constant VisGemmParams& P [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]]
) {
    // 2D SLC tile swizzling: group 8 N-tiles across M so weights B stay hot in SLC!
    constexpr uint GROUP_N = 8u;
    const uint tiles_n = ntg.x;
    const uint tiles_m = ntg.y;
    const uint linear = tgid.y * tiles_n + tgid.x;
    const uint grp_tiles = tiles_m * GROUP_N;
    const uint grp_id = linear / grp_tiles;
    const uint first_n = grp_id * GROUP_N;
    const uint grp_w = min(GROUP_N, tiles_n - first_n);
    const uint rem = linear - grp_id * grp_tiles;
    const uint tile_m = rem / grp_w;
    const uint tile_n = first_n + (rem % grp_w);

    const uint n0 = tile_n << 7; // * 128
    const uint m0 = tile_m << 7; // * 128
    if (n0 >= P.N || m0 >= P.M) return;

    const uint K = P.K;
    const uint N = P.N;
    const int iK = int(K);

    constexpr auto desc = matmul2d_descriptor(
        128, 128, dynamic_extent, false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;

    using AT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using BT = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    auto ta = AT(const_cast<device bfloat*>(A + ulong(m0) * K), dextents<int, 2>{iK, 128}, array<int, 2>{1, iK});
    auto tb = BT(const_cast<device bfloat*>(B + ulong(n0) * K), dextents<int, 2>{iK, 128}, array<int, 2>{1, iK});
    auto c_acc = op.template get_destination_cooperative_tensor<AT, BT, float>();
    op.run(ta, tb, c_acc);

    const uint epi = P.epilogue;
    #pragma unroll
    for (ushort i = 0; i < c_acc.get_capacity(); ++i) {
        if (!c_acc.is_valid_element(i)) continue;
        auto idx = c_acc.get_multidimensional_index(i);
        uint n = n0 + uint(idx[0]);
        uint m = m0 + uint(idx[1]);
        if (m < P.M && n < N) {
            float v = c_acc[i];
            if (epi == 1u) {
                v += bias[n];
            } else if (epi == 2u) {
                v += bias[n] + float(res[ulong(m) * N + n]);
            } else if (epi == 3u) {
                v = vis_gelu_exact(v + bias[n]);
            } else if (epi == 4u) {
                v = vis_gelu_exact(v);
            }
            Y[ulong(m) * N + n] = bfloat(v);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused 2D Bilinear PosEmbed + LayerNorm(ln_pre) + Window Permutation!
//    Reads patch_out[window_index[i]], adds 4-tap bilinear pos_embed[window_index[i]],
//    applies ln_pre, writes directly into window-ordered x_out[i].
//    Grid: (N, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_add_pos_ln_pre_window_perm(
    device const bfloat* patch_out  [[buffer(0)]], // [N_pad, D]
    device const bfloat* pos_table  [[buffer(1)]], // [1024, D]
    device const int*    interp_idx [[buffer(2)]], // [N, 4]
    device const float*  interp_wt  [[buffer(3)]], // [N, 4]
    device const int*    win_idx    [[buffer(4)]], // [N]
    device const float*  ln_w       [[buffer(5)]], // [D]
    device const float*  ln_b       [[buffer(6)]], // [D]
    device bfloat*       x_out      [[buffer(7)]], // [N_pad, D]
    constant VisPreParams& P        [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint dst_row = tgid;
    if (dst_row >= P.N) return;
    const uint D = P.D; // 1536
    const uint src_row = uint(win_idx[dst_row]);

    const uint i0 = uint(interp_idx[src_row * 4u + 0u]);
    const uint i1 = uint(interp_idx[src_row * 4u + 1u]);
    const uint i2 = uint(interp_idx[src_row * 4u + 2u]);
    const uint i3 = uint(interp_idx[src_row * 4u + 3u]);
    const float w0 = interp_wt[src_row * 4u + 0u];
    const float w1 = interp_wt[src_row * 4u + 1u];
    const float w2 = interp_wt[src_row * 4u + 2u];
    const float w3 = interp_wt[src_row * 4u + 3u];

    device const bfloat* p_in = patch_out + ulong(src_row) * D;
    device const bfloat* t0 = pos_table + ulong(i0) * D;
    device const bfloat* t1 = pos_table + ulong(i1) * D;
    device const bfloat* t2 = pos_table + ulong(i2) * D;
    device const bfloat* t3 = pos_table + ulong(i3) * D;

    // 1536 / 256 = 6 elements per thread — hold in registers!
    float vals[6];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 6u; ++k) {
        uint d = tid + k * 256u;
        float pos_v = w0 * float(t0[d]) + w1 * float(t1[d]) + w2 * float(t2[d]) + w3 * float(t3[d]);
        // Match PyTorch: embeddings + pos_embeds.to(bf16) -> bf16 before ln_pre
        float v = float(bfloat(float(p_in[d]) + float(bfloat(pos_v))));
        vals[k] = v;
        sum += v;
    }
    sum = simd_sum(sum);
    threadgroup float smem_m[8];
    threadgroup float smem_v[8];
    if (lane == 0u) smem_m[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = simd_sum((lane < 8u) ? smem_m[lane] : 0.0f) / float(D);

    float var_sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 6u; ++k) {
        float diff = vals[k] - mean;
        var_sum += diff * diff;
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0u) smem_v[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum((lane < 8u) ? smem_v[lane] : 0.0f) / float(D) + P.eps);

    device bfloat* y = x_out + ulong(dst_row) * D;
    #pragma unroll
    for (uint k = 0u; k < 6u; ++k) {
        uint d = tid + k * 256u;
        y[d] = bfloat((vals[k] - mean) * inv * ln_w[d] + ln_b[d]);
    }
}

// ----------------------------------------------------------------------------
// 3. Vectorized bfloat4/float4 Register-Resident LayerNorm (D = 1536, 128 threads = 4 SGs)
//    Grid: (N, 1, 1), TG: (128, 1, 1) — 3 x bfloat4 = 12 elems/thread, 100% coalesced!
// ----------------------------------------------------------------------------
kernel void vis_layernorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const float*  w [[buffer(1)]],
    device const float*  b [[buffer(2)]],
    device bfloat*       y [[buffer(3)]],
    constant VisPreParams& P [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (tgid >= P.N) return;
    const uint D = P.D; // 1536
    device const bfloat4* xrow = reinterpret_cast<device const bfloat4*>(x + ulong(tgid) * D);
    device bfloat4*       yrow = reinterpret_cast<device bfloat4*>(y + ulong(tgid) * D);
    device const float4*  w4   = reinterpret_cast<device const float4*>(w);
    device const float4*  b4   = reinterpret_cast<device const float4*>(b);

    float4 vals[3];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
        uint idx = tid + k * 128u;
        float4 v = float4(xrow[idx]);
        vals[k] = v;
        sum += (v[0] + v[1]) + (v[2] + v[3]);
    }
    sum = simd_sum(sum);
    threadgroup float smem_m[4];
    threadgroup float smem_v[4];
    if (lane == 0u) smem_m[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = simd_sum((lane < 4u) ? smem_m[lane] : 0.0f) / float(D);

    float var_sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
        float4 diff = vals[k] - mean;
        var_sum += dot(diff, diff);
    }
    var_sum = simd_sum(var_sum);
    if (lane == 0u) smem_v[sg] = var_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum((lane < 4u) ? smem_v[lane] : 0.0f) / float(D) + P.eps);

    #pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
        uint idx = tid + k * 128u;
        yrow[idx] = bfloat4(fma((vals[k] - mean) * inv, w4[idx], b4[idx]));
    }
}

// ----------------------------------------------------------------------------
// 4. Vectorized bfloat4/float4 Fused QKV Split + 2D Axial RoPE + Head-Major Transpose
//    Input: qkv[N, 4608], cos_sin[N, 192] (FP32, shared across all 16 heads in L1!)
//    Output: Q, K, V [16, N_pad, 96] BF16 (padded rows >= N zeroed!)
//    Grid: (N_pad, 1, 1), TG: (192, 1, 1) — 6 full SGs, 0 wasted lanes, 100% coalesced!
// ----------------------------------------------------------------------------
kernel void vis_qkv_rope_transpose(
    device const bfloat* qkv     [[buffer(0)]], // [N_pad, 4608]
    device const float*  cos_sin [[buffer(1)]], // [N, 192] (cos[96], sin[96])
    device bfloat*       Q_out   [[buffer(2)]], // [16, N_pad, 96]
    device bfloat*       K_out   [[buffer(3)]], // [16, N_pad, 96]
    device bfloat*       V_out   [[buffer(4)]], // [16, N_pad, 96]
    constant VisRopeParams& P    [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint t = tgid;
    const uint h = tid / 12u;        // 0..15
    const uint d4 = tid - h * 12u;   // 0..11 (in bfloat4 units; +12 = +48 elems)
    const ulong dst4 = (ulong(h) * P.N_pad + t) * 24u + d4;

    device bfloat4* Q4 = reinterpret_cast<device bfloat4*>(Q_out);
    device bfloat4* K4 = reinterpret_cast<device bfloat4*>(K_out);
    device bfloat4* V4 = reinterpret_cast<device bfloat4*>(V_out);

    if (t >= P.N) {
        const bfloat4 z = bfloat4(float4(0.0f));
        Q4[dst4] = z; Q4[dst4 + 12u] = z;
        K4[dst4] = z; K4[dst4 + 12u] = z;
        V4[dst4] = z; V4[dst4 + 12u] = z;
        return;
    }

    device const bfloat4* row4 = reinterpret_cast<device const bfloat4*>(qkv + ulong(t) * 4608u);
    const uint h_off4 = h * 24u + d4;
    float4 q1 = float4(row4[h_off4]);
    float4 q2 = float4(row4[h_off4 + 12u]);
    float4 k1 = float4(row4[384u + h_off4]);
    float4 k2 = float4(row4[384u + h_off4 + 12u]);
    bfloat4 v1 = row4[768u + h_off4];
    bfloat4 v2 = row4[768u + h_off4 + 12u];

    device const float4* cs4 = reinterpret_cast<device const float4*>(cos_sin + ulong(t) * 192u);
    float4 c1 = cs4[d4];
    float4 c2 = cs4[d4 + 12u];
    float4 s1 = cs4[24u + d4];
    float4 s2 = cs4[24u + d4 + 12u];

    Q4[dst4]       = bfloat4(q1 * c1 - q2 * s1);
    Q4[dst4 + 12u] = bfloat4(q2 * c2 + q1 * s2);
    K4[dst4]       = bfloat4(k1 * c1 - k2 * s1);
    K4[dst4 + 12u] = bfloat4(k2 * c2 + k1 * s2);
    V4[dst4]       = v1;
    V4[dst4 + 12u] = v2;
}

// ----------------------------------------------------------------------------
// 5. Zero-SMEM-KV Metal 4.1 NAX Bidirectional FlashAttention (head_dim = 96)
//    - M_TILE = 64, N_TILE = 64, 8 SGs (256 threads), 24.6 KB SMEM, 2 barriers/tile
//    - Single-call native K=96 QK^T and N=96 PV NAX matmul2d
//    - Base-2 lazy softmax rescale (kLazyThreshold = 8.0f), finite -1e20f mask
//    - Handles BOTH window_attention & full_attention via precomputed VisAttnTile[]
//    - Fuses transpose directly into attn_out[N_pad, 1536]!
//    Grid: (n_tiles, 16, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_attn_nax_hd96(
    device const bfloat*      Q        [[buffer(0)]], // [16, N_pad, 96]
    device const bfloat*      K        [[buffer(1)]], // [16, N_pad, 96]
    device const bfloat*      V        [[buffer(2)]], // [16, N_pad, 96]
    device const VisAttnTile* tiles    [[buffer(3)]], // [n_tiles]
    device bfloat*            attn_out [[buffer(4)]], // [N_pad, 1536]
    constant VisAttnParams&   P        [[buffer(5)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint M_TILE = 64u;
    constexpr uint N_TILE = 64u;
    constexpr uint LANES_PER_ROW = 4u; // 256 threads / 64 rows
    constexpr uint RUNS = 4u;          // 64 cols / (4 lanes * 4 floats)
    constexpr float kLazyThreshold = 8.0f;

    const VisAttnTile tile = tiles[tgid.x];
    const uint h = tgid.y;
    const uint q0 = tile.q_start;
    const uint seg_start = tile.seg_start;
    const uint seg_end = tile.seg_end;
    const uint live_rows = min(M_TILE, seg_end - q0);

    threadgroup float  scores_s[M_TILE * N_TILE]; // 16 KB
    threadgroup bfloat probs_s[M_TILE * N_TILE];  //  8 KB
    threadgroup float  prev_scale[M_TILE];
    threadgroup float  row_inv_l[M_TILE];
    threadgroup uint   sg_bits_lo[8];
    threadgroup uint   sg_bits_hi[8];

    const uint row  = tid >> 2; // 0..63
    const uint part = tid & 3u; // 0..3

    constexpr auto desc_qk = matmul2d_descriptor(
        int(M_TILE), int(N_TILE), 96, false, true, false);
    constexpr auto desc_pv = matmul2d_descriptor(
        int(M_TILE), 96, int(N_TILE), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    using QT     = tensor<device bfloat, extents<int, 96, int(M_TILE)>, tensor_inline>;
    using KT     = tensor<device bfloat, extents<int, 96, int(N_TILE)>, tensor_inline>;
    using ProbsT = tensor<threadgroup bfloat, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>;
    using VT     = tensor<device bfloat, extents<int, 96, int(N_TILE)>, tensor_inline>;

    auto tScores = tensor<threadgroup float, extents<int, int(N_TILE), int(M_TILE)>, tensor_inline>(
        scores_s, extents<int, int(N_TILE), int(M_TILE)>());
    auto tProbs  = ProbsT(probs_s, extents<int, int(N_TILE), int(M_TILE)>());

    device const bfloat* head_q = Q + ulong(h) * P.N_pad * 96u + ulong(q0) * 96u;
    device const bfloat* head_k = K + ulong(h) * P.N_pad * 96u;
    device const bfloat* head_v = V + ulong(h) * P.N_pad * 96u;

    auto q_t = QT(const_cast<device bfloat*>(head_q), extents<int, 96, int(M_TILE)>(), array<int, 2>{1, 96});

    auto o_ct = op_pv.template get_destination_cooperative_tensor<ProbsT, VT, float>();
    uint my_mask_lo = 0u;
    uint my_mask_hi = 0u;
    #pragma unroll
    for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
        if (o_ct.is_valid_element(i)) {
            o_ct[i] = 0.0f;
            auto idx = o_ct.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            if (r < 32u) my_mask_lo |= (1u << r);
            else         my_mask_hi |= (1u << (r - 32u));
        }
    }

    float running_max = -1e30f;
    float running_sum = 0.0f;
    const float scale_log2 = P.scale * 1.4426950408889634f;

    threadgroup const float4* row_scores = reinterpret_cast<threadgroup const float4*>(scores_s + row * N_TILE);
    threadgroup bfloat4*      row_probs  = reinterpret_cast<threadgroup bfloat4*>(probs_s + row * N_TILE);

    for (uint k0 = seg_start; k0 < seg_end; k0 += N_TILE) {
        device const bfloat* k_ptr = head_k + ulong(k0) * 96u;
        auto k_t = KT(const_cast<device bfloat*>(k_ptr), extents<int, 96, int(N_TILE)>(), array<int, 2>{1, 96});
        auto sc_ct = op_qk.template get_destination_cooperative_tensor<QT, KT, float>();
        op_qk.run(q_t, k_t, sc_ct);
        sc_ct.store(tScores);
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #1

        const bool is_whole = (k0 + N_TILE <= seg_end) && (row < live_rows);
        float4 raw_v[RUNS];
        float raw_max = -1e20f;
        if (is_whole) {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                float4 sc = row_scores[r * LANES_PER_ROW + part];
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        } else if (row < live_rows) {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                const uint col_base = (r * LANES_PER_ROW + part) << 2;
                float4 sc = row_scores[r * LANES_PER_ROW + part];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (k0 + col_base + j >= seg_end) sc[j] = -1e20f;
                }
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        }
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));

        bool grew = false;
        float scale = 1.0f;
        if (row < live_rows && raw_max > -1e19f) {
            const float tile_max = raw_max * scale_log2;
            float next_max;
            if (running_max < -1e25f) {
                next_max = tile_max;
                grew = false;
                scale = 1.0f;
            } else if (tile_max > running_max + kLazyThreshold) {
                next_max = tile_max;
                grew = true;
                scale = fast::exp2(running_max - next_max);
            } else {
                next_max = running_max;
                grew = false;
                scale = 1.0f;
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
            for (ushort r = 0; r < RUNS; ++r) {
                row_probs[r * LANES_PER_ROW + part] = bfloat4(float4(0.0f));
            }
        }

        const uint bit_lo = (part == 0u && grew && row < 32u)  ? (1u << row) : 0u;
        const uint bit_hi = (part == 0u && grew && row >= 32u) ? (1u << (row - 32u)) : 0u;
        const uint sgb_lo = simd_or(bit_lo);
        const uint sgb_hi = simd_or(bit_hi);
        if (part == 0u) prev_scale[row] = scale;
        if (lane == 0u) { sg_bits_lo[sg] = sgb_lo; sg_bits_hi[sg] = sgb_hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #2

        const uint mask_lo = (sg_bits_lo[0] | sg_bits_lo[1]) | (sg_bits_lo[2] | sg_bits_lo[3]) |
                             (sg_bits_lo[4] | sg_bits_lo[5]) | (sg_bits_lo[6] | sg_bits_lo[7]);
        const uint mask_hi = (sg_bits_hi[0] | sg_bits_hi[1]) | (sg_bits_hi[2] | sg_bits_hi[3]) |
                             (sg_bits_hi[4] | sg_bits_hi[5]) | (sg_bits_hi[6] | sg_bits_hi[7]);
        if (((mask_lo & my_mask_lo) | (mask_hi & my_mask_hi)) != 0u) {
            #pragma unroll
            for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
                if (!o_ct.is_valid_element(i)) continue;
                auto idx = o_ct.get_multidimensional_index(i);
                o_ct[i] *= prev_scale[uint(idx[1])];
            }
        }

        device const bfloat* v_ptr = head_v + ulong(k0) * 96u;
        auto v_t = VT(const_cast<device bfloat*>(v_ptr), extents<int, 96, int(N_TILE)>(), array<int, 2>{1, 96});
        op_pv.run(tProbs, v_t, o_ct);
    }

    // Final normalization + fused transpose directly into attn_out[q_pos, h*96 + d]
    if (part == 0u && row < live_rows) {
        row_inv_l[row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (ushort i = 0; i < o_ct.get_capacity(); ++i) {
        if (!o_ct.is_valid_element(i)) continue;
        auto idx = o_ct.get_multidimensional_index(i);
        uint d = uint(idx[0]);
        uint r = uint(idx[1]);
        if (r < live_rows) {
            attn_out[ulong(q0 + r) * 1536u + ulong(h) * 96u + d] = bfloat(o_ct[i] * row_inv_l[r]);
        }
    }
}

// ----------------------------------------------------------------------------
// 6. Fused Reverse Window Permute + ln_post + Channel-Major 2x2 pixel_shuffle
//    Writes directly into [N_tok, 6144] where out[tok, c * 4 + p] = ln_post(x[win_pos(p), c])!
//    Grid: (N_tok, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void vis_reverse_ln_post_shuffle(
    device const bfloat* x       [[buffer(0)]], // [N_pad, 1536] (window-ordered)
    device const int*    rev_idx [[buffer(1)]], // [N] (raster -> window_pos)
    device const float*  ln_w    [[buffer(2)]], // [1536]
    device const float*  ln_b    [[buffer(3)]], // [1536]
    device bfloat*       y_out   [[buffer(4)]], // [N_tok_pad, 6144]
    constant VisShuffleParams& P [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint mw = P.grid_w >> 1;
    const uint mh = P.grid_h >> 1;
    const uint n_tok = mh * mw;
    if (tgid >= n_tok) return;

    const uint bh = tgid / mw;
    const uint bw = tgid % mw;
    const uint D = P.D; // 1536
    device bfloat* out_row = y_out + ulong(tgid) * (D * 4u);

    threadgroup float smem_m[8];
    threadgroup float smem_v[8];
    for (uint p = 0u; p < 4u; ++p) {
        uint r_h = (bh << 1) + (p >> 1);
        uint r_w = (bw << 1) + (p & 1u);
        uint raster = r_h * P.grid_w + r_w;
        uint win_pos = uint(rev_idx[raster]);
        device const bfloat* xrow = x + ulong(win_pos) * D;

        float vals[6];
        float sum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 6u; ++k) {
            uint d = tid + k * 256u;
            float v = float(xrow[d]);
            vals[k] = v;
            sum += v;
        }
        sum = simd_sum(sum);
        if (lane == 0u) smem_m[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = simd_sum((lane < 8u) ? smem_m[lane] : 0.0f) / float(D);

        float var_sum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 6u; ++k) {
            float diff = vals[k] - mean;
            var_sum += diff * diff;
        }
        var_sum = simd_sum(var_sum);
        if (lane == 0u) smem_v[sg] = var_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt(simd_sum((lane < 8u) ? smem_v[lane] : 0.0f) / float(D) + P.eps);

        #pragma unroll
        for (uint k = 0u; k < 6u; ++k) {
            uint d = tid + k * 256u;
            out_row[d * 4u + p] = bfloat((vals[k] - mean) * inv * ln_w[d] + ln_b[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
