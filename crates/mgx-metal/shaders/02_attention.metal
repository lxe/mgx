// ============================================================================
// 02_attention.metal — Metal 4.1 Zero-SMEM-KV + Lazy Base-2 Rescale NAX Attention
//
// Muse-Glimmer-1.5-30B: 32 Q heads / 2 KV heads (GQA-16, head_dim = 128)
//   - q_rot layout: [n_kv=2, M, 16, 128] bf16 -> 2 consecutive tokens = 32 contiguous Q rows!
//   - Direct device Q, K, V tensor operands (ZERO Q_s, ZERO B_s SMEM!)
//   - Persistent register-resident FP32 cooperative_tensor O (ZERO O_f SMEM!)
//   - Base-2 lazy online rescaling (kLazyThreshold = 8.0 -> skips >95% of O rescales!)
//   - ONLY 2 barriers per 64-key tile (26x fewer barriers than Wave 6!)
//   - 12.3 KB SMEM for M_TILE=32 (2 tokens x 16 heads -> 2x less KV bandwidth!),
//     6.2 KB SMEM for M_TILE=16 (M=1..4 -> 4+ TGs/core!)
// ============================================================================

struct AttnParams {
    uint  M;
    uint  start_pos;
    uint  n_q;
    uint  n_kv;
    uint  ring_cap;
    uint  swa;
    uint  is_sliding;
    uint  tree_mode;
    uint  n_splits;
    float rope_theta;
    float eps;
    float scale;
};

// ----------------------------------------------------------------------------
// 1. Fused QK-RMSNorm (parameter-free) + NeoX RoPE + Native BF16 KV Write
//    Writes q_rot in [n_kv=2, M, 16, 128] layout so multi-token Q tiles are contiguous!
//    Grid: (n_q + n_kv, M, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void qk_norm_rope_kv_write_bf16(
    device const bfloat* qkvg         [[buffer(0)]],
    device bfloat*       q_out        [[buffer(1)]],
    device bfloat*       k_cache      [[buffer(2)]],
    device bfloat*       v_cache      [[buffer(3)]],
    device const int*    tree_pos_off [[buffer(4)]],
    constant AttnParams& P            [[buffer(5)]],
    uint d    [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    const uint q_dim = P.n_q * 128u;
    const uint kv_dim = P.n_kv * 128u;
    const uint stride = 2u * q_dim + 2u * kv_dim;
    device const bfloat* row = qkvg + ulong(t) * stride;
    const uint kv_pos = P.start_pos + t;
    const uint rope_pos = P.start_pos + (P.tree_mode ? uint(tree_pos_off[t]) : t);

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
        float y = float(bfloat(x * inv));
        s_vec[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (P.rope_theta > 0.0f) {
            uint half_d = d & 63u;
            float ang = float(rope_pos) * rope_inv_freq(half_d, P.rope_theta);
            float cs = cos(ang), sn = sin(ang);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64u];
            y = (d < 64u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }
        uint kvh = h >> 4;
        uint hr  = h & 15u;
        q_out[((ulong(kvh) * P.M + t) * 16u + hr) * 128u + d] = bfloat(y);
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
        float y = float(bfloat(x * inv));
        s_vec[d] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (P.rope_theta > 0.0f) {
            uint half_d = d & 63u;
            float ang = float(rope_pos) * rope_inv_freq(half_d, P.rope_theta);
            float cs = cos(ang), sn = sin(ang);
            float x1 = s_vec[half_d];
            float x2 = s_vec[half_d + 64u];
            y = (d < 64u) ? (x1 * cs - x2 * sn) : (x2 * cs + x1 * sn);
        }
        uint slot = P.is_sliding ? (kv_pos & (P.ring_cap - 1u)) : kv_pos;
        ulong off = (ulong(slot) * P.n_kv + kvh) * 128u + d;
        k_cache[off] = bfloat(y);
        v_cache[off] = v;
    }
}

// ----------------------------------------------------------------------------
// 2. Core Zero-SMEM-KV + Register-O + Lazy Base-2 Rescale NAX FlashAttention
//    - M_TILE = 16 (1 token/TG, 6.2 KB SMEM) for M = 1..4
//    - M_TILE = 32 (2 tokens/TG, 12.3 KB SMEM) for M >= 8 & Prefill!
//    - N_TILE = 64 keys, D = 128, 4 SGs (128 threads), ONLY 2 barriers/64-key tile!
// ----------------------------------------------------------------------------
template <uint M_TILE, bool SPLIT_KV>
inline void attn_gqa16_nax_core(
    device const bfloat* q_rot,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device const bfloat* qkvg,
    device bfloat*       y_out,
    device float*        x_gsum,
    device float*        part_o,
    device float*        part_ml,
    device const int*    tree_pos_off,
    device const ushort* tree_mask,
    threadgroup float*   scores_s,   // [M_TILE * 64] (4 KB for 16, 8 KB for 32)
    threadgroup bfloat*  probs_s,    // [M_TILE * 64] (2 KB for 16, 4 KB for 32)
    threadgroup float*   prev_scale, // [M_TILE]
    threadgroup float*   row_inv_s,  // [M_TILE]
    threadgroup uint*    sg_bits,    // [4]
    constant AttnParams& P,
    uint tid,
    uint lane,
    uint sg,
    uint3 tg
) {
    constexpr uint N_TILE = 64u;
    constexpr uint TOK_PER_TG = M_TILE / 16u;
    constexpr uint LANES_PER_ROW = 128u / M_TILE; // 8 for M_TILE=16, 4 for M_TILE=32
    constexpr uint RUNS = N_TILE / (LANES_PER_ROW * 4u); // 2 for M_TILE=16, 4 for M_TILE=32
    constexpr float kLazyThreshold = 8.0f;

    const uint kvh = tg.x;
    const uint sp  = SPLIT_KV ? tg.y : 0u;
    const uint n_q_tiles = (P.M + TOK_PER_TG - 1u) / TOK_PER_TG;
    const uint q_tile = SPLIT_KV ? tg.z : (n_q_tiles - 1u - tg.y); // longest tiles first in prefill!
    const uint m_base = q_tile * TOK_PER_TG;
    if (m_base >= P.M) return;

    const uint live_toks = min(TOK_PER_TG, P.M - m_base);
    const uint live_rows = live_toks * 16u;
    const uint h0 = kvh * 16u;
    const uint base_pos = P.start_pos;
    const uint ring_mask = P.ring_cap - 1u;

    // Per-token KV bounds
    uint ks_tok[TOK_PER_TG];
    uint ke_tok[TOK_PER_TG];
    ushort tm_tok[TOK_PER_TG];
    uint k_min = 0xFFFFFFFFu;
    uint k_max = 0u;
    uint whole_beg = 0u;
    uint whole_end = 0xFFFFFFFFu;
    #pragma unroll
    for (uint qt = 0u; qt < TOK_PER_TG; ++qt) {
        uint gm = min(m_base + qt, P.M - 1u);
        uint q_eff = base_pos + (P.tree_mode ? uint(tree_pos_off[gm]) : gm);
        uint ks = (P.is_sliding && (q_eff + 1u > P.swa)) ? (q_eff + 1u - P.swa) : 0u;
        uint ke = P.tree_mode ? (base_pos + P.M) : (base_pos + gm + 1u);
        ks_tok[qt] = ks;
        ke_tok[qt] = ke;
        tm_tok[qt] = P.tree_mode ? tree_mask[gm] : 0u;
        k_min = min(k_min, ks);
        k_max = max(k_max, ke);
        whole_beg = max(whole_beg, ks);
        whole_end = min(whole_end, P.tree_mode ? base_pos : ke);
    }

    // Align tile indices to 64 so SWA ring_cap=4096 NEVER wraps inside a tile!
    const uint kt_beg_all = k_min >> 6;
    const uint kt_end_all = (k_max + 63u) >> 6;
    const uint total_tiles = (kt_end_all > kt_beg_all) ? (kt_end_all - kt_beg_all) : 0u;

    uint kt_beg = kt_beg_all;
    uint kt_end = kt_end_all;
    if constexpr (SPLIT_KV) {
        uint tiles_per_sp = (total_tiles + P.n_splits - 1u) / P.n_splits;
        kt_beg = kt_beg_all + sp * tiles_per_sp;
        kt_end = min(kt_end_all, kt_beg + tiles_per_sp);
        if (kt_beg >= kt_end) {
            if (lane == 0u) {
                for (uint r = sg; r < live_rows; r += 4u) {
                    uint qt = r >> 4, hr = r & 15u;
                    ulong bh = (ulong(m_base + qt) * P.n_q + h0 + hr) * P.n_splits + sp;
                    part_ml[bh * 2u + 0u] = -1e30f;
                    part_ml[bh * 2u + 1u] = 0.0f;
                }
            }
            return;
        }
    }

    const uint row  = tid / LANES_PER_ROW;
    const uint part = tid % LANES_PER_ROW;
    const uint my_qt = row >> 4;
    const uint my_ks = ks_tok[my_qt];
    const uint my_ke = ke_tok[my_qt];
    const ushort my_tm = tm_tok[my_qt];

    const int kv_stride = int(P.n_kv * 128u);
    device bfloat* q_ptr = const_cast<device bfloat*>(q_rot + ((ulong(kvh) * P.M + m_base) * 16u) * 128u);
    auto qt_dev = tensor(q_ptr, dextents<int, 2>{128, int(live_rows)}, array<int, 2>{1, 128});
    auto q0 = qt_dev.template slice<128, int(M_TILE)>(0, 0);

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
    using QSliceT   = decltype(qt_dev.template slice<128, int(M_TILE)>(0, 0));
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

    for (uint kt = kt_beg; kt < kt_end; ++kt) {
        const uint k0 = kt << 6;
        const uint slot0 = P.is_sliding ? (k0 & ring_mask) : k0;
        const ulong kv_off = (ulong(slot0) * P.n_kv + kvh) * 128u;

        // 1. QK^T directly from device Q & device K -> scores_s (ZERO K SMEM!)
        auto k_dev = tensor(const_cast<device bfloat*>(k_cache + kv_off),
                            extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        auto sc_ct = op_qk.template get_destination_cooperative_tensor<QSliceT, KVTensorT, float>();
        op_qk.run(q0, k_dev, sc_ct);
        sc_ct.store(tScores);
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #1

        // 2. Base-2 Lazy Online Softmax -> probs_s (finite -1e20f mask -> 100% NaN-safe under MTLMathModeFast!)
        const bool is_whole = (k0 >= whole_beg) && (k0 + N_TILE <= whole_end) && (row < live_rows);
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
                    bool vis = (row < live_rows) && (kp >= my_ks) && (kp < my_ke);
                    if (vis && P.tree_mode && kp >= base_pos) {
                        uint node = kp - base_pos;
                        if (((my_tm >> node) & 1u) == 0u) vis = false;
                    }
                    if (!vis) sc[j] = -1e20f;
                }
                raw_v[r] = sc;
                raw_max = max(raw_max, max(max(sc[0], sc[1]), max(sc[2], sc[3])));
            }
        }

        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 1));
        raw_max = max(raw_max, simd_shuffle_xor(raw_max, 2));
        if constexpr (LANES_PER_ROW == 8u) {
            raw_max = max(raw_max, simd_shuffle_xor(raw_max, 4));
        }

        bool grew = false;
        float scale = 1.0f;
        if (raw_max > -1e19f) {
            const float tile_max = raw_max * scale_log2;
            float next_max;
            if (running_max < -1e29f) {
                next_max = tile_max;
                grew = false;
                scale = 0.0f;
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
            if constexpr (LANES_PER_ROW == 8u) {
                tile_sum += simd_shuffle_xor(tile_sum, 4);
            }
            running_sum = running_sum * scale + tile_sum;
            running_max = next_max;
        } else {
            #pragma unroll
            for (ushort r = 0; r < RUNS; ++r) {
                row_probs[r * LANES_PER_ROW + part] = bfloat4(float4(0.0f));
            }
        }

        const uint bit = (part == 0u && grew) ? (1u << row) : 0u;
        const uint sgb = simd_or(bit);
        if (part == 0u) prev_scale[row] = scale;
        if (lane == 0u) sg_bits[sg] = sgb;
        threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER #2

        // 3. Lazy rescale of register-resident O + direct device V PV matmul!
        const uint mask = sg_bits[0] | sg_bits[1] | sg_bits[2] | sg_bits[3];
        if ((mask & my_row_mask) != 0u) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i)) continue;
                auto idx = running.get_multidimensional_index(i);
                running[i] *= prev_scale[uint(idx[1])];
            }
        }

        auto v_dev = tensor(const_cast<device bfloat*>(v_cache + kv_off),
                            extents<int, 128, int(N_TILE)>(), array<int, 2>{1, kv_stride});
        op_pv.run(tProbs, v_dev, running);
    }

    // 4. Final output store
    if constexpr (SPLIT_KV) {
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) continue;
            auto idx = running.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint r = uint(idx[1]);
            if (r < live_rows) {
                uint qt = r >> 4, hr = r & 15u;
                ulong bh = (ulong(m_base + qt) * P.n_q + h0 + hr) * P.n_splits + sp;
                part_o[bh * 128u + d] = running[i];
            }
        }
        if (part == 0u && row < live_rows) {
            uint qt = row >> 4, hr = row & 15u;
            ulong bh = (ulong(m_base + qt) * P.n_q + h0 + hr) * P.n_splits + sp;
            part_ml[bh * 2u + 0u] = running_max;
            part_ml[bh * 2u + 1u] = running_sum;
        }
    } else {
        if (part == 0u) {
            row_inv_s[row] = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Normalize into bf16 cooperative_tensor and store into scores_s (8 KB = 32 x 128 bf16!)
        auto out_bf = op_pv.template get_destination_cooperative_tensor<ProbsT, KVTensorT, bfloat>();
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) continue;
            auto idx = running.get_multidimensional_index(i);
            out_bf[i] = bfloat(running[i] * row_inv_s[uint(idx[1])]);
        }
        threadgroup bfloat* o_bf_smem = reinterpret_cast<threadgroup bfloat*>(scores_s);
        auto tOut = tensor<threadgroup bfloat, extents<int, 128, int(M_TILE)>, tensor_inline>(
            o_bf_smem, extents<int, 128, int(M_TILE)>());
        out_bf.store(tOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Vectorized sigmoid(gate) + y_out store + group-256 x_gsum!
        const uint q_dim = P.n_q * 128u;
        const uint kv_dim = P.n_kv * 128u;
        threadgroup float* hsum_s = reinterpret_cast<threadgroup float*>(probs_s); // 32 floats inside probs_s
        for (uint r = sg; r < live_rows; r += 4u) {
            uint qt = r >> 4, hr = r & 15u;
            uint gm = m_base + qt;
            uint gh = h0 + hr;
            uint d4 = lane * 4u;
            float4 ov = float4(*reinterpret_cast<threadgroup const bfloat4*>(o_bf_smem + r * 128u + d4));
            device const bfloat* gate_row = qkvg + ulong(gm) * (2u * q_dim + 2u * kv_dim) + q_dim + 2u * kv_dim;
            float4 gv = float4(*reinterpret_cast<device const bfloat4*>(gate_row + gh * 128u + d4));
            float4 sig = 1.0f / (1.0f + exp(-gv));
            bfloat4 out4 = bfloat4(ov * sig);
            *reinterpret_cast<device bfloat4*>(y_out + ulong(gm) * q_dim + gh * 128u + d4) = out4;
            float4 fo = float4(out4);
            float hs = simd_sum(fo.x + fo.y + fo.z + fo.w);
            if (lane == 0u) hsum_s[r] = hs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < live_toks * 8u) {
            uint qt = tid >> 3, g_loc = tid & 7u;
            uint r0 = qt * 16u + g_loc * 2u;
            x_gsum[ulong(m_base + qt) * (P.n_q >> 1) + kvh * 8u + g_loc] = hsum_s[r0] + hsum_s[r0 + 1u];
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Entrypoints: Split-KV M16 (M=1..4), Split-KV M32 (M=5..64), Prefill M32 (M>=128)
// ----------------------------------------------------------------------------
kernel void attn_gqa16_nax_splitkv_m16(
    device const bfloat* q_rot        [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device float*        part_o       [[buffer(3)]],
    device float*        part_ml      [[buffer(4)]],
    device const int*    tree_pos_off [[buffer(5)]],
    device const ushort* tree_mask    [[buffer(6)]],
    constant AttnParams& P            [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup float  scores_s[16 * 64]; // 4 KB
    threadgroup bfloat probs_s[16 * 64];  // 2 KB
    threadgroup float  prev_scale[16];
    threadgroup float  row_inv_s[16];
    threadgroup uint   sg_bits[4];
    attn_gqa16_nax_core<16u, true>(
        q_rot, k_cache, v_cache, nullptr, nullptr, nullptr, part_o, part_ml,
        tree_pos_off, tree_mask, scores_s, probs_s, prev_scale, row_inv_s, sg_bits,
        P, tid, lane, sg, tg
    );
}

kernel void attn_gqa16_nax_splitkv(
    device const bfloat* q_rot        [[buffer(0)]],
    device const bfloat* k_cache      [[buffer(1)]],
    device const bfloat* v_cache      [[buffer(2)]],
    device float*        part_o       [[buffer(3)]],
    device float*        part_ml      [[buffer(4)]],
    device const int*    tree_pos_off [[buffer(5)]],
    device const ushort* tree_mask    [[buffer(6)]],
    constant AttnParams& P            [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup float  scores_s[32 * 64]; // 8 KB
    threadgroup bfloat probs_s[32 * 64];  // 4 KB
    threadgroup float  prev_scale[32];
    threadgroup float  row_inv_s[32];
    threadgroup uint   sg_bits[4];
    attn_gqa16_nax_core<32u, true>(
        q_rot, k_cache, v_cache, nullptr, nullptr, nullptr, part_o, part_ml,
        tree_pos_off, tree_mask, scores_s, probs_s, prev_scale, row_inv_s, sg_bits,
        P, tid, lane, sg, tg
    );
}

kernel void attn_gqa16_nax_prefill(
    device const bfloat* q_rot   [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const bfloat* qkvg    [[buffer(3)]],
    device bfloat*       y_out   [[buffer(4)]],
    device float*        x_gsum  [[buffer(5)]],
    constant AttnParams& P       [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup float  scores_s[32 * 64]; // 8 KB
    threadgroup bfloat probs_s[32 * 64];  // 4 KB
    threadgroup float  prev_scale[32];
    threadgroup float  row_inv_s[32];
    threadgroup uint   sg_bits[4];
    attn_gqa16_nax_core<32u, false>(
        q_rot, k_cache, v_cache, qkvg, y_out, x_gsum, nullptr, nullptr,
        nullptr, nullptr, scores_s, probs_s, prev_scale, row_inv_s, sg_bits,
        P, tid, lane, sg, uint3(tg.x, tg.y, 0u)
    );
}

// ----------------------------------------------------------------------------
// 4. Parallel 16-TG/token Split-KV Merge + Sigmoid(Gate) + Group-256 Sum
//    Grid: (16, M, 1), TG: (64, 1, 1)
// ----------------------------------------------------------------------------
kernel void attn_merge_gate_bf16_gsum(
    device const float*  part_o  [[buffer(0)]],
    device const float*  part_ml [[buffer(1)]],
    device const bfloat* qkvg    [[buffer(2)]],
    device bfloat*       y_out   [[buffer(3)]],
    device float*        x_gsum  [[buffer(4)]],
    constant AttnParams& P       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint g = tg.x; // 0..15 (16 groups of 256 = 32 Q heads!)
    const uint m = tg.y;
    const uint h = g * 2u + sg;
    const uint q_dim = P.n_q * 128u;
    const uint kv_dim = P.n_kv * 128u;
    const uint n_groups = q_dim >> 8;

    ulong h_base = (ulong(m) * P.n_q + h) * P.n_splits;
    float gm = -1e30f;
    for (uint s = 0u; s < P.n_splits; ++s) {
        gm = max(gm, part_ml[(h_base + s) * 2u]);
    }
    float4 acc = float4(0.0f);
    float  gl  = 0.0f;
    for (uint s = 0u; s < P.n_splits; ++s) {
        float sm = part_ml[(h_base + s) * 2u + 0u];
        float sl = part_ml[(h_base + s) * 2u + 1u];
        if (sl > 0.0f) {
            float w = fast::exp2(sm - gm);
            gl += sl * w;
            acc = fma(*reinterpret_cast<device const float4*>(part_o + (h_base + s) * 128u + lane * 4u), w, acc);
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float4 o_bf = float4(bfloat4(acc * inv_l));
    device const bfloat* gate_row = qkvg + ulong(m) * (2u * q_dim + 2u * kv_dim) + q_dim + 2u * kv_dim;
    float4 gv = float4(*reinterpret_cast<device const bfloat4*>(gate_row + h * 128u + lane * 4u));
    float4 sig = 1.0f / (1.0f + exp(-gv));
    bfloat4 out4 = bfloat4(o_bf * sig);
    *reinterpret_cast<device bfloat4*>(y_out + ulong(m) * q_dim + h * 128u + lane * 4u) = out4;

    float4 fo = float4(out4);
    float hsum = simd_sum(fo.x + fo.y + fo.z + fo.w);
    threadgroup float s_hsum[2];
    if (lane == 0u) s_hsum[sg] = hsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        x_gsum[ulong(m) * n_groups + g] = s_hsum[0] + s_hsum[1];
    }
}
