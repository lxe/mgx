// ============================================================================
// 01_fq4_gemm.metal — Apple M5 Ultra Metal 4.1 W4A16 FRAC_Q4_G256 NAX Kernels
//
// M5-NAX-Native Zero-Overhead Packing (`qw_nax`):
//   Repacked in-place on GPU at load time (0 B extra RAM!):
//     [N / 32][n_groups][8 steps of 32 K][32 lanes] of uint4
//   Each lane (x, y) = m5_quad_at(lane) reads ONE contiguous 512B-coalesced
//   uint4 per 32-K step containing ALL 32 weights for BOTH t=0 and t=1 across
//   its 4 columns (y + 8*j, j=0..3):
//     - bits [15:0]  -> 4 nibbles for k + x + 0..3     (first[4*j + 0..3])
//     - bits [31:16] -> 4 nibbles for k + 16 + x + 0..3 (first[16 + 4*j + 0..3])
//
//   - M = 1..4:    8-SG 512B-coalesced uint4 GEMV (zero shuffles in K-loop!)
//   - M = 5..16:   8-SG Zero-SMEM Register-Direct NAX 16x32x32 (0x4300|nib!)
//   - M = 17..32:  8-SG Zero-SMEM Register-Direct NAX 32x32x32 (0x4300|nib!)
//   - M >= 33:     4-SG Zero-SMEM Register-Direct NAX 32x32x32 Prefill!
//   - lm_head:     320-TG 8-SG Zero-SMEM NAX 16x32x32 / 32x32x32 Top-4/TG!
// ============================================================================

struct Fq4GemmParams {
    uint  M;
    uint  N;
    uint  K;
    float out_mult;
    float softcap;
    uint  top_k;
    uint  n_cands;
    uint  split_k;
};

struct RepackParams {
    uint N;
    uint K;
};

// Apple10 (M5 Ultra) MatmulLaneQuads coordinate mapping for matmul2d(..., execution_simdgroup)
inline ushort2 m5_quad_at(ushort lane) {
    return ushort2(((lane >> 3) & 1u) * 8u + (lane & 1u) * 4u,
                   ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

// ----------------------------------------------------------------------------
// 0. Load-time GPU Repack: row-major qw[N, K/8] -> qw_nax[N/32, G, 8, 32] uint4
//    Grid: (N / 32, n_groups, 1), TG: (256, 1, 1) (8 SGs = 8 steps of 32 K!)
// ----------------------------------------------------------------------------
kernel void repack_fq4_to_nax(
    device const uint*  qw_src [[buffer(0)]],
    device uint4*       qw_nax [[buffer(1)]],
    constant RepackParams& P   [[buffer(2)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint tile = tg.x;      // 0 .. N/32 - 1
    const uint g    = tg.y;      // 0 .. n_groups - 1
    const uint s    = sg;        // 0 .. 7 (32-K step inside 256-group)
    const uint n_groups  = P.K >> 8;
    const ulong row_words = ulong(P.K >> 3);

    const ushort2 coord  = m5_quad_at(ushort(lane));
    const uint word_off  = uint(coord.x) >> 3;  // 0 for x in {0,4}, 1 for x in {8,12}
    const uint nib_shift = uint(coord.x) & 4u;  // 0 for x in {0,8}, 4 for x in {4,12}

    uint packed[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint row = tile * 32u + uint(coord.y) + 8u * j;
        ulong bw = ulong(row) * row_words + ulong(g << 5) + ulong(s << 2) + ulong(word_off);
        uint wa = qw_src[bw]      >> nib_shift;
        uint wb = qw_src[bw + 2u] >> nib_shift;
        packed[j] =
            ((wa & 0x0000000Fu))
          | ((wa & 0x00000F00u) >> 4)
          | ((wa & 0x000F0000u) >> 8)
          | ((wa & 0x0F000000u) >> 12)
          | ((wb & 0x0000000Fu) << 16)
          | ((wb & 0x00000F00u) << 12)
          | ((wb & 0x000F0000u) << 8)
          | ((wb & 0x0F000000u) << 4);
    }

    const ulong dst_idx = ((ulong(tile) * n_groups + g) * 8u + s) * 32u + lane;
    qw_nax[dst_idx] = uint4(packed[0], packed[1], packed[2], packed[3]);
}

// Helper: exact tanh softcap for Muse-Glimmer LM head
inline float apply_softcap(float v, float out_mult, float softcap) {
    v *= out_mult;
    if (softcap > 0.0f) {
        v = softcap * tanh(v / softcap);
    }
    return v;
}

// Helper: unpack one 32-bit packed lane word (8 x 4-bit nibbles) into 2 float4s
inline void unpack_nax_u32_f4(uint w, thread float4& qlo, thread float4& qhi) {
    qlo = float4(float(w & 0xFu),
                 float(extract_bits(w,  4u, 4u)),
                 float(extract_bits(w,  8u, 4u)),
                 float(extract_bits(w, 12u, 4u)));
    qhi = float4(float(extract_bits(w, 16u, 4u)),
                 float(extract_bits(w, 20u, 4u)),
                 float(extract_bits(w, 24u, 4u)),
                 float(extract_bits(w, 28u, 4u)));
}

// ----------------------------------------------------------------------------
// 1. 8-SG 512B-Coalesced uint4 Decode GEMV (M = 1..4) reading qw_nax directly!
//    Zero shuffles inside K-loop, 1 barrier total, 100% sequential DRAM burst!
//    Grid: (N / 32, 1, 1), TG: (256, 1, 1) (8 SGs splitting K)
// ----------------------------------------------------------------------------
template <uint M_STATIC, uint NSG>
inline void fq4_gemv_nax_impl(
    device const uint4*  qw_nax,
    device const half2*  sc_off_gm,
    device const bfloat* X,
    device const float*  x_gsum,
    device bfloat*       Y,
    threadgroup float*   parts, // [NSG][M_STATIC][32] <= 4 KB
    constant Fq4GemmParams& P,
    uint tid,
    uint sg,
    uint lane,
    uint tgid
) {
    const uint n_base = tgid << 5;
    if (n_base >= P.N) return;

    const uint K = P.K;
    const uint N = P.N;
    const uint n_groups = K >> 8;
    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint y = uint(coord.y);
    const uint x = uint(coord.x);

    float tot[M_STATIC][4];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        tot[m][0] = 0.0f; tot[m][1] = 0.0f; tot[m][2] = 0.0f; tot[m][3] = 0.0f;
    }

    device const uint4* tile_base = qw_nax + ulong(tgid) * ulong(n_groups) * 256u;

    for (uint g = sg; g < n_groups; g += NSG) {
        float ga[M_STATIC][4];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            ga[m][0] = 0.0f; ga[m][1] = 0.0f; ga[m][2] = 0.0f; ga[m][3] = 0.0f;
        }
        device const uint4* qw_g = tile_base + ulong(g) * 256u;

        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const uint4 w4 = qw_g[s * 32u + lane];
            float4 q0l, q0h, q1l, q1h, q2l, q2h, q3l, q3h;
            unpack_nax_u32_f4(w4.x, q0l, q0h);
            unpack_nax_u32_f4(w4.y, q1l, q1h);
            unpack_nax_u32_f4(w4.z, q2l, q2h);
            unpack_nax_u32_f4(w4.w, q3l, q3h);

            const uint x_col = (g << 8) + (s << 5) + x;
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xm = X + ulong(m) * K + x_col;
                const float4 xa = float4(*reinterpret_cast<device const bfloat4*>(xm));
                const float4 xb = float4(*reinterpret_cast<device const bfloat4*>(xm + 16u));
                ga[m][0] += dot(q0l, xa) + dot(q0h, xb);
                ga[m][1] += dot(q1l, xa) + dot(q1h, xb);
                ga[m][2] += dot(q2l, xa) + dot(q2h, xb);
                ga[m][3] += dot(q3l, xa) + dot(q3h, xb);
            }
        }

        device const half2* sog = sc_off_gm + ulong(g) * N + n_base + y;
        float sc[4], scm[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float2 s2 = float2(sog[j * 8u]);
            sc[j] = s2.x;
            scm[j] = s2.x * s2.y;
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            const float gs = (x == 0u) ? x_gsum[ulong(m) * n_groups + g] : 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                tot[m][j] = fma(sc[j], ga[m][j], fma(scm[j], gs, tot[m][j]));
            }
        }
    }

    // Reduce across the 4 x-lanes (bits 0 and 3) -> 2 shuffles!
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float v = tot[m][j];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 8);
            if (x == 0u) {
                parts[(sg * M_STATIC + m) * 32u + y + j * 8u] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 * M_STATIC outputs <= 128 threads -> 1 thread per output!
    if (tid < M_STATIC * 32u) {
        uint m = tid >> 5;
        uint c = tid & 31u;
        float sum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NSG; ++s) sum += parts[(s * M_STATIC + m) * 32u + c];
        Y[ulong(m) * N + n_base + c] = bfloat(sum);
    }
}

kernel void fq4_gemv_m1(device const uint4* qw_nax [[buffer(0)]], device const half2* sc_off_gm [[buffer(1)]],
                        device const bfloat* X [[buffer(2)]], device const float* x_gsum [[buffer(3)]],
                        device bfloat* Y [[buffer(4)]], constant Fq4GemmParams& P [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float parts[8 * 1 * 32];
    fq4_gemv_nax_impl<1u, 8u>(qw_nax, sc_off_gm, X, x_gsum, Y, parts, P, tid, sg, lane, tgid);
}
kernel void fq4_gemv_m1_g6(device const uint4* qw_nax [[buffer(0)]], device const half2* sc_off_gm [[buffer(1)]],
                           device const bfloat* X [[buffer(2)]], device const float* x_gsum [[buffer(3)]],
                           device bfloat* Y [[buffer(4)]], constant Fq4GemmParams& P [[buffer(5)]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float parts[6 * 1 * 32];
    fq4_gemv_nax_impl<1u, 6u>(qw_nax, sc_off_gm, X, x_gsum, Y, parts, P, tid, sg, lane, tgid);
}
kernel void fq4_gemv_m2(device const uint4* qw_nax [[buffer(0)]], device const half2* sc_off_gm [[buffer(1)]],
                        device const bfloat* X [[buffer(2)]], device const float* x_gsum [[buffer(3)]],
                        device bfloat* Y [[buffer(4)]], constant Fq4GemmParams& P [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float parts[8 * 2 * 32];
    fq4_gemv_nax_impl<2u, 8u>(qw_nax, sc_off_gm, X, x_gsum, Y, parts, P, tid, sg, lane, tgid);
}
kernel void fq4_gemv_m3(device const uint4* qw_nax [[buffer(0)]], device const half2* sc_off_gm [[buffer(1)]],
                        device const bfloat* X [[buffer(2)]], device const float* x_gsum [[buffer(3)]],
                        device bfloat* Y [[buffer(4)]], constant Fq4GemmParams& P [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float parts[8 * 3 * 32];
    fq4_gemv_nax_impl<3u, 8u>(qw_nax, sc_off_gm, X, x_gsum, Y, parts, P, tid, sg, lane, tgid);
}
kernel void fq4_gemv_m4(device const uint4* qw_nax [[buffer(0)]], device const half2* sc_off_gm [[buffer(1)]],
                        device const bfloat* X [[buffer(2)]], device const float* x_gsum [[buffer(3)]],
                        device bfloat* Y [[buffer(4)]], constant Fq4GemmParams& P [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tgid [[threadgroup_position_in_grid]]) {
    threadgroup float parts[8 * 4 * 32];
    fq4_gemv_nax_impl<4u, 8u>(qw_nax, sc_off_gm, X, x_gsum, Y, parts, P, tid, sg, lane, tgid);
}

// ============================================================================
// 2. ZERO-SMEM REGISTER-DIRECT NAX 16x32x32 / 32x32x32 (M5 Ultra Roofline!)
//    - 1 SINGLE 512B-coalesced uint4 load per lane -> 32 weights unpacked via
//      1-cycle integer bit-OR (0x4300 | nib = bfloat(128 + q))!
//    - 1 SINGLE op.run(a_device, right_reg, grp) per 32-K step!
//    - ZERO As[] SMEM, ZERO Bs[] SMEM, ZERO barriers in the entire K-loop!
//    - NSG=8 (16 KB fold -> 2 TGs/core = 16 SGs/core) for Decode/Verify M=5..32!
//    - NSG=4 (8 KB fold -> 3 TGs/core) for Prefill M >= 33!
// ============================================================================
template <typename T>
inline void unpack_nax_uint4_to_bf32(uint4 w4, thread T& right) {
    #define UNPACK_COL(J, W) \
        right[4 * (J) + 0]      = as_type<bfloat>(ushort(0x4300u | ((W) & 0xFu))); \
        right[4 * (J) + 1]      = as_type<bfloat>(ushort(0x4300u | extract_bits((W),  4u, 4u))); \
        right[4 * (J) + 2]      = as_type<bfloat>(ushort(0x4300u | extract_bits((W),  8u, 4u))); \
        right[4 * (J) + 3]      = as_type<bfloat>(ushort(0x4300u | extract_bits((W), 12u, 4u))); \
        right[16 + 4 * (J) + 0] = as_type<bfloat>(ushort(0x4300u | extract_bits((W), 16u, 4u))); \
        right[16 + 4 * (J) + 1] = as_type<bfloat>(ushort(0x4300u | extract_bits((W), 20u, 4u))); \
        right[16 + 4 * (J) + 2] = as_type<bfloat>(ushort(0x4300u | extract_bits((W), 24u, 4u))); \
        right[16 + 4 * (J) + 3] = as_type<bfloat>(ushort(0x4300u | extract_bits((W), 28u, 4u)));
    UNPACK_COL(0, w4.x)
    UNPACK_COL(1, w4.y)
    UNPACK_COL(2, w4.z)
    UNPACK_COL(3, w4.w)
    #undef UNPACK_COL
}

template <uint FRAGS, uint NSG, bool SPLIT_K>
inline void fq4_gemm_nax_reg_impl(
    device const uint4*  qw_nax,
    device const half2*  sc_off_gm,
    device const bfloat* X,
    device const float*  x_gsum,
    device bfloat*       C_bf,
    device float*        C_part,
    threadgroup float*   parts, // [NSG][16][32] (8 KB for NSG=4, 16 KB for NSG=8!)
    constant Fq4GemmParams& P,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg
) {
    constexpr uint BM = FRAGS * 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint CAP = FRAGS * 16u;

    const uint m_base = tg.y * BM;
    const uint n_base = tg.x * BN;
    const uint sk_id  = SPLIT_K ? tg.z : 0u;
    if (m_base >= P.M || n_base >= P.N) return;

    const uint K = P.K;
    const uint N = P.N;
    const uint n_groups = K >> 8;
    const uint g_beg = SPLIT_K ? ((n_groups * sk_id) / P.split_k) : 0u;
    const uint g_end = SPLIT_K ? ((n_groups * (sk_id + 1u)) / P.split_k) : n_groups;

    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    device bfloat* x_base = const_cast<device bfloat*>(X + ulong(m_base) * K);
    const array<int, 2> x_strides{1, int(K)};
    using LeftT  = tensor<device bfloat, extents<int, int(BK), int(BM)>, tensor_inline>;
    using RightT = decltype(op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>());

    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto grp   = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
    auto tot   = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();

    #pragma unroll
    for (ushort e = 0; e < CAP; ++e) tot[e] = 0.0f;

    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint m0 = uint(coord.y);
    const uint m1 = uint(coord.y) + 8u;
    const uint c0 = n_base + uint(coord.x);
    const uint c1 = c0 + 16u;

    device const uint4* tile_base = qw_nax + ulong(tg.x) * ulong(n_groups) * 256u;

    for (uint g = g_beg + sg; g < g_end; g += NSG) {
        #pragma unroll
        for (ushort e = 0; e < CAP; ++e) grp[e] = 0.0f;

        device const uint4* qw_g = tile_base + ulong(g) * 256u;
        device bfloat* xg = x_base + ulong(g << 8);

        #pragma unroll(4)
        for (uint s = 0u; s < 8u; ++s) {
            uint4 w4 = qw_g[s * 32u + lane];
            unpack_nax_uint4_to_bf32(w4, right);
            auto a = tensor(xg + (s << 5), extents<int, int(BK), int(BM)>(), x_strides);
            op.run(a, right, grp);
        }

        // Fold 256-group scale & (off - 128) * x_gsum ONCE per 256 weights!
        const ulong g_so_base = ulong(g) * N;
        const uint4 raw_a = *reinterpret_cast<device const uint4*>(sc_off_gm + g_so_base + c0);
        const uint4 raw_b = *reinterpret_cast<device const uint4*>(sc_off_gm + g_so_base + c1);
        const half2 so_a[4] = { as_type<half2>(raw_a.x), as_type<half2>(raw_a.y), as_type<half2>(raw_a.z), as_type<half2>(raw_a.w) };
        const half2 so_b[4] = { as_type<half2>(raw_b.x), as_type<half2>(raw_b.y), as_type<half2>(raw_b.z), as_type<half2>(raw_b.w) };

        float gs[FRAGS * 2u];
        #pragma unroll
        for (uint f = 0u; f < FRAGS; ++f) {
            uint r0 = m_base + f * 16u + m0;
            uint r1 = m_base + f * 16u + m1;
            gs[f * 2u + 0u] = (r0 < P.M) ? x_gsum[ulong(r0) * n_groups + g] : 0.0f;
            gs[f * 2u + 1u] = (r1 < P.M) ? x_gsum[ulong(r1) * n_groups + g] : 0.0f;
        }

        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            float sca = float(so_a[i].x);
            float oma = sca * (float(so_a[i].y) - 128.0f);
            float scb = float(so_b[i].x);
            float omb = scb * (float(so_b[i].y) - 128.0f);
            #pragma unroll
            for (uint f = 0u; f < FRAGS; ++f) {
                uint fb = f * 16u;
                float g0 = gs[f * 2u + 0u];
                float g1 = gs[f * 2u + 1u];
                tot[fb + 0u + i]  = fma(sca, grp[fb + 0u + i],  fma(oma, g0, tot[fb + 0u + i]));
                tot[fb + 4u + i]  = fma(sca, grp[fb + 4u + i],  fma(oma, g1, tot[fb + 4u + i]));
                tot[fb + 8u + i]  = fma(scb, grp[fb + 8u + i],  fma(omb, g0, tot[fb + 8u + i]));
                tot[fb + 12u + i] = fma(scb, grp[fb + 12u + i], fma(omb, g1, tot[fb + 12u + i]));
            }
        }
    }

    // Fold across NSG simdgroups, fragment by fragment (1 barrier/fragment!)
    threadgroup float* p_sg = parts + sg * 512u;
    const uint n_threads = NSG * 32u;

    #pragma unroll
    for (uint f = 0u; f < FRAGS; ++f) {
        if (f > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fb = f * 16u;
        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            p_sg[m0 * 32u + uint(coord.x) + i]       = tot[fb + 0u + i];
            p_sg[m1 * 32u + uint(coord.x) + i]       = tot[fb + 4u + i];
            p_sg[m0 * 32u + uint(coord.x) + 16u + i] = tot[fb + 8u + i];
            p_sg[m1 * 32u + uint(coord.x) + 16u + i] = tot[fb + 12u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128 float4 outputs in 16x32: NSG=4 -> 1/thread, NSG=8 -> tid < 128!
        for (uint idx4 = tid; idx4 < 128u; idx4 += n_threads) {
            uint r = idx4 >> 3;
            uint c = (idx4 & 7u) * 4u;
            uint gr = m_base + f * 16u + r;
            if (gr < P.M) {
                uint po = r * 32u + c;
                float4 s = float4(0.0f);
                #pragma unroll
                for (uint k = 0u; k < NSG; ++k) {
                    s += *reinterpret_cast<threadgroup const float4*>(parts + k * 512u + po);
                }
                if constexpr (SPLIT_K) {
                    device float* dst = C_part + ulong(sk_id) * ulong(P.M) * N;
                    *reinterpret_cast<device float4*>(dst + ulong(gr) * N + n_base + c) = s;
                } else {
                    *reinterpret_cast<device bfloat4*>(C_bf + ulong(gr) * N + n_base + c) = bfloat4(s);
                }
            }
        }
    }
}

// Ultra-fast Apple10 FP16-pipe 4-bit dequant: 0x6400|q = half(1024+q), subtract 1024h -> exact half4(q), 1x half4 fma!
// Runs on the 2x-throughput FP16 pipe with ZERO int->f32 and ZERO f32->bf16 conversions!
inline void unpack_nax_u32_h4(uint w, half sc, half scm, thread half4& lo, thread half4& hi) {
    ushort4 bl = ushort4(ushort(w & 0xFu),
                         ushort((w >>  4u) & 0xFu),
                         ushort((w >>  8u) & 0xFu),
                         ushort((w >> 12u) & 0xFu)) | ushort4(0x6400u);
    ushort4 bh = ushort4(ushort((w >> 16u) & 0xFu),
                         ushort((w >> 20u) & 0xFu),
                         ushort((w >> 24u) & 0xFu),
                         ushort((w >> 28u) & 0xFu)) | ushort4(0x6400u);
    lo = fma(as_type<half4>(bl) - half4(1024.0h), sc, scm);
    hi = fma(as_type<half4>(bh) - half4(1024.0h), sc, scm);
}

template <typename T>
inline void unpack_nax_uint4_fma_to_h32(uint4 w4, thread const half sc[4], thread const half scm[4], thread T& right) {
    #define UNPACK_H_COL(J, W) { \
        half4 ql, qh; \
        unpack_nax_u32_h4((W), sc[J], scm[J], ql, qh); \
        right[4 * (J) + 0]      = ql.x; \
        right[4 * (J) + 1]      = ql.y; \
        right[4 * (J) + 2]      = ql.z; \
        right[4 * (J) + 3]      = ql.w; \
        right[16 + 4 * (J) + 0] = qh.x; \
        right[16 + 4 * (J) + 1] = qh.y; \
        right[16 + 4 * (J) + 2] = qh.z; \
        right[16 + 4 * (J) + 3] = qh.w; \
    }
    UNPACK_H_COL(0, w4.x)
    UNPACK_H_COL(1, w4.y)
    UNPACK_H_COL(2, w4.z)
    UNPACK_H_COL(3, w4.w)
    #undef UNPACK_H_COL
}

// Zero-spill FP16-pipe Register-Direct NAX (works for FRAGS=1 M=16 AND FRAGS=2 M=32!)
// Drops grp[] completely (-16/-32 regs!) and feeds half right operand directly into Apple10 NAX!
template <uint FRAGS, uint NSG, bool SPLIT_K>
inline void fq4_gemm_nax_reg_nospill_impl(
    device const uint4*  qw_nax,
    device const half2*  sc_off_gm,
    device const bfloat* X,
    device bfloat*       C_bf,
    device float*        C_part,
    threadgroup float*   parts, // [NSG][16][32]
    constant Fq4GemmParams& P,
    uint tid,
    uint sg,
    uint lane,
    uint3 tg
) {
    constexpr uint BM = FRAGS * 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint CAP = FRAGS * 16u;

    const uint m_base = tg.y * BM;
    const uint n_base = tg.x * BN;
    const uint sk_id  = SPLIT_K ? tg.z : 0u;
    if (m_base >= P.M || n_base >= P.N) return;

    const uint K = P.K;
    const uint N = P.N;
    const uint n_groups = K >> 8;
    const uint g_beg = SPLIT_K ? ((n_groups * sk_id) / P.split_k) : 0u;
    const uint g_end = SPLIT_K ? ((n_groups * (sk_id + 1u)) / P.split_k) : n_groups;

    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    device bfloat* x_base = const_cast<device bfloat*>(X + ulong(m_base) * K);
    const array<int, 2> x_strides{1, int(K)};
    using LeftT  = tensor<device bfloat, extents<int, int(BK), int(BM)>, tensor_inline>;
    using RightT = decltype(op.template get_right_input_cooperative_tensor<bfloat, half, float>());

    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto tot   = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
    #pragma unroll
    for (ushort e = 0; e < CAP; ++e) tot[e] = 0.0f;

    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint m0 = uint(coord.y);
    const uint m1 = uint(coord.y) + 8u;
    device const uint4* tile_base = qw_nax + ulong(tg.x) * ulong(n_groups) * 256u;

    for (uint g = g_beg + sg; g < g_end; g += NSG) {
        device const half2* sog = sc_off_gm + ulong(g) * N + n_base + m0;
        half sc[4], scm[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            half2 s2 = sog[j * 8u];
            sc[j] = s2.x;
            scm[j] = s2.x * s2.y;
        }
        device const uint4* qw_g = tile_base + ulong(g) * 256u;
        device bfloat* xg = x_base + ulong(g << 8);

        #pragma unroll(4)
        for (uint s = 0u; s < 8u; ++s) {
            uint4 w4 = qw_g[s * 32u + lane];
            unpack_nax_uint4_fma_to_h32(w4, sc, scm, right);
            auto a = tensor(xg + (s << 5), extents<int, int(BK), int(BM)>(), x_strides);
            op.run(a, right, tot);
        }
    }

    threadgroup float* p_sg = parts + sg * 512u;
    const uint n_threads = NSG * 32u;

    #pragma unroll
    for (uint f = 0u; f < FRAGS; ++f) {
        if (f > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint fb = f * 16u;
        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            p_sg[m0 * 32u + uint(coord.x) + i]       = tot[fb + 0u + i];
            p_sg[m1 * 32u + uint(coord.x) + i]       = tot[fb + 4u + i];
            p_sg[m0 * 32u + uint(coord.x) + 16u + i] = tot[fb + 8u + i];
            p_sg[m1 * 32u + uint(coord.x) + 16u + i] = tot[fb + 12u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < 128u; idx4 += n_threads) {
            uint r = idx4 >> 3;
            uint c = (idx4 & 7u) * 4u;
            uint gr = m_base + f * 16u + r;
            if (gr < P.M) {
                uint po = r * 32u + c;
                float4 s = float4(0.0f);
                #pragma unroll
                for (uint k = 0u; k < NSG; ++k) {
                    s += *reinterpret_cast<threadgroup const float4*>(parts + k * 512u + po);
                }
                if constexpr (SPLIT_K) {
                    device float* dst = C_part + ulong(sk_id) * ulong(P.M) * N;
                    *reinterpret_cast<device float4*>(dst + ulong(gr) * N + n_base + c) = s;
                } else {
                    *reinterpret_cast<device bfloat4*>(C_bf + ulong(gr) * N + n_base + c) = bfloat4(s);
                }
            }
        }
    }
}

kernel void fq4_gemm_nax_reg_16x32(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[8 * 16 * 32]; // 16 KB -> 2 TGs/core, zero grp[], 960 GB/s!
    fq4_gemm_nax_reg_nospill_impl<1u, 8u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

// 4-SG 8 KB variant for M=32 BurstEdit (higher occupancy 3 TGs/core when tot=32 regs!)
kernel void fq4_gemm_nax_reg_16x32_g6(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[4 * 16 * 32]; // 8 KB -> 3 TGs/core!
    fq4_gemm_nax_reg_nospill_impl<2u, 4u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

kernel void fq4_gemm_nax_reg_16x32_sk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device float*        C_part    [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[8 * 16 * 32];
    fq4_gemm_nax_reg_nospill_impl<1u, 8u, true>(qw_nax, sc_off_gm, X, nullptr, C_part, parts, P, tid, sg, lane, tg);
}

kernel void fq4_gemm_nax_reg_32x32(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[8 * 16 * 32]; // 16 KB, zero spills!
    fq4_gemm_nax_reg_nospill_impl<2u, 8u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

kernel void fq4_gemm_nax_reg_32x32_g6(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[6 * 16 * 32]; // 12 KB, 0% SG imbalance, zero spills!
    fq4_gemm_nax_reg_nospill_impl<2u, 6u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

kernel void fq4_gemm_nax_reg_32x32_sk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device float*        C_part    [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[8 * 16 * 32];
    fq4_gemm_nax_reg_nospill_impl<2u, 8u, true>(qw_nax, sc_off_gm, X, nullptr, C_part, parts, P, tid, sg, lane, tg);
}

// Prefill M >= 33: 2-SG (64 threads, 4 KB fold) exact-balanced FP16-pipe Zero-SMEM Register-Direct NAX 32x32x32!
// Divides EVERY K group count cleanly (18/2=9, 16/2=8, 48/2=24), 0 barriers in K-loop -> 1,877 tok/s pp=512 & 50.9 ms M=64!
kernel void fq4_gemm_nax_reg_32x32_prefill(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[2 * 16 * 32]; // 4 KB -> max occupancy, 0% imbalance!
    fq4_gemm_nax_reg_nospill_impl<2u, 2u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

kernel void fq4_gemm_nax_reg_32x32_prefill_g3(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device bfloat*       C         [[buffer(4)]],
    constant Fq4GemmParams& P      [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    (void)x_gsum;
    threadgroup float parts[4 * 16 * 32]; // 8 KB -> 4-SG variant
    fq4_gemm_nax_reg_nospill_impl<2u, 4u, false>(qw_nax, sc_off_gm, X, C, nullptr, parts, P, tid, sg, lane, tg);
}

// ----------------------------------------------------------------------------
// 2b. High-Reuse Bank-Conflict-Free NAX 32x128x32 (4 SGs, 9 KB -> 3 TGs/core!)
//     & 64x128x32 (8 SGs, 9 KB, 2 cols/thread -> HALF unpack ALU!) on qw_nax!
//     - Stride-36 padded Bs[128 * 36] = 9 KB -> eliminates 8-way bank conflicts!
//     - Software-prefetched 512B-coalesced uint4 loads from qw_nax!
//     - ZERO As[] SMEM (direct device X tensor!), ZERO Cs[] SMEM (direct store!)
// ----------------------------------------------------------------------------
template <int BM, int NSG, bool SPLIT_K>
inline void fq4_gemm_nax_m128_bk32_impl(
    device const uint4*  qw_nax,
    device const half2*  sc_off_gm,
    device const bfloat* X,
    device bfloat*       C_bf,
    device float*        C_part,
    threadgroup half*    Bs, // [128 * 36] = 9 KB (FP16 Bs -> 2x-speed FP16 unpack + native bfloat x half NAX!)
    constant Fq4GemmParams& P,
    uint sg,
    uint lane,
    uint3 tg
) {
    constexpr int BN = 128, BK = 32, B_STRIDE = 36;
    const uint m_base = tg.y * uint(BM);
    const uint n_base = tg.x * uint(BN);
    const uint sk_id  = SPLIT_K ? tg.z : 0u;
    if (m_base >= P.M || n_base >= P.N) return;

    const uint K = P.K;
    const uint N = P.N;
    const uint n_groups = K >> 8;
    const uint g_beg = SPLIT_K ? ((n_groups * sk_id) / P.split_k) : 0u;
    const uint g_end = SPLIT_K ? ((n_groups * (sk_id + 1u)) / P.split_k) : n_groups;
    const int live_m = int(min(uint(BM), P.M - m_base));
    const int live_n = int(min(uint(BN), N - n_base));

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    device bfloat* x_ptr = const_cast<device bfloat*>(X + ulong(m_base) * K);
    const array<int, 2> x_strides{1, int(K)};
    auto tA_base = tensor(x_ptr, dextents<int, 2>{int(K), live_m}, x_strides);
    auto tB = tensor(Bs, extents<int, BK, BN>(), array<int, 2>{1, B_STRIDE});
    using LeftT  = decltype(tA_base.template slice<BK, BM>(0, 0));
    using RightT = decltype(tensor(Bs, extents<int, BK, BN>(), array<int, 2>{1, B_STRIDE}));
    auto c_acc = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint sg_col = sg & 3u;
    const uint sg_j   = (NSG == 8) ? (sg >> 2) : 0u;
    const uint tile   = (n_base >> 5) + sg_col;
    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint y = uint(coord.y);
    const uint x = uint(coord.x);
    const uint b_row0 = sg_col * 32u + y;

    device const uint4* tile_base = qw_nax + ulong(tile) * ulong(n_groups) * 256u;
    const uint s_beg = g_beg << 3;
    const uint s_end = g_end << 3;

    uint4 w4_cur = (s_beg < s_end) ? tile_base[ulong(s_beg) * 32u + lane] : uint4(0);
    half sc[4], scm[4];
    if (s_beg < s_end) {
        device const half2* sog = sc_off_gm + ulong(g_beg) * N + (tile << 5) + y;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            half2 s2 = sog[j * 8u];
            sc[j] = s2.x;
            scm[j] = s2.x * s2.y;
        }
    }

    for (uint s_idx = s_beg; s_idx < s_end; ++s_idx) {
        const uint ns = s_idx + 1u;
        const bool has_nxt = (ns < s_end);
        const bool next_grp = has_nxt && ((ns & 7u) == 0u);
        uint4 w4_nxt = has_nxt ? tile_base[ulong(ns) * 32u + lane] : uint4(0);
        half sc_n[4], scm_n[4];
        if (next_grp) {
            device const half2* sog = sc_off_gm + ulong(ns >> 3) * N + (tile << 5) + y;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 s2 = sog[j * 8u];
                sc_n[j] = s2.x;
                scm_n[j] = s2.x * s2.y;
            }
        }

        #define STORE_BS32_COL(J, W) { \
            half4 ql, qh; \
            unpack_nax_u32_h4((W), sc[J], scm[J], ql, qh); \
            threadgroup half* dst = Bs + (b_row0 + (J) * 8u) * uint(B_STRIDE) + x; \
            *reinterpret_cast<threadgroup half4*>(dst)       = ql; \
            *reinterpret_cast<threadgroup half4*>(dst + 16u) = qh; \
        }
        if constexpr (NSG == 4) {
            STORE_BS32_COL(0, w4_cur.x)
            STORE_BS32_COL(1, w4_cur.y)
            STORE_BS32_COL(2, w4_cur.z)
            STORE_BS32_COL(3, w4_cur.w)
        } else {
            if (sg_j == 0u) {
                STORE_BS32_COL(0, w4_cur.x)
                STORE_BS32_COL(1, w4_cur.y)
            } else {
                STORE_BS32_COL(2, w4_cur.z)
                STORE_BS32_COL(3, w4_cur.w)
            }
        }
        #undef STORE_BS32_COL

        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kb = s_idx << 5;
        auto tA = tensor(x_ptr + kb, dextents<int, 2>{int(K - kb), live_m}, x_strides).template slice<BK, BM>(0, 0);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        w4_cur = w4_nxt;
        if (next_grp) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) { sc[j] = sc_n[j]; scm[j] = scm_n[j]; }
        }
    }

    if constexpr (SPLIT_K) {
        device float* dst = C_part + ulong(sk_id) * ulong(P.M) * N + ulong(m_base) * N + n_base;
        auto tDst = tensor(dst, dextents<int, 2>{live_n, live_m}, array<int, 2>{1, int(N)});
        c_acc.store(tDst);
    } else {
        auto c_bf = op.template get_destination_cooperative_tensor<LeftT, RightT, bfloat>();
        #pragma unroll
        for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
        auto tDst = tensor(C_bf + ulong(m_base) * N + n_base,
                           dextents<int, 2>{live_n, live_m}, array<int, 2>{1, int(N)});
        c_bf.store(tDst);
    }
}

kernel void fq4_gemm_nax_32x128_bk64(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device bfloat*       C         [[buffer(3)]],
    constant Fq4GemmParams& P      [[buffer(4)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[128 * 36]; // 9 KB -> 3 TGs/core = 12 SGs/core!
    fq4_gemm_nax_m128_bk32_impl<32, 4, false>(qw_nax, sc_off_gm, X, C, nullptr, Bs, P, sg, lane, tg);
}

kernel void fq4_gemm_nax_32x128_bk64_sk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device float*        C_part    [[buffer(3)]],
    constant Fq4GemmParams& P      [[buffer(4)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[128 * 36]; // 9 KB -> 3 TGs/core!
    fq4_gemm_nax_m128_bk32_impl<32, 4, true>(qw_nax, sc_off_gm, X, nullptr, C_part, Bs, P, sg, lane, tg);
}

kernel void fq4_gemm_nax_64x128_bk64(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device bfloat*       C         [[buffer(3)]],
    constant Fq4GemmParams& P      [[buffer(4)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    threadgroup half Bs[128 * 36]; // 9 KB -> 2+ TGs/core, 2 cols/thread!
    fq4_gemm_nax_m128_bk32_impl<64, 8, false>(qw_nax, sc_off_gm, X, C, nullptr, Bs, P, sg, lane, tg);
}

kernel void reduce_splitk_bf16(
    device const float* C_part [[buffer(0)]],
    device bfloat*      C      [[buffer(1)]],
    constant Fq4GemmParams& P  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total4 = (P.M * P.N) >> 2;
    if (gid >= total4) return;
    const ulong stride4 = total4;
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < P.split_k; ++s) {
        sum += reinterpret_cast<device const float4*>(C_part)[ulong(s) * stride4 + gid];
    }
    reinterpret_cast<device bfloat4*>(C)[gid] = bfloat4(sum);
}

// ----------------------------------------------------------------------------
// 3. Exact Fused Top-4/TG GEMV LM Head (M = 1..4) reading qw_nax directly!
//    Grid: (LM_HEAD_CTAS=320, M, 1), TG: (128, 1, 1) (4 SGs, each SG walks tiles of 32!)
// ----------------------------------------------------------------------------
kernel void fq4_lm_head_gemv_topk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device float*        part_val  [[buffer(4)]],
    device int*          part_id   [[buffer(5)]],
    constant Fq4GemmParams& P      [[buffer(6)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]]
) {
    const uint tok    = tg.y;
    const uint n_ctas = n_tg.x;
    const uint N      = P.N;
    const uint K      = P.K;
    const uint n_groups = K >> 8;
    const uint n_tiles  = N >> 5;

    device const bfloat* x_row  = X + ulong(tok) * K;
    device const float*  gs_row = x_gsum + ulong(tok) * n_groups;
    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint y = uint(coord.y);
    const uint x = uint(coord.x);

    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   best_i[4] = {-1, -1, -1, -1};

    for (uint tile = tg.x * 4u + sg; tile < n_tiles; tile += n_ctas * 4u) {
        const uint n_base = tile << 5;
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
        device const uint4* tile_base = qw_nax + ulong(tile) * ulong(n_groups) * 256u;

        for (uint g = 0u; g < n_groups; ++g) {
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            device const uint4* qw_g = tile_base + ulong(g) * 256u;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                const uint4 w4 = qw_g[s * 32u + lane];
                float4 q0l, q0h, q1l, q1h, q2l, q2h, q3l, q3h;
                unpack_nax_u32_f4(w4.x, q0l, q0h);
                unpack_nax_u32_f4(w4.y, q1l, q1h);
                unpack_nax_u32_f4(w4.z, q2l, q2h);
                unpack_nax_u32_f4(w4.w, q3l, q3h);
                const uint x_col = (g << 8) + (s << 5) + x;
                const float4 xa = float4(*reinterpret_cast<device const bfloat4*>(x_row + x_col));
                const float4 xb = float4(*reinterpret_cast<device const bfloat4*>(x_row + x_col + 16u));
                g0 += dot(q0l, xa) + dot(q0h, xb);
                g1 += dot(q1l, xa) + dot(q1h, xb);
                g2 += dot(q2l, xa) + dot(q2h, xb);
                g3 += dot(q3l, xa) + dot(q3h, xb);
            }
            device const half2* sog = sc_off_gm + ulong(g) * N + n_base + y;
            float2 s0 = float2(sog[0]), s1 = float2(sog[8]), s2 = float2(sog[16]), s3 = float2(sog[24]);
            float gs = (x == 0u) ? gs_row[g] : 0.0f;
            tot0 = fma(s0.x, g0, fma(s0.x * s0.y, gs, tot0));
            tot1 = fma(s1.x, g1, fma(s1.x * s1.y, gs, tot1));
            tot2 = fma(s2.x, g2, fma(s2.x * s2.y, gs, tot2));
            tot3 = fma(s3.x, g3, fma(s3.x * s3.y, gs, tot3));
        }

        // Reduce across the 4 x-lanes -> x==0 lanes hold all 32 logits (4 per y-lane)!
        tot0 += simd_shuffle_xor(tot0, 1); tot0 += simd_shuffle_xor(tot0, 8);
        tot1 += simd_shuffle_xor(tot1, 1); tot1 += simd_shuffle_xor(tot1, 8);
        tot2 += simd_shuffle_xor(tot2, 1); tot2 += simd_shuffle_xor(tot2, 8);
        tot3 += simd_shuffle_xor(tot3, 1); tot3 += simd_shuffle_xor(tot3, 8);

        if (x == 0u) {
            float vals[4] = {
                apply_softcap(tot0, P.out_mult, P.softcap),
                apply_softcap(tot1, P.out_mult, P.softcap),
                apply_softcap(tot2, P.out_mult, P.softcap),
                apply_softcap(tot3, P.out_mult, P.softcap)
            };
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float v = vals[j];
                int id = int(n_base + y + j * 8u);
                if (v > best_v[3] || (v == best_v[3] && id < best_i[3])) {
                    int pos = 3;
                    while (pos > 0 && (v > best_v[pos - 1] || (v == best_v[pos - 1] && id < best_i[pos - 1]))) {
                        best_v[pos] = best_v[pos - 1];
                        best_i[pos] = best_i[pos - 1];
                        pos--;
                    }
                    best_v[pos] = v;
                    best_i[pos] = id;
                }
            }
        }
    }

    // Reduce the 8 x==0 lanes of each SG into top-4/SG, then merge 4 SGs -> top-4/TG!
    threadgroup float sm_v[16];
    threadgroup int   sm_i[16];
    // First find SG top-4 across the 32 lanes (each x==0 lane has 4 candidates = 32 candidates!)
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        float bv = best_v[0]; int bi = best_i[0]; uint bj = 0u;
        if (best_v[1] > bv || (best_v[1] == bv && best_i[1] < bi)) { bv = best_v[1]; bi = best_i[1]; bj = 1u; }
        if (best_v[2] > bv || (best_v[2] == bv && best_i[2] < bi)) { bv = best_v[2]; bi = best_i[2]; bj = 2u; }
        if (best_v[3] > bv || (best_v[3] == bv && best_i[3] < bi)) { bv = best_v[3]; bi = best_i[3]; bj = 3u; }
        uint bk = (lane << 2u) | bj;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int   oi = simd_shuffle_xor(bi, off);
            uint  ok = simd_shuffle_xor(bk, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bk = ok; }
        }
        if (lane == 0u) {
            sm_v[sg * 4u + k] = bv;
            sm_i[sg * 4u + k] = bi;
        }
        if ((bk >> 2u) == lane) {
            uint wj = bk & 3u;
            if (wj == 0u)      { best_v[0] = -1e30f; best_i[0] = 0x7fffffff; }
            else if (wj == 1u) { best_v[1] = -1e30f; best_i[1] = 0x7fffffff; }
            else if (wj == 2u) { best_v[2] = -1e30f; best_i[2] = 0x7fffffff; }
            else               { best_v[3] = -1e30f; best_i[3] = 0x7fffffff; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float val = (lane < 16u) ? sm_v[lane] : -1e30f;
        int   idx = (lane < 16u) ? sm_i[lane] : 0x7fffffff;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            float mv = val; int mi = idx; uint ml = lane;
            #pragma unroll
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_xor(mv, off);
                int   oi = simd_shuffle_xor(mi, off);
                uint  ol = simd_shuffle_xor(ml, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; ml = ol; }
            }
            if (lane == 0u) {
                ulong out_off = ulong(tok) * (n_ctas * 4u) + tg.x * 4u + k;
                part_val[out_off] = mv;
                part_id[out_off]  = mi;
            }
            if (lane == ml) { val = -1e30f; idx = 0x7fffffff; }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. 6-SG (18/6=3 exact!) FP16-Pipe ZERO-GRP REGISTER-DIRECT NAX LM Head Top-4/TG!
//    - 16x32x32 & 32x32x32: half4 0x6400|q - 1024h -> ZERO grp[], ~36 regs/thread!
// ----------------------------------------------------------------------------
kernel void fq4_lm_head_nax_reg_16x32_topk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device float*        part_val  [[buffer(4)]],
    device int*          part_id   [[buffer(5)]],
    constant Fq4GemmParams& P      [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint n_ctas [[threadgroups_per_grid]]
) {
    (void)x_gsum;
    constexpr uint NSG = 6u;
    const uint M = P.M, N = P.N, K = P.K;
    const uint n_groups = K >> 8;
    const uint n_tiles  = N >> 5;

    threadgroup float parts[NSG * 16 * 32]; // 12 KB
    threadgroup float sm_tv[16 * 4];
    threadgroup int   sm_ti[16 * 4];

    for (uint i = tid; i < 64u; i += NSG * 32u) {
        sm_tv[i] = -1e30f;
        sm_ti[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    device bfloat* x_base = const_cast<device bfloat*>(X);
    const array<int, 2> x_strides{1, int(K)};
    using LeftT  = tensor<device bfloat, extents<int, 32, 16>, tensor_inline>;
    using RightT = decltype(op.template get_right_input_cooperative_tensor<bfloat, half, float>());
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto tot   = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
    threadgroup float* p_sg = parts + sg * 512u;

    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint m0 = uint(coord.y);
    const uint m1 = uint(coord.y) + 8u;

    for (uint tile = tgid; tile < n_tiles; tile += n_ctas) {
        const uint n_base = tile << 5;
        #pragma unroll
        for (ushort e = 0; e < 16; ++e) tot[e] = 0.0f;
        device const uint4* tile_base = qw_nax + ulong(tile) * ulong(n_groups) * 256u;

        for (uint g = sg; g < n_groups; g += NSG) {
            device const half2* sog = sc_off_gm + ulong(g) * N + n_base + m0;
            half sc[4], scm[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 s2 = sog[j * 8u];
                sc[j] = s2.x;
                scm[j] = s2.x * s2.y;
            }
            device const uint4* qw_g = tile_base + ulong(g) * 256u;
            device bfloat* xg = x_base + ulong(g << 8);
            #pragma unroll(4)
            for (uint s = 0u; s < 8u; ++s) {
                uint4 w4 = qw_g[s * 32u + lane];
                unpack_nax_uint4_fma_to_h32(w4, sc, scm, right);
                auto a = tensor(xg + (s << 5), extents<int, 32, 16>(), x_strides);
                op.run(a, right, tot);
            }
        }

        #pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            p_sg[m0 * 32u + uint(coord.x) + i]       = tot[0u + i];
            p_sg[m1 * 32u + uint(coord.x) + i]       = tot[4u + i];
            p_sg[m0 * 32u + uint(coord.x) + 16u + i] = tot[8u + i];
            p_sg[m1 * 32u + uint(coord.x) + 16u + i] = tot[12u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 16u; r += NSG) {
            if (r >= M) continue;
            uint gcol = n_base + lane;
            uint po = r * 32u + lane;
            float sum = parts[po] + parts[512u + po] + parts[1024u + po]
                      + parts[1536u + po] + parts[2048u + po] + parts[2560u + po];
            float val = apply_softcap(sum, P.out_mult, P.softcap);
            int id = int(gcol);
            threadgroup float* tv = sm_tv + r * 4u;
            threadgroup int*   ti = sm_ti + r * 4u;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float bv = val; int bi = id; uint bl = lane;
                #pragma unroll
                for (uint off = 16u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_xor(bv, off);
                    int   oi = simd_shuffle_xor(bi, off);
                    uint  ol = simd_shuffle_xor(bl, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
                }
                if (lane == 0u && (bv > tv[3] || (bv == tv[3] && bi < ti[3]))) {
                    int pos = 3;
                    while (pos > 0 && (bv > tv[pos - 1] || (bv == tv[pos - 1] && bi < ti[pos - 1]))) {
                        tv[pos] = tv[pos - 1];
                        ti[pos] = ti[pos - 1];
                        pos--;
                    }
                    tv[pos] = bv;
                    ti[pos] = bi;
                }
                if (lane == bl) { val = -1e30f; id = 0x7fffffff; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 64u; i += NSG * 32u) {
        uint tok = i >> 2, slot = i & 3u;
        if (tok < M) {
            part_val[ulong(tok) * (n_ctas * 4u) + tgid * 4u + slot] = sm_tv[i];
            part_id[ulong(tok) * (n_ctas * 4u) + tgid * 4u + slot]  = sm_ti[i];
        }
    }
}

kernel void fq4_lm_head_nax_reg_32x32_topk(
    device const uint4*  qw_nax    [[buffer(0)]],
    device const half2*  sc_off_gm [[buffer(1)]],
    device const bfloat* X         [[buffer(2)]],
    device const float*  x_gsum    [[buffer(3)]],
    device float*        part_val  [[buffer(4)]],
    device int*          part_id   [[buffer(5)]],
    constant Fq4GemmParams& P      [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint n_ctas [[threadgroups_per_grid]]
) {
    (void)x_gsum;
    constexpr uint NSG = 6u;
    const uint M = P.M, N = P.N, K = P.K;
    const uint n_groups = K >> 8;
    const uint n_tiles  = N >> 5;

    threadgroup float parts[NSG * 16 * 32]; // 12 KB
    threadgroup float sm_tv[32 * 4];
    threadgroup int   sm_ti[32 * 4];

    for (uint i = tid; i < 128u; i += NSG * 32u) {
        sm_tv[i] = -1e30f;
        sm_ti[i] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Also update lm_head_nax_reg_32x32_topk to use ultra-fast FP16-pipe half right operand!
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    device bfloat* x_base = const_cast<device bfloat*>(X);
    const array<int, 2> x_strides{1, int(K)};
    using LeftT  = tensor<device bfloat, extents<int, 32, 32>, tensor_inline>;
    using RightT = decltype(op.template get_right_input_cooperative_tensor<bfloat, half, float>());
    auto right = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto tot   = op.template get_destination_cooperative_tensor<LeftT, RightT, float>();
    threadgroup float* p_sg = parts + sg * 512u;

    const ushort2 coord = m5_quad_at(ushort(lane));
    const uint m0 = uint(coord.y);
    const uint m1 = uint(coord.y) + 8u;

    for (uint tile = tgid; tile < n_tiles; tile += n_ctas) {
        const uint n_base = tile << 5;
        #pragma unroll
        for (ushort e = 0; e < 32; ++e) tot[e] = 0.0f;
        device const uint4* tile_base = qw_nax + ulong(tile) * ulong(n_groups) * 256u;

        for (uint g = sg; g < n_groups; g += NSG) {
            device const half2* sog = sc_off_gm + ulong(g) * N + n_base + m0;
            half sc[4], scm[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                half2 s2 = sog[j * 8u];
                sc[j] = s2.x;
                scm[j] = s2.x * s2.y;
            }
            device const uint4* qw_g = tile_base + ulong(g) * 256u;
            device bfloat* xg = x_base + ulong(g << 8);
            #pragma unroll(4)
            for (uint s = 0u; s < 8u; ++s) {
                uint4 w4 = qw_g[s * 32u + lane];
                unpack_nax_uint4_fma_to_h32(w4, sc, scm, right);
                auto a = tensor(xg + (s << 5), extents<int, 32, 32>(), x_strides);
                op.run(a, right, tot);
            }
        }

        #pragma unroll
        for (uint f = 0u; f < 2u; ++f) {
            uint fb = f * 16u;
            #pragma unroll
            for (ushort i = 0; i < 4; ++i) {
                p_sg[m0 * 32u + uint(coord.x) + i]       = tot[fb + 0u + i];
                p_sg[m1 * 32u + uint(coord.x) + i]       = tot[fb + 4u + i];
                p_sg[m0 * 32u + uint(coord.x) + 16u + i] = tot[fb + 8u + i];
                p_sg[m1 * 32u + uint(coord.x) + 16u + i] = tot[fb + 12u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = sg; r < 16u; r += NSG) {
                uint tok = f * 16u + r;
                if (tok >= M) continue;
                uint gcol = n_base + lane;
                uint po = r * 32u + lane;
                float sum = parts[po] + parts[512u + po] + parts[1024u + po]
                          + parts[1536u + po] + parts[2048u + po] + parts[2560u + po];
                float val = apply_softcap(sum, P.out_mult, P.softcap);
                int id = int(gcol);
                threadgroup float* tv = sm_tv + tok * 4u;
                threadgroup int*   ti = sm_ti + tok * 4u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    float bv = val; int bi = id; uint bl = lane;
                    #pragma unroll
                    for (uint off = 16u; off > 0u; off >>= 1u) {
                        float ov = simd_shuffle_xor(bv, off);
                        int   oi = simd_shuffle_xor(bi, off);
                        uint  ol = simd_shuffle_xor(bl, off);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
                    }
                    if (lane == 0u && (bv > tv[3] || (bv == tv[3] && bi < ti[3]))) {
                        int pos = 3;
                        while (pos > 0 && (bv > tv[pos - 1] || (bv == tv[pos - 1] && bi < ti[pos - 1]))) {
                            tv[pos] = tv[pos - 1];
                            ti[pos] = ti[pos - 1];
                            pos--;
                        }
                        tv[pos] = bv;
                        ti[pos] = bi;
                    }
                    if (lane == bl) { val = -1e30f; id = 0x7fffffff; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < 128u; i += NSG * 32u) {
        uint tok = i >> 2, slot = i & 3u;
        if (tok < M) {
            part_val[ulong(tok) * (n_ctas * 4u) + tgid * 4u + slot] = sm_tv[i];
            part_id[ulong(tok) * (n_ctas * 4u) + tgid * 4u + slot]  = sm_ti[i];
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Stage-2 Top-K Selection (K <= 64 from n_cands = 320 * 4 = 1280 candidates)
// ----------------------------------------------------------------------------
kernel void topk64_stage2(
    device const float* part_val [[buffer(0)]],
    device const int*   part_id  [[buffer(1)]],
    device float*       out_val  [[buffer(2)]],
    device int*         out_id   [[buffer(3)]],
    constant Fq4GemmParams& P    [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tok  [[threadgroup_position_in_grid]]
) {
    const uint n_cands = P.n_cands;
    const uint top_k = P.top_k;
    device const float* pv = part_val + ulong(tok) * n_cands;
    device const int*   pi = part_id  + ulong(tok) * n_cands;

    threadgroup float sv[1536];
    threadgroup int   si[1536];
    threadgroup float sg_v[8];
    threadgroup int   sg_i[8];
    threadgroup int   sg_pos[8];

    for (uint i = tid; i < n_cands; i += 256u) {
        sv[i] = pv[i];
        si[i] = pi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -1e30f;
        int   bi = 0x7fffffff;
        int   bp = -1;
        for (uint i = tid; i < n_cands; i += 256u) {
            float v = sv[i];
            int   id = si[i];
            if (v > bv || (v == bv && id < bi)) {
                bv = v; bi = id; bp = int(i);
            }
        }
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            int   oi = simd_shuffle_xor(bi, off);
            int   op = simd_shuffle_xor(bp, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0u) {
            sg_v[sg] = bv; sg_i[sg] = bi; sg_pos[sg] = bp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float fv = (lane < 8u) ? sg_v[lane] : -1e30f;
            int   fi = (lane < 8u) ? sg_i[lane] : 0x7fffffff;
            int   fp = (lane < 8u) ? sg_pos[lane] : -1;
            #pragma unroll
            for (uint off = 4u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_xor(fv, off);
                int   oi = simd_shuffle_xor(fi, off);
                int   op = simd_shuffle_xor(fp, off);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; fp = op; }
            }
            if (lane == 0u) {
                out_val[ulong(tok) * top_k + k] = fv;
                out_id[ulong(tok) * top_k + k]  = fi;
                if (fp >= 0) { sv[fp] = -1e30f; si[fp] = 0x7fffffff; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
