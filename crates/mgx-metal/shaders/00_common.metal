#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Precomputed NeoX RoPE inverse frequencies for theta = 500,000.0 (head_dim = 128 -> 64 pairs)
constant float c_rope_inv_freq_500k[64] = {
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

inline float rope_inv_freq(uint half_d, float theta) {
    return (theta == 500000.0f) ? c_rope_inv_freq_500k[half_d] : pow(theta, -float(half_d) / 64.0f);
}

struct NormParams {
    uint  H;
    uint  M;
    float eps0;
    float eps1;
    uint  has_next_norm;
    uint  norm_last_only;
    float cvec_scale;
};

// Parameter-free RMSNorm on BF16 token embeddings: x = bf16(x * rsqrt(mean(x^2) + eps))
// Grid: (M, 1, 1), TG: (256, 1, 1)
kernel void embed_norm_bf16(
    device bfloat*       x [[buffer(0)]],
    constant NormParams& P [[buffer(1)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    device bfloat* row = x + ulong(tgid) * H;
    const uint n4 = H >> 2;
    float ss = 0.0f;
    for (uint v = tid; v < n4; v += 256u) {
        float4 fv = float4(reinterpret_cast<device const bfloat4*>(row)[v]);
        ss += dot(fv, fv);
    }
    ss = simd_sum(ss);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? smem[lane] : 0.0f;
    tot = simd_sum(tot);
    float inv = rsqrt(tot / float(H) + P.eps0);
    for (uint v = tid; v < n4; v += 256u) {
        float4 fv = float4(reinterpret_cast<device const bfloat4*>(row)[v]);
        reinterpret_cast<device bfloat4*>(row)[v] = bfloat4(fv * inv);
    }
}

// Weighted RMSNorm BF16 -> BF16 + group-256 float sum `x_gsum[M, H/256]`!
// Grid: (M, 1, 1), TG: (256, 1, 1) (8 SGs)
kernel void rmsnorm_bf16_gsum(
    device const bfloat* x      [[buffer(0)]],
    device const float*  w      [[buffer(1)]],
    device bfloat*       y      [[buffer(2)]],
    device float*        x_gsum [[buffer(3)]],
    constant NormParams& P      [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint n_groups = H >> 8;
    device const bfloat* xrow = x + ulong(tgid) * H;
    device bfloat*       yrow = y + ulong(tgid) * H;
    device float*        gs   = x_gsum + ulong(tgid) * n_groups;

    const uint n4 = H >> 2;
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
    float inv = rsqrt(tot / float(H) + P.eps0);

    // Each SG owns one 256-element group -> 32 lanes x 8 elems = 256 elems!
    for (uint g = sg; g < n_groups; g += 8u) {
        uint base = (g << 8) + (lane << 3);
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xrow + base));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xrow + base + 4u));
        float4 w0 = *reinterpret_cast<device const float4*>(w + base);
        float4 w1 = *reinterpret_cast<device const float4*>(w + base + 4u);
        bfloat4 y0 = bfloat4(x0 * inv * w0);
        bfloat4 y1 = bfloat4(x1 * inv * w1);
        *reinterpret_cast<device bfloat4*>(yrow + base)      = y0;
        *reinterpret_cast<device bfloat4*>(yrow + base + 4u) = y1;
        float4 fy0 = float4(y0);
        float4 fy1 = float4(y1);
        float gsum = simd_sum((fy0.x + fy0.y + fy0.z + fy0.w) + (fy1.x + fy1.y + fy1.z + fy1.w));
        if (lane == 0u) gs[g] = gsum;
    }
}

// FUSED PostNorm(sub_out) + Residual -> h_res (+ optional orthogonal cvec projection) AND Next PreNorm(h_res) -> x_norm + x_gsum!
// Eliminates 104 full-chip GPU barriers per forward step on M5 Ultra!
// When P.cvec_scale == 0.0f: zero extra memory reads, 100% bit-exact to stock.
// When P.cvec_scale != 0.0f: projects out unit direction v (`h -= (scale * dot(h, v)) * v`) before next PreNorm.
// Grid: (M, 1, 1), TG: (256, 1, 1) (8 SGs)
kernel void postnorm_res_prenorm_gsum(
    device bfloat*       h_res     [[buffer(0)]],
    device const bfloat* sub_out   [[buffer(1)]],
    device const float*  post_w    [[buffer(2)]],
    device const float*  next_w    [[buffer(3)]],
    device bfloat*       x_norm    [[buffer(4)]],
    device float*        x_gsum    [[buffer(5)]],
    constant NormParams& P         [[buffer(6)]],
    device const float*  cvec_dir  [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    const uint H = P.H;
    const uint n4 = H >> 2;
    const uint n_groups = H >> 8;
    device bfloat*       rrow = h_res + ulong(tgid) * H;
    device const bfloat* srow = sub_out + ulong(tgid) * H;

    threadgroup float smem_post[8];
    threadgroup float smem_dot[8];
    threadgroup float smem_pre[8];

    // Pass 1: RMS of sub_out
    float ss_post = 0.0f;
    for (uint v = tid; v < n4; v += 256u) {
        float4 sv = float4(reinterpret_cast<device const bfloat4*>(srow)[v]);
        ss_post += dot(sv, sv);
    }
    ss_post = simd_sum(ss_post);
    if (lane == 0u) smem_post[sg] = ss_post;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_post = (lane < 8u) ? smem_post[lane] : 0.0f;
    tot_post = simd_sum(tot_post);
    float inv_post = rsqrt(tot_post / float(H) + P.eps0);

    // Pass 2: Apply post_w, add to residual, write h_res; accumulate ss_pre (or dot_v if cvec active)
    float ss_pre = 0.0f;
    if (P.cvec_scale == 0.0f) {
        for (uint v = tid; v < n4; v += 256u) {
            float4 sv = float4(reinterpret_cast<device const bfloat4*>(srow)[v]);
            float4 pw = reinterpret_cast<device const float4*>(post_w)[v];
            float4 rv = float4(reinterpret_cast<device const bfloat4*>(rrow)[v]);
            bfloat4 normed = bfloat4(sv * inv_post * pw);
            bfloat4 rnew   = bfloat4(rv + float4(normed));
            reinterpret_cast<device bfloat4*>(rrow)[v] = rnew;
            float4 fr = float4(rnew);
            ss_pre += dot(fr, fr);
        }
    } else {
        float dot_v = 0.0f;
        for (uint v = tid; v < n4; v += 256u) {
            float4 sv = float4(reinterpret_cast<device const bfloat4*>(srow)[v]);
            float4 pw = reinterpret_cast<device const float4*>(post_w)[v];
            float4 rv = float4(reinterpret_cast<device const bfloat4*>(rrow)[v]);
            float4 dv = reinterpret_cast<device const float4*>(cvec_dir)[v];
            bfloat4 normed = bfloat4(sv * inv_post * pw);
            bfloat4 rnew   = bfloat4(rv + float4(normed));
            reinterpret_cast<device bfloat4*>(rrow)[v] = rnew;
            dot_v += dot(float4(rnew), dv);
        }
        dot_v = simd_sum(dot_v);
        if (lane == 0u) smem_dot[sg] = dot_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_dot = (lane < 8u) ? smem_dot[lane] : 0.0f;
        tot_dot = simd_sum(tot_dot);
        float proj = P.cvec_scale * tot_dot;

        for (uint v = tid; v < n4; v += 256u) {
            float4 rv = float4(reinterpret_cast<device const bfloat4*>(rrow)[v]);
            float4 dv = reinterpret_cast<device const float4*>(cvec_dir)[v];
            bfloat4 rproj = bfloat4(rv - proj * dv);
            reinterpret_cast<device bfloat4*>(rrow)[v] = rproj;
            float4 fr = float4(rproj);
            ss_pre += dot(fr, fr);
        }
    }

    if (!P.has_next_norm) return;
    if (P.norm_last_only && tgid != (P.M - 1u)) return;
    uint out_t = P.norm_last_only ? 0u : tgid;

    ss_pre = simd_sum(ss_pre);
    if (lane == 0u) smem_pre[sg] = ss_pre;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_pre = (lane < 8u) ? smem_pre[lane] : 0.0f;
    tot_pre = simd_sum(tot_pre);
    float inv_pre = rsqrt(tot_pre / float(H) + P.eps1);

    // Pass 3: Next PreNorm + group-256 float sum (reading updated rrow from L1!)
    device bfloat* yrow = x_norm + ulong(out_t) * H;
    device float*  gs   = x_gsum + ulong(out_t) * n_groups;
    for (uint g = sg; g < n_groups; g += 8u) {
        uint base = (g << 8) + (lane << 3);
        float4 r0 = float4(*reinterpret_cast<device const bfloat4*>(rrow + base));
        float4 r1 = float4(*reinterpret_cast<device const bfloat4*>(rrow + base + 4u));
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

struct SwiGluParams {
    uint I_half;
};

// Single-pass vectorized SwiGLU + group-256 float sum (ZERO SMEM needed!)
// Parallelized across 6 TGs per token (8 groups/TG -> 96 TGs at M=16 saturates all 80 M5 Ultra cores!)
// Grid: (ceil((I_half/256)/8), M, 1), TG: (256, 1, 1) (8 SGs = 8 groups of 256!)
kernel void swiglu_bf16_gsum(
    device const bfloat* gu     [[buffer(0)]],
    device bfloat*       y      [[buffer(1)]],
    device float*        x_gsum [[buffer(2)]],
    constant SwiGluParams& P    [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint I = P.I_half;
    const uint n_groups = I >> 8;
    const uint g = tg.x * 8u + sg;
    if (g >= n_groups) return;
    const uint m = tg.y;
    device const bfloat* grow = gu + ulong(m) * (2u * I);
    device const bfloat* urow = grow + I;
    device bfloat*       yrow = y + ulong(m) * I;
    device float*        gs   = x_gsum + ulong(m) * n_groups;

    uint base = (g << 8) + (lane << 3);
    float4 g0 = float4(*reinterpret_cast<device const bfloat4*>(grow + base));
    float4 g1 = float4(*reinterpret_cast<device const bfloat4*>(grow + base + 4u));
    float4 u0 = float4(*reinterpret_cast<device const bfloat4*>(urow + base));
    float4 u1 = float4(*reinterpret_cast<device const bfloat4*>(urow + base + 4u));
    float4 s0 = (g0 / (1.0f + exp(-g0))) * u0;
    float4 s1 = (g1 / (1.0f + exp(-g1))) * u1;
    bfloat4 y0 = bfloat4(s0);
    bfloat4 y1 = bfloat4(s1);
    *reinterpret_cast<device bfloat4*>(yrow + base)      = y0;
    *reinterpret_cast<device bfloat4*>(yrow + base + 4u) = y1;
    float4 fy0 = float4(y0);
    float4 fy1 = float4(y1);
    float gsum = simd_sum((fy0.x + fy0.y + fy0.z + fy0.w) + (fy1.x + fy1.y + fy1.z + fy1.w));
    if (lane == 0u) gs[g] = gsum;
}

struct TapParams {
    uint H;
    uint tap_idx;
};

// Copy target hidden state h[M, H] into tap_buf[M, 5*H] at slot `tap_idx`.
// Grid: (ceil(H/1024), M, 1), TG: (256, 1, 1)
kernel void capture_tap_bf16(
    device const bfloat* h    [[buffer(0)]],
    device bfloat*       taps [[buffer(1)]],
    constant TapParams&  P    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint v = gid.x;
    uint t = gid.y;
    uint n4 = P.H >> 2;
    if (v < n4) {
        device const bfloat4* src = reinterpret_cast<device const bfloat4*>(h + ulong(t) * P.H);
        device bfloat4*       dst = reinterpret_cast<device bfloat4*>(taps + (ulong(t) * 5u + P.tap_idx) * P.H);
        dst[v] = src[v];
    }
}

struct CompactParams {
    uint H;
    uint path_len;
    uint block_start;
    uint n_kv;
    uint ring_cap;
    uint is_sliding;
};

// Compact Verify-16 Tree accepted path taps in-place inside tap_buf[16, 5*H].
// Grid: (ceil(5*H/1024), 1, 1), TG: (256, 1, 1)
kernel void compact_tree_taps(
    device bfloat*           taps       [[buffer(0)]],
    device const int*        path_nodes [[buffer(1)]],
    constant CompactParams&  P          [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = (5u * P.H) >> 2;
    if (gid >= n4) return;
    for (uint i = 1u; i < P.path_len; ++i) {
        uint src_idx = uint(path_nodes[i]);
        if (src_idx == i) continue;
        device const bfloat4* src = reinterpret_cast<device const bfloat4*>(taps + ulong(src_idx) * 5u * P.H);
        device bfloat4*       dst = reinterpret_cast<device bfloat4*>(taps + ulong(i) * 5u * P.H);
        dst[gid] = src[gid];
    }
}

// Compact Verify-16 Tree accepted path KV entries in-place (BF16 K & V).
// Grid: (n_kv, 1, 1), TG: (128, 1, 1)
kernel void compact_tree_kv_bf16(
    device bfloat*           k_cache    [[buffer(0)]],
    device bfloat*           v_cache    [[buffer(1)]],
    device const int*        path_nodes [[buffer(2)]],
    constant CompactParams&  P          [[buffer(3)]],
    uint kvh [[threadgroup_position_in_grid]],
    uint d   [[thread_index_in_threadgroup]]
) {
    for (uint i = 1u; i < P.path_len; ++i) {
        uint src_node = uint(path_nodes[i]);
        if (src_node == i) continue;
        uint sp = P.block_start + src_node;
        uint dp = P.block_start + i;
        if (P.is_sliding) {
            sp &= (P.ring_cap - 1u);
            dp &= (P.ring_cap - 1u);
        }
        ulong soff = (ulong(sp) * P.n_kv + kvh) * 128u + d;
        ulong doff = (ulong(dp) * P.n_kv + kvh) * 128u + d;
        k_cache[doff] = k_cache[soff];
        v_cache[doff] = v_cache[soff];
    }
}
