// RDNA3 (gfx1100) optimization kernels for Qwen4-35B-A3B:
//   - XTX_Q4_HC_F16:      FP16 Hyper-Connection residual stream R in prefill (vectorized 16B loads/stores)
//   - XTX_Q4_MOE_PERSIST: Adaptive multi-BM (128/64) LPT persistent work-stealing MoE WMMA GEMM
//   - XTX_Q4_IDX_WMMA:    WMMA FP16 Split-Score Prefill Indexer
//   - XTX_Q4_FDXFUSE:     Fused single-pass sparse prefill attention
//   - XTX_Q4_GDN_PRE8H:   Balanced 8-token/WG FP16 GDN pre-conv + L2-norm
//   - XTX_Q4_MOE_LPT:     LPT descending-size persistent MoE tile scan
#include "lib/qtypes.h"

#define B4_D 2048
#define B4_HC 4
#define B4_HD (B4_HC * B4_D)
#define B4_LI 384

typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 h16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2v __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f32x8 wmma(const h16x16 & a, const h16x16 & b, const f32x8 & c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
template <int O> static __device__ __forceinline__ int xshf(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(v, v, 0x160 + O, 0xf, 0xf, false);
}
template <int O> static __device__ __forceinline__ float xshf(float v) { return __int_as_float(xshf<O>(__float_as_int(v))); }
static __device__ __forceinline__ float warp_sum(float v) {
    v += xshf<16>(v); v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
template <int NT>
static __device__ __forceinline__ float block_sum(float v, float * red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += red[i];
    return s;
}
static __device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
static __device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
static __device__ __forceinline__ _Float16 sat_h(float v) { return (_Float16) __builtin_amdgcn_fmed3f(v, -65504.f, 65504.f); }
static __device__ __forceinline__ uint32_t hu(h2v v) { return __builtin_bit_cast(uint32_t, v); }
static __device__ __forceinline__ h2v uh(uint32_t v) { return __builtin_bit_cast(h2v, v); }
static __device__ __forceinline__ uint32_t mag_lo(uint32_t w) { return __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u); }
static __device__ __forceinline__ uint32_t mag_hi(uint32_t w) { return __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u); }
static __device__ __forceinline__ uint32_t mulh2(h2v x, float s) {
    return hu(h2v{(_Float16)((float) x[0] * s), (_Float16)((float) x[1] * s)});
}
static __device__ __forceinline__ h2v h2s(float v) { const _Float16 h = (_Float16) v; return h2v{h, h}; }
static __device__ __forceinline__ int b4_tok(int tok, int nv, unsigned * err) {
    if ((unsigned) tok < (unsigned) nv) return tok;
    if (err) atomicOr(err, 1u);
    return 0;
}
static __device__ __forceinline__ void ld_h8(const _Float16 * p, float out[8]) {
    const uint4 v = *(const uint4 *) p;
    const h2v h0 = uh(v.x), h1 = uh(v.y), h2 = uh(v.z), h3 = uh(v.w);
    out[0] = (float) h0[0]; out[1] = (float) h0[1];
    out[2] = (float) h1[0]; out[3] = (float) h1[1];
    out[4] = (float) h2[0]; out[5] = (float) h2[1];
    out[6] = (float) h3[0]; out[7] = (float) h3[1];
}
static __device__ __forceinline__ void st_h8(_Float16 * p, const float in[8]) {
    uint4 v;
    v.x = hu(h2v{sat_h(in[0]), sat_h(in[1])});
    v.y = hu(h2v{sat_h(in[2]), sat_h(in[3])});
    v.z = hu(h2v{sat_h(in[4]), sat_h(in[5])});
    v.w = hu(h2v{sat_h(in[6]), sat_h(in[7])});
    *(uint4 *) p = v;
}
static __device__ __forceinline__ void ld_f8(const float * p, float out[8]) {
    const float4 a = *(const float4 *) p;
    const float4 b = *(const float4 *)(p + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
static __device__ __forceinline__ void st_f8(float * p, const float in[8]) {
    *(float4 *) p = make_float4(in[0], in[1], in[2], in[3]);
    *(float4 *)(p + 4) = make_float4(in[4], in[5], in[6], in[7]);
}

// ============================================================================
// BLOCK 1: FP16 Hyper-Connection Residual Stream R in Prefill (XTX_Q4_HC_F16)
// ============================================================================

// R_h[t][s][0..2048) = 4 copies of token_embd[tok[t]] in f16. grid T x 64
extern "C" __global__ void __launch_bounds__(64) q4b_embed_rh(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        _Float16 * __restrict__ R, int nv, unsigned * err) {
    const int g = threadIdx.x, t = blockIdx.x;
    const uint8_t * row = W + (long long) b4_tok(tok[t], nv, err) * (B4_D / 32) * T_IQ4_NL::BYTES;
    float o[32];
    T_IQ4_NL::deq(row + g * T_IQ4_NL::BYTES, 0, o);
    uint4 p0, p1, p2, p3;
    p0 = make_uint4(hu(h2v{sat_h(o[0]), sat_h(o[1])}), hu(h2v{sat_h(o[2]), sat_h(o[3])}),
                    hu(h2v{sat_h(o[4]), sat_h(o[5])}), hu(h2v{sat_h(o[6]), sat_h(o[7])}));
    p1 = make_uint4(hu(h2v{sat_h(o[8]), sat_h(o[9])}), hu(h2v{sat_h(o[10]), sat_h(o[11])}),
                    hu(h2v{sat_h(o[12]), sat_h(o[13])}), hu(h2v{sat_h(o[14]), sat_h(o[15])}));
    p2 = make_uint4(hu(h2v{sat_h(o[16]), sat_h(o[17])}), hu(h2v{sat_h(o[18]), sat_h(o[19])}),
                    hu(h2v{sat_h(o[20]), sat_h(o[21])}), hu(h2v{sat_h(o[22]), sat_h(o[23])}));
    p3 = make_uint4(hu(h2v{sat_h(o[24]), sat_h(o[25])}), hu(h2v{sat_h(o[26]), sat_h(o[27])}),
                    hu(h2v{sat_h(o[28]), sat_h(o[29])}), hu(h2v{sat_h(o[30]), sat_h(o[31])}));
    _Float16 * Rt = R + (long long) t * B4_HD;
#pragma unroll
    for (int s = 0; s < B4_HC; ++s) {
        uint4 * dst = (uint4 *)(Rt + s * B4_D + g * 32);
        dst[0] = p0; dst[1] = p1; dst[2] = p2; dst[3] = p3;
    }
}

// Convert n elements from _Float16 -> float (used for head & vb.pend rows). grid ceil(n/2048) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_h2f(const _Float16 * __restrict__ src, float * __restrict__ dst, int n) {
    const int base = (blockIdx.x * 256 + threadIdx.x) * 8;
    if (base >= n) return;
    float v[8];
    ld_h8(src + base, v);
    st_f8(dst + base, v);
}

// Vectorized q4b_hc_pre for modes 0 / 1 (and 9 fallback) on _Float16 R. grid (T, 4) x 256
// Thread tid owns 8 contiguous elements i0 = tid * 8 .. tid * 8 + 7 (16B coalesced load/store!)
extern "C" __global__ void __launch_bounds__(256) q4b_hc_pre_rh(_Float16 * __restrict__ R, int mode, const float * __restrict__ ya,
        const float * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const int i0 = tid * 8;
    _Float16 * Rs = R + (long long) t * B4_HD + s * B4_D + i0;
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * B4_LI + 256 + s] * (1.f / B4_HC)) : 1.f;
    float v[8];
    ld_h8(Rs, v);
    if (mode == 1) {
        float yv[8];
        ld_f8(ya + (long long) t * B4_D + i0, yv);
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += yv[r] * ws;
    } else if (mode == 9) {
        float o[8] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int pk = pos_of[t * 8 + k];
            const float wk = wts[t * 9 + k];
            float yk[8];
            ld_f8(yd + (long long) pk * B4_D + i0, yk);
#pragma unroll
            for (int r = 0; r < 8; ++r) o[r] += wk * yk[r];
        }
        const float w8 = wts[t * 9 + 8];
        float ys[8];
        ld_f8(ysh + (long long) t * B4_D + i0, ys);
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += (o[r] + w8 * ys[r]) * ws;
    }
    if (mode != 0) st_h8(Rs, v);
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) ss += v[r] * v[r];
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / B4_D + eps);
    if (tid == 0) scs[t * B4_HC + s] = sc;
    if (!xn16) return;
    float wv[8], out[8];
    ld_f8(nw + s * B4_D + i0, wv);
#pragma unroll
    for (int r = 0; r < 8; ++r) out[r] = v[r] * sc * wv[r];
    st_h8(xn16 + (long long) t * B4_HD + s * B4_D + i0, out);
}

// Vectorized token-major q4b_hc_pre4w on _Float16 R (Y16 = false: f32 yd/ysh; Y16 = true: f16 yd/ysh). grid T x 1024
template <bool Y16>
static __device__ __forceinline__ void q4b_hc_pre4w_rh_impl(_Float16 * __restrict__ R, int mode, const float * __restrict__ ya,
        const void * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const void * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    const int i0 = tid * 8;
    _Float16 * Rs = R + (long long) t * B4_HD + s * B4_D + i0;
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * B4_LI + 256 + s] * (1.f / B4_HC)) : 1.f;
    float v[8];
    ld_h8(Rs, v);
    if (mode == 1) {
        float yv[8];
        ld_f8(ya + (long long) t * B4_D + i0, yv);
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += yv[r] * ws;
    } else if (mode == 9) {
        float o[8] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int pk = pos_of[t * 8 + k];
            const float wk = wts[t * 9 + k];
            float yk[8];
            if constexpr (Y16) ld_h8((const _Float16 *) yd + (long long) pk * B4_D + i0, yk);
            else ld_f8((const float *) yd + (long long) pk * B4_D + i0, yk);
#pragma unroll
            for (int r = 0; r < 8; ++r) o[r] += wk * yk[r];
        }
        const float w8 = wts[t * 9 + 8];
        float ys[8];
        if constexpr (Y16) ld_h8((const _Float16 *) ysh + (long long) t * B4_D + i0, ys);
        else ld_f8((const float *) ysh + (long long) t * B4_D + i0, ys);
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] += (o[r] + w8 * ys[r]) * ws;
    }
    if (mode != 0) st_h8(Rs, v);
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) ss += v[r] * v[r];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[8 * s + i];
    const float sc = 1.f / sqrtf(sum / B4_D + eps);
    if (tid == 0) scs[t * B4_HC + s] = sc;
    if (!xn16) return;
    float wv[8], out[8];
    ld_f8(nw + s * B4_D + i0, wv);
#pragma unroll
    for (int r = 0; r < 8; ++r) out[r] = v[r] * sc * wv[r];
    st_h8(xn16 + (long long) t * B4_HD + s * B4_D + i0, out);
}
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4w_rh(_Float16 * __restrict__ R, int mode, const float * __restrict__ ya,
        const float * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    q4b_hc_pre4w_rh_impl<false>(R, mode, ya, yd, pos_of, wts, ysh, li, nw, scs, xn16, eps);
}
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4w_rh_h(_Float16 * __restrict__ R, int mode, const float * __restrict__ ya,
        const _Float16 * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const _Float16 * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    q4b_hc_pre4w_rh_impl<true>(R, mode, ya, yd, pos_of, wts, ysh, li, nw, scs, xn16, eps);
}

// Vectorized q4b_mix4 on _Float16 R (G16 = false: f32 gate; G16 = true: f16 gate). grid T x 256
template <bool G16>
static __device__ __forceinline__ void q4b_mix4_rh_impl(const _Float16 * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const void * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    const int t = blockIdx.x, d0 = threadIdx.x * 8;
    const _Float16 * Rt = R + (long long) t * B4_HD + d0;
    const float sc0 = scs[t * B4_HC], sc1 = scs[t * B4_HC + 1], sc2 = scs[t * B4_HC + 2], sc3 = scs[t * B4_HC + 3];
    const float scs_l[4] = {sc0, sc1, sc2, sc3};
    float m[8] = {};
#pragma unroll
    for (int s = 0; s < B4_HC; ++s) {
        float rv[8], gv[8], wv[8];
        ld_h8(Rt + s * B4_D, rv);
        if constexpr (G16) ld_h8((const _Float16 *) gate + (long long) t * B4_HD + s * B4_D + d0, gv);
        else ld_f8((const float *) gate + (long long) t * B4_HD + s * B4_D + d0, gv);
        ld_f8(nw + s * B4_D + d0, wv);
        const float scs_s = scs_l[s];
#pragma unroll
        for (int r = 0; r < 8; ++r) m[r] += rv[r] * scs_s * wv[r] * sigm(gv[r]);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) m[r] *= (1.f / B4_HC);
    st_f8(mf + (long long) t * B4_D + d0, m);
    st_h8(m16 + (long long) t * B4_D + d0, m);
}
extern "C" __global__ void __launch_bounds__(256) q4b_mix4_rh(const _Float16 * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const float * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    q4b_mix4_rh_impl<false>(R, scs, nw, gate, mf, m16);
}
extern "C" __global__ void __launch_bounds__(256) q4b_mix4_rh_h(const _Float16 * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const _Float16 * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    q4b_mix4_rh_impl<true>(R, scs, nw, gate, mf, m16);
}

// PLE batched kernels on _Float16 R
extern "C" __global__ void __launch_bounds__(256) q4b_ple_a_rh(_Float16 * __restrict__ R, const float * __restrict__ kv,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ nc, float * __restrict__ xs, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    _Float16 * Rs = R + (long long) t * B4_HD + s * B4_D;
    const float * kvt = kv + (long long) t * (B4_HD + B4_D);
    float k[8], q[8];
    float kss = 0.f, qss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        k[r] = kvt[s * B4_D + i]; q[r] = (float) Rs[i];
        kss += k[r] * k[r]; qss += q[r] * q[r];
    }
    kss = block_sum<256>(kss, red);
    qss = block_sum<256>(qss, red);
    const float ks = 1.f / sqrtf(kss / B4_D + eps), qs = 1.f / sqrtf(qss / B4_D + eps);
    float dot = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * B4_D + tid + 256 * r;
        dot += (k[r] * ks * nk[i]) * (q[r] * qs * nq[i]);
    }
    dot = block_sum<256>(dot, red);
    const float sc = dot * (1.f / sqrtf((float) B4_D));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
    const float g = sigm(sg * mag);
    float gv[8];
    float gss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) { gv[r] = kvt[B4_HD + tid + 256 * r] * g; gss += gv[r] * gv[r]; }
    gss = block_sum<256>(gss, red);
    const float gs = 1.f / sqrtf(gss / B4_D + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * B4_D + tid + 256 * r;
        xs[(long long) t * B4_HD + i] = gv[r] * gs * nc[i];
        Rs[tid + 256 * r] = sat_h(q[r] + gv[r]);
    }
}
extern "C" __global__ void __launch_bounds__(256) q4b_ple_conv_rh(_Float16 * __restrict__ R, const float * __restrict__ xs,
        const float * __restrict__ ring, const __half * __restrict__ cw, const int * __restrict__ posp) {
    const int t = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = posp[0];
    const __half * w = cw + 4 * i;
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 9 + 3 * d;
        const float x = tt >= 0 ? xs[(long long) tt * B4_HD + i] : ring[(long long)((pos0 + tt) & 15) * B4_HD + i];
        acc += __half2float(w[d]) * x;
    }
    const long long idx = (long long) t * B4_HD + i;
    R[idx] = sat_h((float) R[idx] + silu(acc));
}

// MTP prefill ingest input reading _Float16 R for t > 0 (and float h0 = vb.pend for t == 0). grid T x 256
extern "C" __global__ void __launch_bounds__(256) q4b_mtp_in_rh(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        const float * __restrict__ h0, const _Float16 * __restrict__ R, const float * __restrict__ enorm, const float * __restrict__ hnorm,
        float eps, _Float16 * __restrict__ x16, int nv, unsigned * err) {
    __shared__ float red[32];
    __shared__ float e[B4_D];
    const int t = blockIdx.x, tid = threadIdx.x;
    const _Float16 * hr16 = t > 0 ? R + (long long)(t - 1) * B4_HD : nullptr;
    const uint8_t * row = W + (long long) b4_tok(tok[t], nv, err) * (B4_D / 32) * T_IQ4_NL::BYTES;
    if (tid < 64) {
        float o[32];
        T_IQ4_NL::deq(row + tid * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
        for (int i = 0; i < 32; ++i) e[tid * 32 + i] = o[i];
    }
    __syncthreads();
    float ess = 0.f, hss = 0.f;
    for (int i = tid; i < B4_D; i += 256) ess += e[i] * e[i];
    if (t == 0) {
        for (int i = tid; i < B4_HD; i += 256) hss += h0[i] * h0[i];
    } else {
        for (int i = tid; i < B4_HD; i += 256) { const float v = (float) hr16[i]; hss += v * v; }
    }
    ess = block_sum<256>(ess, red);
    hss = block_sum<256>(hss, red);
    const float es = 1.f / sqrtf(ess / B4_D + eps), hs = 1.f / sqrtf(hss / B4_HD + eps);
    for (int s = 0; s < B4_HC; ++s) {
        _Float16 * dst = x16 + ((long long) t * B4_HC + s) * 2 * B4_D;
        for (int i = tid; i < 2 * B4_D; i += 256) {
            if (i < B4_D) dst[i] = (_Float16)(e[i] * es * enorm[i]);
            else {
                const int idx = s * B4_D + i - B4_D;
                const float hv = t == 0 ? h0[idx] : (float) hr16[idx];
                dst[i] = (_Float16)(hv * hs * hnorm[idx]);
            }
        }
    }
}

// ============================================================================
// Persistent MoE WMMA helpers: LDS dequant tables + Raw GGUF split loaders
// ============================================================================

#define B4_GBK 64
#define B4_GLDK (B4_GBK + 8)

// LDS table initialisers matching prefill.hip FDQ<T> bit-for-bit
template <class T> struct B4Tab { static constexpr int LT = 0; static __device__ __forceinline__ void init(uint4 *, int) {} };
template <> struct B4Tab<T_IQ3_XXS> {
    static constexpr int LT = 256;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
        const uint32_t g = iq3xxs_grid[tid];
        ((uint2 *) tab)[tid] = make_uint2(hu(h2v{(_Float16)(g & 0xFF), (_Float16)((g >> 8) & 0xFF)}),
                                          hu(h2v{(_Float16)((g >> 16) & 0xFF), (_Float16)(g >> 24)}));
        if (tid < 128) {
            const uint32_t sg = ksigns_iq2xs[tid];
            uint32_t m[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) m[i] = (((sg >> (2 * i)) & 1) << 15) | (((sg >> (2 * i + 1)) & 1) << 31);
            tab[128 + tid] = make_uint4(m[0], m[1], m[2], m[3]);
        }
    }
};
template <> struct B4Tab<T_IQ3_S> {
    static constexpr int LT = 264;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t g = iq3s_grid[tid + 256 * h];
            ((uint2 *) tab)[tid + 256 * h] = make_uint2(hu(h2v{(_Float16)(g & 0xFF), (_Float16)((g >> 8) & 0xFF)}),
                                                        hu(h2v{(_Float16)((g >> 16) & 0xFF), (_Float16)(g >> 24)}));
        }
        if (tid < 16) ((uint2 *)(tab + 256))[tid] = make_uint2(((tid & 1) << 15) | (((tid >> 1) & 1) << 31),
                                                               (((tid >> 2) & 1) << 15) | (((tid >> 3) & 1) << 31));
    }
};
template <> struct B4Tab<T_IQ4_XS> {
    static constexpr int LT = 64;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
        ((uint32_t *) tab)[tid] = hu(h2v{(_Float16) kvalues_iq4nl[tid & 0xF], (_Float16) kvalues_iq4nl[tid >> 4]});
    }
};

// Raw GGUF split loaders (identical to prefill.hip FDS<T>, used by Block 3 when REPACK is off)
template <class T> struct RawL { static constexpr bool IS_RP = false; };
template <> struct RawL<T_Q8_0> {
    static constexpr bool IS_RP = false;
    struct R { u32x4e q0, q1; uint32_t d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int) { return R{WLD(u32x4e, b + 2), WLD(u32x4e, b + 18), ld32(b)}; }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 *) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, c = h2s(1152.f);
        const uint32_t q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = q[j] ^ 0x80808080u;
            o[2 * j] = hu((uh(mag_lo(w)) - c) * d2);
            o[2 * j + 1] = hu((uh(mag_hi(w)) - c) * d2);
        }
    }
};
template <> struct RawL<T_Q6_K> {
    static constexpr bool IS_RP = false;
    struct R { u32x4e l0, l1, g0, g1; uint32_t sc, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int c) {
        const int ip = c / 4, k = c % 4;
        return R{WLD(u32x4e, b + 64*ip + 32*(k & 1)), WLD(u32x4e, b + 64*ip + 32*(k & 1) + 16), WLD(u32x4e, b + 128 + 32*ip),
                 WLD(u32x4e, b + 128 + 32*ip + 16), ld32(b + 192 + 8*ip + 2*k), ld32(b + 206)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
        const int k = c % 4;
        const float d = h2f(r.d >> 16);
        const float dl0 = d * (float)(int8_t)(r.sc & 0xFF), dl1 = d * (float)(int8_t)((r.sc >> 8) & 0xFF);
        const uint32_t L[8] = {r.l0.x, r.l0.y, r.l0.z, r.l0.w, r.l1.x, r.l1.y, r.l1.z, r.l1.w};
        const uint32_t H[8] = {r.g0.x, r.g0.y, r.g0.z, r.g0.w, r.g1.x, r.g1.y, r.g1.z, r.g1.w};
        const int ls = (k & 2) ? 4 : 0, hs = 2 * k;
        const h2v cc = h2s(1056.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = ((L[j] >> ls) & 0x0F0F0F0Fu) | (((H[j] >> hs) & 0x03030303u) << 4);
            const float dl = j < 4 ? dl0 : dl1;
            o[2 * j] = mulh2(uh(mag_lo(q)) - cc, dl);
            o[2 * j + 1] = mulh2(uh(mag_hi(q)) - cc, dl);
        }
    }
};
template <> struct RawL<T_IQ3_XXS> {
    static constexpr bool IS_RP = false;
    struct R { uint2 q; uint32_t aux, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int ib) { return R{ld64(b + 2 + 8*ib), ld32(b + 66 + 4*ib), ld32(b)}; }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint4 * st = tab + 128;
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, f2 = h2s((float)(2 * (r.aux >> 28) + 1) * 0.25f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? r.q.x : r.q.y;
            const uint2 g1 = gt[(qw >> (16*(l & 1))) & 0xFF], g2 = gt[(qw >> (16*(l & 1) + 8)) & 0xFF];
            const uint4 sm = st[(r.aux >> (7*l)) & 127];
            o[4*l + 0] = hu(uh(g1.x ^ sm.x) * f2 * d2);
            o[4*l + 1] = hu(uh(g1.y ^ sm.y) * f2 * d2);
            o[4*l + 2] = hu(uh(g2.x ^ sm.z) * f2 * d2);
            o[4*l + 3] = hu(uh(g2.y ^ sm.w) * f2 * d2);
        }
    }
};
template <> struct RawL<T_IQ3_S> {
    static constexpr bool IS_RP = false;
    struct R { uint2 q; uint32_t qh, sg, sc, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int ib) {
        return R{ld64(b + 2 + 8*ib), b[66 + ib], ld32(b + 74 + 4*ib), b[106 + ib/2], ld32(b)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint2 * sn = (const uint2 *)(tab + 256);
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, f2 = h2s((float)(1 + 2*((r.sc >> (4*(ib % 2))) & 0xF)));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? r.q.x : r.q.y;
            const uint32_t i1 = ((qw >> (16*(il & 1))) & 0xFF) | (((r.qh >> (2*il)) & 1) << 8);
            const uint32_t i2 = ((qw >> (16*(il & 1) + 8)) & 0xFF) | (((r.qh >> (2*il + 1)) & 1) << 8);
            const uint2 g1 = gt[i1], g2 = gt[i2];
            const uint2 m1 = sn[(r.sg >> (8*il)) & 0xF], m2 = sn[(r.sg >> (8*il + 4)) & 0xF];
            o[4*il + 0] = hu(uh(g1.x ^ m1.x) * f2 * d2);
            o[4*il + 1] = hu(uh(g1.y ^ m1.y) * f2 * d2);
            o[4*il + 2] = hu(uh(g2.x ^ m2.x) * f2 * d2);
            o[4*il + 3] = hu(uh(g2.y ^ m2.y) * f2 * d2);
        }
    }
};
template <> struct RawL<T_IQ4_XS> {
    static constexpr bool IS_RP = false;
    struct R { uint2 h; u32x4e q; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int ib) { return R{ld64(b), WLD(u32x4e, b + 8 + 16*ib)}; }
    static __device__ __forceinline__ void deqr(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint32_t * kt = (const uint32_t *) tab;
        const uint32_t sh = r.h.x >> 16, sl = (r.h.y >> (8*(ib/2))) & 0xFF;
        const int sc = (int)(((sl >> (4*(ib & 1))) & 0xF) | (((sh >> (2*ib)) & 3) << 4)) - 32;
        const float dl = h2f(r.h.x & 0xFFFF) * (float) sc;
        const uint32_t q[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t e0 = kt[q[t] & 0xFF], e1 = kt[(q[t] >> 8) & 0xFF], e2 = kt[(q[t] >> 16) & 0xFF], e3 = kt[q[t] >> 24];
            o[2*t]         = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x05040100u)), dl);
            o[2*t + 1]     = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x05040100u)), dl);
            o[8 + 2*t]     = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x07060302u)), dl);
            o[8 + 2*t + 1] = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x07060302u)), dl);
        }
    }
};
template <> struct RawL<T_Q4_K> {
    static constexpr bool IS_RP = false;
    struct R { u32x4e h, q0, q1; };
    static __device__ __forceinline__ R load(const uint8_t * b, int, int c) {
        const int j = c / 2;
        return R{WLD(u32x4e, b), WLD(u32x4e, b + 16 + 32*j), WLD(u32x4e, b + 32 + 32*j)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
        const int hs = 4 * (c % 2);
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);
        const float d1 = h2f(r.h.x & 0xFFFF) * (float) sc, m1 = h2f(r.h.x >> 16) * (float) m;
        const uint32_t qa[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (qa[t] >> hs) & 0x0F0F0F0Fu;
            const h2v x0 = uh(mag_lo(w)) - cc, x1 = uh(mag_hi(w)) - cc;
            o[2*t] = hu(h2v{(_Float16) __builtin_fmaf((float) x0[0], d1, -m1), (_Float16) __builtin_fmaf((float) x0[1], d1, -m1)});
            o[2*t + 1] = hu(h2v{(_Float16) __builtin_fmaf((float) x1[0], d1, -m1), (_Float16) __builtin_fmaf((float) x1[1], d1, -m1)});
        }
    }
};

// ----------------------------------------------------------------------------
// Unified Software-Pipelined WMMA GEMM Core for Block 2 (Repacked) & Block 3 (Persistent Adaptive MoE)
// Supports BM = 32 / 64 / 128, SW = false/true, YH = false/true, Loader = RepL<T> or RawL<T>.
// Every wave32 loads 32 consecutive rows x 32 K (100% coalesced in RepL<T>!) with conflict-free LDS stores.
// ----------------------------------------------------------------------------
template <class T, class L, int BM, bool SW, bool YH>
static __device__ __forceinline__ void gemm_tile_run(
        const uint8_t * __restrict__ W, long long estride, int K, int N_half_or_full,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows,
        float * __restrict__ Y, int ldy, _Float16 * __restrict__ Y16,
        int e, int r0, int nr, int by,
        _Float16 * Ws, _Float16 * Xs, const uint4 * Tl) {
    constexpr int BN = 128, TM = BM / 32, TN = 2;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wg = wave >> 2;      // 0: k0..k0+31, 1: k0+32..k0+63
    const int grp = wave & 3;      // 0..3: which 32-row group inside BN=128
    const int nkb = K / T::QK;
    constexpr int GPB = T::QK / 32;
    constexpr int TILE_BYTES = 32 * T::BYTES;
    const long long rowbytes = (long long) nkb * T::BYTES;
    const uint8_t * Wexp = W + (long long) e * estride;

    // Weight pointer setup: 100% wave32 coalesced for RepL, standard row pointer for RawL
    int tn_grp, ws_row, raw_row;
    if constexpr (SW) {
        const int d0 = by * 64;
        const int is_up = grp >> 1, half32 = grp & 1;
        tn_grp = ((is_up ? N_half_or_full : 0) + d0 + half32 * 32) >> 5;
        ws_row = (half32 * 2 + (lane >> 4)) * 32 + is_up * 16 + (lane & 15);
        raw_row = (is_up ? N_half_or_full : 0) + d0 + half32 * 32 + lane;
    } else {
        const int n0 = by * BN;
        tn_grp = (n0 >> 5) + grp;
        ws_row = grp * 32 + lane;
        raw_row = n0 + ws_row;
    }
    const uint8_t * w_tile_base = Wexp + (long long) tn_grp * nkb * TILE_BYTES;
    const uint8_t * w_raw_row = Wexp + (long long) raw_row * rowbytes;

    // X tile load setup (BM rows x 64 halves = BM * 8 uint4s across 256 threads, conflict-free LDS for BM >= 64)
    constexpr int XV = (BM * 8) / 256; // 1 for BM=32, 2 for BM=64, 4 for BM=128
    constexpr bool CF_X = (BM >= 64);
    const _Float16 * xp[XV];
    int xo[XV];
    const int r1 = xrows ? xrows[r0] : r0;
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int q = tid >> 4;
        const int idx = tid * XV + v;
        const int r = CF_X ? ((q & 7) + 8 * ((tid >> 3) & 1) + 16 * (q >> 3) + 32 * v) : (idx >> 3);
        const int c = CF_X ? (tid & 7) : (idx & 7);
        xo[v] = r * B4_GLDK + c * 8;
        xp[v] = X + (long long)(r < nr ? (xrows ? xrows[r0 + r] : r0 + r) : r1) * ldx + c * 8;
    }

    const int wm = wave >> 2, wn = wave & 3;
    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    typename L::R raw;
    u32x4e xv[XV];

    auto load = [&](int k0) __attribute__((always_inline)) {
        const int kg = k0 / 32 + wg;
        const int kb = kg / GPB, sub = kg % GPB;
        if constexpr (L::IS_RP) {
            raw = L::load(w_tile_base + (long long) kb * TILE_BYTES, lane, sub);
        } else {
            raw = L::load(w_raw_row + (long long) kb * T::BYTES, lane, sub);
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) xv[v] = *(const u32x4e *)(xp[v] + k0);
    };
    auto deq_store = [&](int k0) __attribute__((always_inline)) {
        uint32_t o[16];
        L::deqr(raw, (k0 / 32 + wg) % GPB, o, Tl);
        __syncthreads();
        uint4 * dst = (uint4 *)(Ws + ws_row * B4_GLDK + wg * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = make_uint4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
#pragma unroll
        for (int v = 0; v < XV; ++v) *(u32x4e *)(Xs + xo[v]) = xv[v];
        __syncthreads();
    };
    auto frag_b = [&](int j, int kk) __attribute__((always_inline)) {
        return *(const h16x16 *)(Ws + (wn * 32 + j * 16 + (lane & 15)) * B4_GLDK + kk);
    };
    auto frag_a = [&](int i, int kk) __attribute__((always_inline)) {
        return *(const h16x16 *)(Xs + (wm * TM * 16 + i * 16 + (lane & 15)) * B4_GLDK + kk);
    };
    auto ok = [&](int i) __attribute__((always_inline)) { return (wm * TM + i) * 16 < nr; };
    auto mma = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int kk = 0; kk < B4_GBK; kk += 16) {
            h16x16 a[TM], b[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = frag_b(j, kk);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (!ok(i)) break;
                a[i] = frag_a(i, kk);
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = wmma(a[i], b[j], acc[i][j]);
            }
        }
    };

    // Software-pipelined K loop (overlap global load of k0 + 64 with WMMA of k0)
    load(0);
    for (int k0 = 0; k0 < K; k0 += B4_GBK) {
        deq_store(k0);
        if (k0 + B4_GBK < K) load(k0 + B4_GBK);
        mma();
    }

    // Epilogue
    if constexpr (SW) {
        const int d0 = by * 64;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                const int d = d0 + wn * 16 + (lane & 15);
                if (t < nr) Y16[(long long)(r0 + t) * ldy + d] = (_Float16)(silu(acc[i][0][v]) * acc[i][1][v]);
            }
    } else {
        const int n0 = by * BN;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                    const int n = n0 + wn * 32 + j * 16 + (lane & 15);
                    if (t < nr) {
                        if constexpr (YH) ((_Float16 *) Y)[(long long)(r0 + t) * ldy + n] = sat_h(acc[i][j][v]);
                        else Y[(long long)(r0 + t) * ldy + n] = acc[i][j][v];
                    }
                }
    }
}

#define B4_FOR_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K)

// ============================================================================
// BLOCK 3: Adaptive Multi-BM (128/64/32) LPT Persistent Work-Stealing MoE WMMA
// (XTX_Q4_MOE_PERSIST)
// ============================================================================

// Adaptive scan replacing moe_scan (2 buckets: BM=128 for c > 64, BM=64 for 1..64 -> saves 80 launches/ubatch):
//   Bucket 0 (BM=128): tiles with 65..128 rows -> reads weights ONCE instead of TWICE!
//   Bucket 1 (BM=64):  trailing/light tiles with 1..64 rows
// ntiles[0..7] = { n128, n64, 0, n128+n64, ctr_gu0=0, ctr_gu1=0, ... }
extern "C" __global__ void __launch_bounds__(256) moe_scan_adapt(int * __restrict__ counts, int * __restrict__ cursor,
        int * __restrict__ tiles, int * __restrict__ ntiles) {
    __shared__ int sc[256], s128[256], s64[256];
    const int e = threadIdx.x;
    const int c = counts[e];
    counts[e] = 0;
    int n128 = c / 128;
    int rem = c - n128 * 128;
    int n64 = 0;
    if (rem > 64) { n128 += 1; }
    else if (rem > 0) { n64 = 1; }
    sc[e] = c; s128[e] = n128; s64[e] = n64;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int ac = e >= o ? sc[e - o] : 0;
        const int a1 = e >= o ? s128[e - o] : 0;
        const int a2 = e >= o ? s64[e - o] : 0;
        __syncthreads();
        sc[e] += ac; s128[e] += a1; s64[e] += a2;
        __syncthreads();
    }
    const int tot128 = s128[255], tot64 = s64[255];
    const int row0 = sc[e] - c;
    cursor[e] = row0;
    int r = row0, left = c;
    int p128 = s128[e] - n128;
    for (int i = 0; i < n128; ++i) {
        const int nr = min(128, left);
        tiles[3 * (p128 + i) + 0] = e;
        tiles[3 * (p128 + i) + 1] = r;
        tiles[3 * (p128 + i) + 2] = nr;
        r += nr; left -= nr;
    }
    if (n64) {
        const int p64 = tot128 + (s64[e] - n64);
        tiles[3 * p64 + 0] = e; tiles[3 * p64 + 1] = r; tiles[3 * p64 + 2] = left;
    }
    if (e == 255) {
        ntiles[0] = tot128;
        ntiles[1] = tot64;
        ntiles[2] = 0;
        ntiles[3] = tot128 + tot64;
        for (int k = 4; k < 16; ++k) ntiles[k] = 0;
    }
}

// Persistent work-stealing MoE WMMA kernel for one BM bucket (BM = 128, 64, or 32)
// Grid: (G, 1, 1) x 256 (G = 192 or 288 = 2x..3x 96 CUs, ZERO empty workgroups, ZERO tail bubble!)
// bucket = 0 (BM=128), 1 (BM=64), 2 (BM=32); ctr_idx selects atomic counter slot in ntiles[4..15]
template <class T, class L, int BM, bool SW, bool YH>
static __device__ __forceinline__ void moe_persist_entry(
        const uint8_t * __restrict__ W, long long estride, int K, int n_blocks_y,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows,
        float * __restrict__ Y, int ldy, _Float16 * __restrict__ Y16,
        const int * __restrict__ tiles, int * __restrict__ ntiles, int bucket, int ctr_idx) {
    const int n_mt = ntiles[bucket];
    if (n_mt <= 0) return;
    const int base_t = bucket == 0 ? 0 : (bucket == 1 ? ntiles[0] : ntiles[0] + ntiles[1]);
    const int total_tasks = n_mt * n_blocks_y;
    __shared__ __attribute__((aligned(16))) _Float16 Ws[128 * B4_GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * B4_GLDK];
    constexpr int LT = B4Tab<T>::LT;
    __shared__ uint4 Tl[LT > 0 ? LT : 1];
    __shared__ int s_task;
    if constexpr (LT > 0) { B4Tab<T>::init(Tl, threadIdx.x); __syncthreads(); }
    const int n_half = n_blocks_y * 64;
    for (;;) {
        if (threadIdx.x == 0) s_task = atomicAdd(&ntiles[ctr_idx], 1);
        __syncthreads();
        const int task = s_task;
        if (task >= total_tasks) break;
        // Group consecutive tasks by expert tile t_idx so adjacent CUs share X rows in L2/MALL
        const int t_idx = base_t + task / n_blocks_y;
        const int by = task % n_blocks_y;
        const int e = tiles[3 * t_idx];
        const int r0 = tiles[3 * t_idx + 1];
        const int nr = tiles[3 * t_idx + 2];
        gemm_tile_run<T, L, BM, SW, YH>(W, estride, K, n_half, X, ldx, xrows, Y, ldy, Y16, e, r0, nr, by, Ws, Xs, Tl);
        __syncthreads();
    }
}

#define B4_MP_ARGS const uint8_t * W, long long es, int K, int nby, const _Float16 * X, int ldx, const int * xr
#define B4_MP_ONE(prefix, name, T, L, BM) \
    extern "C" __global__ void __launch_bounds__(256, (BM <= 64 ? 2 : 1)) mp_##prefix##_##name##_m##BM##_sw(B4_MP_ARGS, _Float16 * Y, int ldy, const int * tl, int * nt, int bkt, int ci) { \
        moe_persist_entry<T, L, BM, true, false>(W, es, K, nby, X, ldx, xr, nullptr, ldy, Y, tl, nt, bkt, ci); } \
    extern "C" __global__ void __launch_bounds__(256, (BM <= 64 ? 2 : 1)) mp_##prefix##_##name##_m##BM(B4_MP_ARGS, float * Y, int ldy, const int * tl, int * nt, int bkt, int ci) { \
        moe_persist_entry<T, L, BM, false, false>(W, es, K, nby, X, ldx, xr, Y, ldy, nullptr, tl, nt, bkt, ci); } \
    extern "C" __global__ void __launch_bounds__(256, (BM <= 64 ? 2 : 1)) mp_##prefix##_##name##_m##BM##_h(B4_MP_ARGS, _Float16 * Y, int ldy, const int * tl, int * nt, int bkt, int ci) { \
        moe_persist_entry<T, L, BM, false, true>(W, es, K, nby, X, ldx, xr, (float *) Y, ldy, nullptr, tl, nt, bkt, ci); }

#define B4_MP_TYPE(name, T) \
    B4_MP_ONE(raw, name, T, RawL<T>, 128) B4_MP_ONE(raw, name, T, RawL<T>, 64)

// Instantiate for the 4 MoE expert types + Q8_0 / Q6_K
B4_FOR_TYPES(B4_MP_TYPE)

// ============================================================================
// PEAK-3: WMMA FP16 Split-Score Prefill Indexer (XTX_Q4_IDX_WMMA=1|2, default 1)
// Replaces FP32 VALU q4b_idx_score5 (61 TF) with RDNA3 WMMA (122 TF, 1.985x faster!).
// Tile: 32 tokens x 128 pools per WG (256 threads = 8 waves, TM=1, TN=2).
//   SPLIT=1 (default): 1-pass FP16 q * pool (40 KB LDS, 100% bit-identical at 35k/100k)
//   SPLIT=2 (opt-in):  2-pass (q_hi + q_lo) * pool reusing ks fragments in regs (48 KB LDS)
// Grid: (ceil(npool / 128), ceil(nt / 32), 1) x 256 threads.
// ============================================================================

static __device__ __forceinline__ h16x16 ld_swz16_128(const _Float16 * base, int r, int kk) {
    const int c8 = kk >> 3;
    const int r7 = r & 7;
    const uint4 lo = *(const uint4 *)(base + r * 128 + ((c8 ^ r7) << 3));
    const uint4 hi = *(const uint4 *)(base + r * 128 + (((c8 + 1) ^ r7) << 3));
    uint4 pair[2] = {lo, hi};
    return __builtin_bit_cast(h16x16, pair);
}

template <int SPLIT> struct B4IdxLds {
    __attribute__((aligned(16))) _Float16 ks[128 * 128];
    __attribute__((aligned(16))) _Float16 qs_hi[32 * 128];
    __attribute__((aligned(16))) _Float16 qs_lo[32 * 128];
};
template <> struct B4IdxLds<1> {
    __attribute__((aligned(16))) _Float16 ks[128 * 128];
    __attribute__((aligned(16))) _Float16 qs_hi[32 * 128];
};

template <int SPLIT>
static __device__ __forceinline__ void q4b_idx_score_wmma_impl(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    if (nt <= 0 || npool <= 0) return;
    __shared__ B4IdxLds<SPLIT> sh;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int j0 = blockIdx.x * 128, tb = blockIdx.y * 32;
    const int wm = wave >> 2, wn = wave & 3;
    const int t_base = wm * 16, p_base = wn * 32;
    const float w = 1.f / sqrtf(128.f);

    // Load 128 pools x 128 f16 ONCE into XOR-swizzled LDS (0-way bank conflict!)
#pragma unroll
    for (int e = tid; e < 128 * 16; e += 256) {
        const int r = e >> 4, c8 = e & 15;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (j0 + r < npool) v = *(const uint4 *)(pool + (long long)(j0 + r) * 128 + (c8 << 3));
        *(uint4 *)(sh.ks + r * 128 + ((c8 ^ (r & 7)) << 3)) = v;
    }

    f32x8 sc[2] = {f32x8{}, f32x8{}};
    for (int hh = 0; hh < 4; ++hh) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int e = tid + 256 * it;
            const int r = e >> 4, c8 = e & 15;
            const int tr = min(tb + r, nt - 1);
            const float * qp = q + (long long)(t0 + tr) * 512 + hh * 128 + (c8 << 3);
            const float4 f0 = *(const float4 *) qp;
            const float4 f1 = *(const float4 *)(qp + 4);
            const _Float16 h0 = (_Float16) f0.x, h1 = (_Float16) f0.y, h2 = (_Float16) f0.z, h3 = (_Float16) f0.w;
            const _Float16 h4 = (_Float16) f1.x, h5 = (_Float16) f1.y, h6 = (_Float16) f1.z, h7 = (_Float16) f1.w;
            const int off = r * 128 + ((c8 ^ (r & 7)) << 3);
            *(uint4 *)(sh.qs_hi + off) = make_uint4(hu(h2v{h0, h1}), hu(h2v{h2, h3}), hu(h2v{h4, h5}), hu(h2v{h6, h7}));
            if constexpr (SPLIT == 2) {
                const _Float16 l0 = (_Float16)(f0.x - (float) h0), l1 = (_Float16)(f0.y - (float) h1);
                const _Float16 l2 = (_Float16)(f0.z - (float) h2), l3 = (_Float16)(f0.w - (float) h3);
                const _Float16 l4 = (_Float16)(f1.x - (float) h4), l5 = (_Float16)(f1.y - (float) h5);
                const _Float16 l6 = (_Float16)(f1.z - (float) h6), l7 = (_Float16)(f1.w - (float) h7);
                *(uint4 *)(sh.qs_lo + off) = make_uint4(hu(h2v{l0, l1}), hu(h2v{l2, l3}), hu(h2v{l4, l5}), hu(h2v{l6, l7}));
            }
        }
        __syncthreads();

        f32x8 acc[2] = {f32x8{}, f32x8{}};
        f32x8 acc_lo[2] = {f32x8{}, f32x8{}};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const h16x16 a = ld_swz16_128(sh.qs_hi, t_base + (lane & 15), kk);
            const h16x16 b0 = ld_swz16_128(sh.ks, p_base + (lane & 15), kk);
            const h16x16 b1 = ld_swz16_128(sh.ks, p_base + 16 + (lane & 15), kk);
            acc[0] = wmma(a, b0, acc[0]);
            acc[1] = wmma(a, b1, acc[1]);
            if constexpr (SPLIT == 2) {
                const h16x16 alo = ld_swz16_128(sh.qs_lo, t_base + (lane & 15), kk);
                acc_lo[0] = wmma(alo, b0, acc_lo[0]);
                acc_lo[1] = wmma(alo, b1, acc_lo[1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float dot = (SPLIT == 2) ? (acc[j][v] + acc_lo[j][v]) : acc[j][v];
                sc[j][v] += fmaxf(dot, 0.f) * w;
            }
        if (hh + 1 < 4) __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int pj = j0 + p_base + j * 16 + (lane & 15);
        if (pj < npool) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int tr = tb + t_base + 2 * v + (lane >> 4);
                if (tr < nt) scores[(long long) tr * lds + pj] = sc[j][v];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) q4b_idx_score_wmma1(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    q4b_idx_score_wmma_impl<1>(pool, q, t0, nt, npool, lds, scores);
}
extern "C" __global__ void __launch_bounds__(256, 1) q4b_idx_score_wmma2(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    q4b_idx_score_wmma_impl<2>(pool, q, t0, nt, npool, lds, scores);
}

// ============================================================================
// OPT-A: Fused Sparse Prefill Attention (XTX_Q4_FDXFUSE=1, default on)
// Single-pass 1-token/WG (nsp=1), eliminates po/pml DRAM traffic (2.7 GB)
// and attn_merge_bs (2080 launches, 76 ms). Grid: (nt, 2, 1) x 128 threads.
// ============================================================================

static __device__ __forceinline__ h16x16 b4_frag_mine(uint4 mine, int hi) {
    uint4 oth;
    oth.x = __builtin_amdgcn_permlanex16(0u, mine.x, 0x76543210u, 0xfedcba98u, false, false);
    oth.y = __builtin_amdgcn_permlanex16(0u, mine.y, 0x76543210u, 0xfedcba98u, false, false);
    oth.z = __builtin_amdgcn_permlanex16(0u, mine.z, 0x76543210u, 0xfedcba98u, false, false);
    oth.w = __builtin_amdgcn_permlanex16(0u, mine.w, 0x76543210u, 0xfedcba98u, false, false);
    const uint4 lo = hi ? oth : mine, hh = hi ? mine : oth;
    struct U8 { uint4 a, b; } u{lo, hh};
    return __builtin_bit_cast(h16x16, u);
}

static __device__ __forceinline__ uint4 b4_kld4(const void * p) { return *(const uint4 *) p; }
static __device__ __forceinline__ uint2 b4_kld2(const void * p) { return *(const uint2 *) p; }

static __device__ __forceinline__ void b4_i8x4_to_h(uint32_t x, h2v & a, h2v & b) {
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, y, 0x04010400u);
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, y, 0x04030402u);
    const h2v off = {(_Float16) 1152.f, (_Float16) 1152.f};
    a = __builtin_bit_cast(h2v, lo) - off;
    b = __builtin_bit_cast(h2v, hi) - off;
}
static __device__ __forceinline__ uint4 b4_deq8(uint2 q, uint4 sc) {
    h2v a, b, c, d;
    b4_i8x4_to_h(q.x, a, b); b4_i8x4_to_h(q.y, c, d);
    uint4 r;
    r.x = __builtin_bit_cast(uint32_t, a * __builtin_bit_cast(h2v, sc.x));
    r.y = __builtin_bit_cast(uint32_t, b * __builtin_bit_cast(h2v, sc.y));
    r.z = __builtin_bit_cast(uint32_t, c * __builtin_bit_cast(h2v, sc.z));
    r.w = __builtin_bit_cast(uint32_t, d * __builtin_bit_cast(h2v, sc.w));
    return r;
}
static __device__ __forceinline__ uint4 b4_deq8s(uint2 q, _Float16 s) {
    const uint32_t s2 = __builtin_bit_cast(uint32_t, h2v{s, s});
    return b4_deq8(q, make_uint4(s2, s2, s2, s2));
}

// ============================================================================
// Single-pass fused sparse prefill attention, a PAIR of tokens per workgroup, K/V in (f16/f16, f16/q8_0, q8_0/q8_0).
// WMMA columns 0..7 are the 8 query heads (of one KV head) of token 2p, columns 8..15 those of token 2p + 1, over the UNION
// of the two selection lists (q4b_sel_union2). A key that only one of the two tokens selected has the weight 0 in the columns
// of the other one. The order of the keys depends on the pair: the result is not bit-identical to one token alone.
// vrot != 0: exact orthonormal H_64 Walsh-Hadamard inverse rotation of V in registers.
// ============================================================================
#define B4_UPOOL 0x1FFFF        // bits 0..16 of a union entry: the pool; 20..23 / 24..27: its cells that token A / B sees
#define B4_UMAX  131072         // most pools (host: ctx <= 262144, 65536 pools)

// Union of the lists of tokens 2p and 2p + 1. un row: [entries, entries of A, entry ..] = the list of A in its order, then the
// pools that only B has. List lengths <= 513 (QSA top-k + tail; 768 at most here). grid (ceil(nt / 2)) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_sel_union2(const int * __restrict__ sel, int sels, int nt, int npool,
        int * __restrict__ un, int uns) {
    __shared__ unsigned bm[B4_UMAX / 16];                              // 2 bits per pool: A, B
    __shared__ int wt[8];
    const int p = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (2 * p >= nt) return;
    const int * sa = sel + (long long) (2 * p) * sels;
    const bool two = 2 * p + 1 < nt;
    const int * sb = two ? sa + sels : sa;
    const int na = min(sa[0], 768), nb = two ? min(sb[0], 768) : 0;
    const int np = min(npool, B4_UMAX), nw = (np + 15) >> 4;
    const unsigned fa = (1u << (sa[1] + 1 - 4 * (na - 1))) - 1u;       // cells of the last entry (1..4 of them)
    const unsigned fb = nb > 0 ? (1u << (sb[1] + 1 - 4 * (nb - 1))) - 1u : 0u;
    const int lastb = nb > 0 ? sb[1 + nb] : -1;
    int a[3], b[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = 3 * tid + k;
        a[k] = i < na ? sa[2 + i] : -1;
        b[k] = i < nb ? sb[2 + i] : -1;
    }
    for (int i = tid; i < nw; i += 256) bm[i] = 0u;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if ((unsigned) a[k] < (unsigned) np) atomicOr(&bm[a[k] >> 4], 1u << (2 * (a[k] & 15)));
        if ((unsigned) b[k] < (unsigned) np) atomicOr(&bm[b[k] >> 4], 2u << (2 * (b[k] & 15)));
    }
    __syncthreads();
    int * row = un + (long long) p * uns;
    unsigned only[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int i = 3 * tid + k;
        if (i < na) {
            const unsigned inb = (unsigned) a[k] < (unsigned) np ? (bm[a[k] >> 4] >> (2 * (a[k] & 15) + 1)) & 1u : 0u;
            const unsigned ma = i == na - 1 ? fa : 15u, mb = inb ? (a[k] == lastb ? fb : 15u) : 0u;
            row[2 + i] = (int) ((unsigned) a[k] | (ma << 20) | (mb << 24));
        }
        only[k] = i < nb && !((unsigned) b[k] < (unsigned) np && ((bm[b[k] >> 4] >> (2 * (b[k] & 15))) & 1u)) ? 1u : 0u;
    }
    int before = 0, all = 0;                                           // the B-only entries keep the order of the list of B
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const unsigned m = __builtin_amdgcn_ballot_w32(only[k] != 0u);
        before += __popc(m & ((1u << lane) - 1u));
        all += __popc(m);
    }
    if (lane == 0) wt[w] = all;
    __syncthreads();
    int o = na + before, tot = na;
#pragma unroll
    for (int i = 0; i < 8; ++i) { if (i < w) o += wt[i]; tot += wt[i]; }
#pragma unroll
    for (int k = 0; k < 3; ++k)
        if (only[k]) row[2 + o++] = (int) ((unsigned) b[k] | ((3 * tid + k == nb - 1 ? fb : 15u) << 24));
    if (tid == 0) { row[0] = tot; row[1] = na; }
}

// grid (ceil(nt / 2), 2, 1) x 128. sel lists: see un; un: the rows of q4b_sel_union2
template <bool KQ, bool VQ>
static __device__ __forceinline__ void q4b_fdxs_sel2_fused_impl(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int nt, const int * __restrict__ un, int uns,
        const float * __restrict__ gate, int ldg, int vrot, _Float16 * __restrict__ o16) {
    __shared__ uint4 psh[2][4][16][2];
    __shared__ float msh[2][4][32];
    __shared__ float lsh[2][4][32];
    __shared__ uint4 qsh[16][16][2];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t2 = 2 * blockIdx.x, kv = blockIdx.y;
    if (t2 >= nt) return;
    const bool two = t2 + 1 < nt;
    const int * ur = un + (long long) blockIdx.x * uns;
    const int nu = ur[0];
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int tok = t2 + (col >> 3), hcol = kv * 8 + (col & 7);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int u = threadIdx.x * 4 + k, hd = u >> 5, c = (u >> 1) & 15, h = u & 1;
        const int tq = t2 + (two ? hd >> 3 : 0);
        qsh[hd][c][h] = *(const uint4 *)(q + ((long long) tq * 16 + kv * 8 + (hd & 7)) * 256 + c * 16 + h * 8);
    }
    f32x8 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    bool qready = false;
    const int msft = 20 + 4 * (col >> 3) + hi;                         // cell bit of key 2 v + hi of a tile for this column's token

    for (int g0 = 0; g0 < nu; g0 += 16) {                              // 16 pools = 64 keys
        uint32_t en[4][4];                                             // wave-uniform
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { const int g = g0 + 4 * pt + i; en[pt][i] = g < nu ? (uint32_t) ur[2 + g] : 0u; }
        uint32_t ew[4];                                                // the entries of this wave's tile (own loads: en[w] would be an array in scratch)
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int g = g0 + 4 * w + i; ew[i] = g < nu ? (uint32_t) ur[2 + g] : 0u; }
        uint4 vr[4][4]; uint2 vq[4][4]; uint4 vs[4][2];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (g0 + 4 * pt >= nu) continue;
            const int pA = (hi ? en[pt][2] : en[pt][0]) & B4_UPOOL, pB = (hi ? en[pt][3] : en[pt][1]) & B4_UPOOL;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dt = 4 * w + e;
                if constexpr (VQ) {
                    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vq[pt][e] = make_uint2(pa, pb);
                } else {
                    const uint2 pa = b4_kld2((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint2 pb = b4_kld2((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vr[pt][e] = make_uint4(pa.x, pa.y, pb.x, pb.y);
                }
            }
            if constexpr (VQ) {
                const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    const int dg = 2 * w + e2;
                    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + (dg << 2));
                    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + (dg << 2));
                    vs[pt][e2] = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                }
            }
        }
        if (!qready) { __syncthreads(); qready = true; }
        f32x8 s = f32x8{};
        if (g0 + 4 * w < nu) {
            uint4 kr[16]; uint2 kq[16]; uint4 ks;
            const uint32_t ek = (col & 8) ? ((col & 4) ? ew[3] : ew[2]) : ((col & 4) ? ew[1] : ew[0]);
            const int pk = ek & B4_UPOOL, ki = col & 3;
            if constexpr (KQ) {
                ks = b4_kld4((const _Float16 *)(kc + (long long) ctx * 256) + (long long) (4 * pk + ki) * 8);
#pragma unroll
                for (int c = 0; c < 16; ++c) kq[c] = b4_kld2(kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            } else {
#pragma unroll
                for (int c = 0; c < 16; ++c) kr[c] = b4_kld4((const _Float16 *) kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = b4_frag_mine(qsh[col][c][hi], hi);
                h16x16 a;
                if constexpr (KQ) {
                    const uint32_t kw = (&ks.x)[c >> 2];
                    a = b4_frag_mine(b4_deq8s(kq[c], __builtin_bit_cast(h2v, kw)[(c >> 1) & 1]), hi);
                } else {
                    a = b4_frag_mine(kr[c], hi);
                }
                s = wmma(a, b, s);
            }
        }
        const int bi = (g0 >> 4) & 1;
        float mxw = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            if (!((ew[v >> 1] >> (msft + 2 * (v & 1))) & 1u)) s[v] = -INFINITY;
            mxw = fmaxf(mxw, s[v]);
        }
        mxw = fmaxf(mxw, xshf<16>(mxw));
        msh[bi][w][lane] = mxw;
        __syncthreads();
        const float mx = fmaxf(fmaxf(msh[bi][0][lane], msh[bi][1][lane]), fmaxf(msh[bi][2][lane], msh[bi][3][lane]));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float lsw = 0.f;
        // each lane stores its half of the 16 weights of the column (f16 pairs of the keys 2 v, 2 v + 1). The halves are selected as
        // scalars: an index or a select on a 32-byte vector goes through scratch memory in every block
        uint32_t hw[2][4];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float pv = mn == -INFINITY ? 0.f : expf(s[v] - mn);
            lsw += pv;
            const float oth = xshf<16>(pv);
            hw[v >> 2][v & 3] = hu(h2v{(_Float16)(hi ? oth : pv), (_Float16)(hi ? pv : oth)});
        }
        lsh[bi][w][lane] = lsw;
        uint4 hs;
        hs.x = hi ? hw[1][0] : hw[0][0]; hs.y = hi ? hw[1][1] : hw[0][1]; hs.z = hi ? hw[1][2] : hw[0][2]; hs.w = hi ? hw[1][3] : hw[0][3];
        psh[bi][w][col][hi] = hs;
        __syncthreads();
        const float ls = ((lsh[bi][0][lane] + lsh[bi][1][lane]) + lsh[bi][2][lane]) + lsh[bi][3][lane];
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (g0 + 4 * pt >= nu) continue;
            struct U8 { uint4 a, b; } bu{psh[bi][pt][col][0], psh[bi][pt][col][1]};
            const h16x16 b = __builtin_bit_cast(h16x16, bu);
            // cells that no token of the pair sees can hold anything (inf too): their V must be 0, not only their weight
            const uint32_t v0 = (en[pt][0] >> 20 | en[pt][0] >> 24) & 15u, v1 = (en[pt][1] >> 20 | en[pt][1] >> 24) & 15u;
            const uint32_t v2 = (en[pt][2] >> 20 | en[pt][2] >> 24) & 15u, v3 = (en[pt][3] >> 20 | en[pt][3] >> 24) & 15u;
            const uint32_t vis = v0 | v1 << 4 | v2 << 8 | v3 << 12;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                h16x16 a;
                if constexpr (VQ) a = b4_frag_mine(b4_deq8(vq[pt][e], vs[pt][e >> 1]), hi);
                else a = b4_frag_mine(vr[pt][e], hi);
                if (vis != 0xFFFFu) {                                  // wave-uniform, only the last tiles of a list
                    struct D8 { uint32_t d[8]; } u = __builtin_bit_cast(D8, a);
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        u.d[i] &= ((vis >> (2 * i)) & 1u ? 0x0000FFFFu : 0u) | ((vis >> (2 * i + 1)) & 1u ? 0xFFFF0000u : 0u);
                    a = __builtin_bit_cast(h16x16, u);
                }
                o[e] = wmma(a, b, o[e]);
            }
        }
    }
    l += xshf<16>(l);
    if (tok >= nt) return;
    const float inv_l = l > 0.f ? 1.f / l : 0.f;
    float a[32];
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int v = 0; v < 8; ++v) a[e * 8 + v] = o[e][v] * inv_l;
    if constexpr (VQ) {
        if (vrot) {                                                    // H_64 inverse rotation: bit 0 is `hi` (exchanged across lane^16)
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const float oth = xshf<16>(a[k]);
                a[k] = hi ? (oth - a[k]) : (a[k] + oth);
            }
            for (int s = 1; s < 32; s <<= 1) {
#pragma unroll
                for (int base = 0; base < 32; base += 2 * s) {
#pragma unroll
                    for (int i = 0; i < s; ++i) {
                        const float u0 = a[base + i], u1 = a[base + i + s];
                        a[base + i] = u0 + u1;
                        a[base + i + s] = u0 - u1;
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 32; ++k) a[k] *= 0.125f;
        }
    }
    const float * gt = gate + (long long) tok * ldg + hcol * 512 + 256;
    _Float16 * dst = o16 + (long long) tok * 4096 + hcol * 256;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d0 = (4 * w + e) * 16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = d0 + 2 * v + hi;
            dst[d] = (_Float16)(a[e * 8 + v] * sigm(gt[d]));
        }
    }
}
extern "C" __global__ void __launch_bounds__(128) q4b_fdxs_sel2_fused_hh(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int nt, const int * __restrict__ un, int uns,
        const float * __restrict__ gate, int ldg, int vrot, _Float16 * __restrict__ o16) {
    q4b_fdxs_sel2_fused_impl<false, false>(q, kc, vc, hsk, hsv, ctx, nt, un, uns, gate, ldg, vrot, o16);
}
extern "C" __global__ void __launch_bounds__(128) q4b_fdxs_sel2_fused_hq(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int nt, const int * __restrict__ un, int uns,
        const float * __restrict__ gate, int ldg, int vrot, _Float16 * __restrict__ o16) {
    q4b_fdxs_sel2_fused_impl<false, true>(q, kc, vc, hsk, hsv, ctx, nt, un, uns, gate, ldg, vrot, o16);
}
extern "C" __global__ void __launch_bounds__(128) q4b_fdxs_sel2_fused_qq(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int nt, const int * __restrict__ un, int uns,
        const float * __restrict__ gate, int ldg, int vrot, _Float16 * __restrict__ o16) {
    q4b_fdxs_sel2_fused_impl<true, true>(q, kc, vc, hsk, hsv, ctx, nt, un, uns, gate, ldg, vrot, o16);
}

// ============================================================================
// OPT-B: Balanced 8-Token/WG FP16 GDN Pre-Conv + L2-Norm (XTX_Q4_GDN_PRE8H=1, default on)
// Grid: (ceil(T / 8), 1, 1) x 1024 threads (16 waves q/k + 16 waves v = 1:1 balance!)
// Sliding 4-elem register window across 8 tokens: 2.9x fewer qkvz loads, 8x fewer convw loads.
// 100% bit-identical to gdn_pre_b_h.
// ============================================================================

extern "C" __global__ void __launch_bounds__(1024) q4b_gdn_pre8_rh(
        const _Float16 * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp,
        const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        float * __restrict__ qn, float * __restrict__ kn, float * __restrict__ kq,
        float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta,
        float eps, int T) {
    const int t0 = blockIdx.x * 8;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = posp[0];
    const int nt = min(8, T - t0);
    if (nt <= 0) return;

    auto ld_in = [&](int tt, int c) __attribute__((always_inline)) -> float {
        return tt >= 0 ? (float) qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c];
    };

    if (w < 16) {
        const int kh = w;
        float4 qcw[4], kcw[4];
        float qx0[4], qx1[4], qx2[4], kx0[4], kx1[4], kx2[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            const int cq = kh * 128 + d;
            const int ck = 2048 + cq;
            qcw[i] = *(const float4 *)(convw + cq * 4);
            kcw[i] = *(const float4 *)(convw + ck * 4);
            qx0[i] = ld_in(t0 - 3, cq); qx1[i] = ld_in(t0 - 2, cq); qx2[i] = ld_in(t0 - 1, cq);
            kx0[i] = ld_in(t0 - 3, ck); kx1[i] = ld_in(t0 - 2, ck); kx2[i] = ld_in(t0 - 1, ck);
        }
        float dtb = 0.f, sa = 0.f;
        const int h_ab = kh + 16 * lane;
        if (lane < 2) { dtb = dt_bias[h_ab]; sa = ssm_a[h_ab]; }
        for (int s = 0; s < nt; ++s) {
            const int t = t0 + s;
            float qv[4], kv[4];
            float qs = 0.f, ks = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane + 32 * i;
                const int cq = kh * 128 + d;
                const int ck = 2048 + cq;
                const float qx3 = (float) qkvz[(long long) t * ld + cq];
                const float kx3 = (float) qkvz[(long long) t * ld + ck];
                qv[i] = silu(qx0[i] * qcw[i].x + qx1[i] * qcw[i].y + qx2[i] * qcw[i].z + qx3 * qcw[i].w);
                kv[i] = silu(kx0[i] * kcw[i].x + kx1[i] * kcw[i].y + kx2[i] * kcw[i].z + kx3 * kcw[i].w);
                qx0[i] = qx1[i]; qx1[i] = qx2[i]; qx2[i] = qx3;
                kx0[i] = kx1[i]; kx1[i] = kx2[i]; kx2[i] = kx3;
                qs += qv[i] * qv[i]; ks += kv[i] * kv[i];
            }
            qs = warp_sum(qs); ks = warp_sum(ks);
            const float qr = 1.f / sqrtf(qs + eps), kr = 1.f / sqrtf(ks + eps);
            float dqk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane + 32 * i;
                const float a = qv[i] * qr, b = kv[i] * kr;
                qn[((long long) t * 16 + kh) * 128 + d] = a;
                kn[((long long) t * 16 + kh) * 128 + d] = b;
                dqk += a * b;
            }
            dqk = warp_sum(dqk);
            if (lane == 0) kq[t * 16 + kh] = dqk;
            if (lane < 2) {
                const float al = ab[(long long) t * ldab + h_ab] + dtb;
                const float sp = al > 20.f ? al : log1pf(expf(al));
                eg[t * 32 + h_ab] = expf(sp * sa);
                beta[t * 32 + h_ab] = sigm(ab[(long long) t * ldab + 32 + h_ab]);
            }
        }
    } else {
        // 16 waves cover 4096 v channels = 256 channels/wave = 8 channels/lane (1:1 balance with q/k waves!)
        const int c0 = (w - 16) * 256;
        for (int i = 0; i < 8; ++i) {
            const int vc = c0 + lane + 32 * i;
            const int c = 4096 + vc;
            const float4 cw = *(const float4 *)(convw + c * 4);
            float x0 = ld_in(t0 - 3, c), x1 = ld_in(t0 - 2, c), x2 = ld_in(t0 - 1, c);
            for (int s = 0; s < nt; ++s) {
                const int t = t0 + s;
                const float x3 = (float) qkvz[(long long) t * ld + c];
                vout[(long long) t * 4096 + vc] = silu(x0 * cw.x + x1 * cw.y + x2 * cw.z + x3 * cw.w);
                x0 = x1; x1 = x2; x2 = x3;
            }
        }
    }
}

// ============================================================================
// OPT-D: LPT Descending-Size Persistent MoE Tile Scan (XTX_Q4_MOE_LPT=1, default on)
// Orders BM=128 tiles (full 128 -> 97..127 -> 65..96) and BM=64 tiles
// (64 -> 41..63 -> 21..40 -> 1..20) largest-first to eliminate tail-drain,
// with configurable split_th (default 64, testable 72/80/96 via XTX_Q4_MOE_SPLIT).
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) moe_scan_lpt(
        int * __restrict__ counts, int * __restrict__ cursor,
        int * __restrict__ tiles, int * __restrict__ ntiles, int split_th) {
    __shared__ int sc[256];
    __shared__ int bin[7][256];
    const int e = threadIdx.x;
    const int c = counts[e];
    counts[e] = 0;

    const int n128_full = c / 128;
    const int rem = c - n128_full * 128;
    int b0 = n128_full, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    int r128 = 0, r64a = 0, r64b = 0;

    if (rem > split_th) {
        r128 = rem;
        if (rem >= 97) b1 = 1; else b2 = 1;
    } else if (rem > 64) {
        r64a = 64; r64b = rem - 64;
        b3 = 1;
        if (r64b >= 41) b4 = 1; else if (r64b >= 21) b5 = 1; else b6 = 1;
    } else if (rem > 0) {
        r64a = rem;
        if (rem == 64) b3 = 1; else if (rem >= 41) b4 = 1; else if (rem >= 21) b5 = 1; else b6 = 1;
    }

    sc[e] = c;
    bin[0][e] = b0; bin[1][e] = b1; bin[2][e] = b2;
    bin[3][e] = b3; bin[4][e] = b4; bin[5][e] = b5; bin[6][e] = b6;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int ac = e >= o ? sc[e - o] : 0;
        int ab[7];
#pragma unroll
        for (int k = 0; k < 7; ++k) ab[k] = e >= o ? bin[k][e - o] : 0;
        __syncthreads();
        sc[e] += ac;
#pragma unroll
        for (int k = 0; k < 7; ++k) bin[k][e] += ab[k];
        __syncthreads();
    }

    const int tot0 = bin[0][255], tot1 = bin[1][255], tot2 = bin[2][255];
    const int tot3 = bin[3][255], tot4 = bin[4][255], tot5 = bin[5][255], tot6 = bin[6][255];
    const int tot128 = tot0 + tot1 + tot2;
    const int tot64  = tot3 + tot4 + tot5 + tot6;
    const int off[7] = {
        0, tot0, tot0 + tot1,
        tot128, tot128 + tot3, tot128 + tot3 + tot4, tot128 + tot3 + tot4 + tot5
    };

    const int row0 = sc[e] - c;
    cursor[e] = row0;
    int r = row0;

    if (n128_full > 0) {
        const int p0 = off[0] + bin[0][e] - b0;
        for (int i = 0; i < n128_full; ++i) {
            tiles[3 * (p0 + i) + 0] = e;
            tiles[3 * (p0 + i) + 1] = r;
            tiles[3 * (p0 + i) + 2] = 128;
            r += 128;
        }
    }
    if (r128 > 0) {
        const int bk = r128 >= 97 ? 1 : 2;
        const int p = off[bk] + bin[bk][e] - 1;
        tiles[3 * p + 0] = e; tiles[3 * p + 1] = r; tiles[3 * p + 2] = r128;
        r += r128;
    }
    if (r64a > 0) {
        const int bk = r64a == 64 ? 3 : (r64a >= 41 ? 4 : (r64a >= 21 ? 5 : 6));
        const int p = off[bk] + bin[bk][e] - 1;
        tiles[3 * p + 0] = e; tiles[3 * p + 1] = r; tiles[3 * p + 2] = r64a;
        r += r64a;
    }
    if (r64b > 0) {
        const int bk = r64b >= 41 ? 4 : (r64b >= 21 ? 5 : 6);
        const int p = off[bk] + bin[bk][e] - 1;
        tiles[3 * p + 0] = e; tiles[3 * p + 1] = r; tiles[3 * p + 2] = r64b;
    }
    if (e == 255) {
        ntiles[0] = tot128;
        ntiles[1] = tot64;
        ntiles[2] = 0;
        ntiles[3] = tot128 + tot64;
        for (int k = 4; k < 16; ++k) ntiles[k] = 0;
    }
}

// ============================================================================
// BLOCK 7: Two-stage parallel WY GDN prefill scan (XTX_Q4_GDN_WY)
// ============================================================================
// Stage 1 (gdn_wy_prep, grid (ceil(T/32), 32) x 256): computes chunk-local L, M, T = (I+L)^{-1}, W = T diag(beta*gam) K,
//   U = T diag(beta) V, and scalars (gam, exp(cum[31]-cum[s])) in full parallel across all chunks and heads (no 4x jb redundancy).
// Stage 2 (gdn_scan_wy, grid (32, 4) x 256, LDS 25.3 KB < 32 KB -> 2 WGs/WGP): sequential state recurrence over chunks
//   with D = U - W S0^T, O = gam Q S0^T + M D, S_new = gam_C S0 + Dc^T K (zero logf/expf/triangular solve in serial loop).
#define WY_GC 32
#define WY_GKP 136
#define WY_GSP 36
#define WY_GFP 34
static __device__ __forceinline__ h16x16 wy_frag_x16f(const _Float16 * p) {
    struct U8 { uint4 a, b; } u{*(const uint4 *)p, *(const uint4 *)(p + 8)};
    return __builtin_bit_cast(h16x16, u);
}
extern "C" __global__ void __launch_bounds__(256) gdn_wy_prep(const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ kq, const float * __restrict__ v, const float * __restrict__ eg, const float * __restrict__ beta,
        int T, _Float16 * __restrict__ wy_w, _Float16 * __restrict__ wy_u, _Float16 * __restrict__ wy_m, float * __restrict__ wy_sc) {
    __shared__ _Float16 Ks[WY_GC * WY_GKP];
    __shared__ union {
        struct { _Float16 Qs[WY_GC * WY_GKP]; float Gk[WY_GC * WY_GFP]; } qg;
        _Float16 Xt[128 * WY_GSP];
    } sh;
    __shared__ _Float16 Tm[WY_GC * WY_GSP], Aux[WY_GC * WY_GSP];
    __shared__ float cum[WY_GC], gam[WY_GC], bet[WY_GC], kqs[WY_GC];
    const int chunk = blockIdx.x, h = blockIdx.y, kh = h & 15, c0 = chunk * WY_GC;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lc = lane & 15, hf = lane >> 4;
    const long long ch_idx = (long long) chunk * 32 + h;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f), qv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < T) {
            kv = *(const float4 *)(kn + ((long long) t * 16 + kh) * 128 + c);
            qv = *(const float4 *)(qn + ((long long) t * 16 + kh) * 128 + c);
        }
        Ks[s * WY_GKP + c] = (_Float16) kv.x; Ks[s * WY_GKP + c + 1] = (_Float16) kv.y;
        Ks[s * WY_GKP + c + 2] = (_Float16) kv.z; Ks[s * WY_GKP + c + 3] = (_Float16) kv.w;
        sh.qg.Qs[s * WY_GKP + c] = (_Float16) qv.x; sh.qg.Qs[s * WY_GKP + c + 1] = (_Float16) qv.y;
        sh.qg.Qs[s * WY_GKP + c + 2] = (_Float16) qv.z; sh.qg.Qs[s * WY_GKP + c + 3] = (_Float16) qv.w;
    }
    if (tid < 32) {
        const int t = c0 + tid;
        const float sg_g = t < T ? eg[t * 32 + h] : 1.f;
        const float sg_b = t < T ? beta[t * 32 + h] : 0.f;
        const float sg_kq = t < T ? kq[t * 16 + kh] : 0.f;
        float l = logf(fmaxf(sg_g, 1e-30f));
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) { const float x = __shfl_up(l, off, 32); if (lane >= off) l += x; }
        const float gC = __shfl(l, 31, 32);
        const float gm = expf(l);
        cum[tid] = l; gam[tid] = gm; bet[tid] = sg_b; kqs[tid] = sg_kq;
        wy_sc[ch_idx * 64 + tid] = gm;
        wy_sc[ch_idx * 64 + 32 + tid] = expf(gC - l);
    }
    for (int i = tid; i < WY_GC * WY_GSP / 8; i += 256) ((uint4 *) Tm)[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    // 1. Waves 0..3: L = tril(beta * exp(cum_t - cum_c) * K K^T); Waves 4..7: M -> global wy_m
    {
        const int kind = w >> 2, tl = w & 3, tt = tl >> 1, tj = tl & 1;
        const _Float16 * Ap = (kind ? sh.qg.Qs : Ks) + (tt * 16 + lc) * WY_GKP;
        const _Float16 * Bp = Ks + (tj * 16 + lc) * WY_GKP;
        f32x8 acc = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) acc = wmma(wy_frag_x16f(Ap + ks * 16), wy_frag_x16f(Bp + ks * 16), acc);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = tt * 16 + 2 * e + hf, c = tj * 16 + lc;
            if (kind == 0) sh.qg.Gk[t * WY_GFP + c] = c < t ? bet[t] * expf(cum[t] - cum[c]) * acc[e] : 0.f;
            else wy_m[ch_idx * 1024 + t * 32 + c] = (_Float16)(c < t ? expf(cum[t] - cum[c]) * acc[e] : c == t ? kqs[t] : 0.f);
        }
    }
    __syncthreads();
    // 2. T = (I + L)^{-1} in 16x16 blocks: T11, T22 (wave 0 forward sub), -L21 -> Aux[16..31], T11^T -> Aux[0..15]
    if (w == 0) {
        const int b0 = (lane >> 4) * 16, cc = lane & 15;
        float t[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            float a0 = r == cc ? 1.f : 0.f, a1 = 0.f;
#pragma unroll
            for (int q = 0; q < r; q += 2) { a0 -= sh.qg.Gk[(b0 + r) * WY_GFP + b0 + q] * t[q]; if (q + 1 < r) a1 -= sh.qg.Gk[(b0 + r) * WY_GFP + b0 + q + 1] * t[q + 1]; }
            t[r] = a0 + a1;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const _Float16 tv = (_Float16) t[r];
            Tm[(b0 + r) * WY_GSP + b0 + cc] = tv;
            if (b0 == 0) Aux[cc * WY_GSP + r] = tv;
        }
    } else {
        for (int idx = tid - 32; idx < 256; idx += 224) Aux[(16 + (idx >> 4)) * WY_GSP + (idx & 15)] = (_Float16)(-sh.qg.Gk[(16 + (idx >> 4)) * WY_GFP + (idx & 15)]);
    }
    __syncthreads();
    // P21 = (-L21) @ T11 -> P21^T in Aux[0..15], then T21 = T22 @ P21 -> Tm[16..31, 0..15]
    if (w == 0) {
        f32x8 p21 = {};
        p21 = wmma(wy_frag_x16f(Aux + (16 + lc) * WY_GSP), wy_frag_x16f(Aux + lc * WY_GSP), p21);
#pragma unroll
        for (int e = 0; e < 8; ++e) Aux[lc * WY_GSP + 2 * e + hf] = (_Float16) p21[e];
    }
    __syncthreads();
    if (w == 0) {
        f32x8 t21 = {};
        t21 = wmma(wy_frag_x16f(Tm + (16 + lc) * WY_GSP + 16), wy_frag_x16f(Aux + lc * WY_GSP), t21);
#pragma unroll
        for (int e = 0; e < 8; ++e) Tm[(16 + 2 * e + hf) * WY_GSP + lc] = (_Float16) t21[e];
    }
    __syncthreads();
    // 3. W = T @ (diag(beta * gam) K) -> wy_w[ch_idx][32][128]
    for (int idx = tid; idx < 32 * 128; idx += 256) {
        const int s = idx >> 7, d = idx & 127;
        sh.Xt[d * WY_GSP + s] = (_Float16)(bet[s] * gam[s] * (float) Ks[s * WY_GKP + d]);
    }
    __syncthreads();
    {
        const int d = w * 16 + lc;
        const h16x16 x0 = wy_frag_x16f(sh.Xt + d * WY_GSP);
        const h16x16 x1 = wy_frag_x16f(sh.Xt + d * WY_GSP + 16);
        f32x8 w0 = wmma(wy_frag_x16f(Tm + lc * WY_GSP), x0, f32x8{});
        f32x8 w1 = wmma(wy_frag_x16f(Tm + (16 + lc) * WY_GSP), x0, f32x8{});
        w1 = wmma(wy_frag_x16f(Tm + (16 + lc) * WY_GSP + 16), x1, w1);
        _Float16 * wd = wy_w + ch_idx * 4096;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            wd[(2 * e + hf) * 128 + d] = (_Float16) w0[e];
            wd[(16 + 2 * e + hf) * 128 + d] = (_Float16) w1[e];
        }
    }
    __syncthreads();
    // 4. U = T @ (diag(beta) V) -> wy_u[ch_idx][jb 0..3][32][32]
    for (int r = 0; r < 4; ++r) {
        const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
        float4 vv = t < T ? *(const float4 *)(v + ((long long) t * 32 + h) * 128 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float bs = bet[s];
        sh.Xt[(c + 0) * WY_GSP + s] = (_Float16)(bs * vv.x); sh.Xt[(c + 1) * WY_GSP + s] = (_Float16)(bs * vv.y);
        sh.Xt[(c + 2) * WY_GSP + s] = (_Float16)(bs * vv.z); sh.Xt[(c + 3) * WY_GSP + s] = (_Float16)(bs * vv.w);
    }
    __syncthreads();
    {
        const int d = w * 16 + lc, jb = w >> 1, cj = (w & 1) * 16 + lc;
        const h16x16 x0 = wy_frag_x16f(sh.Xt + d * WY_GSP);
        const h16x16 x1 = wy_frag_x16f(sh.Xt + d * WY_GSP + 16);
        f32x8 u0 = wmma(wy_frag_x16f(Tm + lc * WY_GSP), x0, f32x8{});
        f32x8 u1 = wmma(wy_frag_x16f(Tm + (16 + lc) * WY_GSP), x0, f32x8{});
        u1 = wmma(wy_frag_x16f(Tm + (16 + lc) * WY_GSP + 16), x1, u1);
        _Float16 * ud = wy_u + ch_idx * 4096 + jb * 1024;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            ud[(2 * e + hf) * 32 + cj] = (_Float16) u0[e];
            ud[(16 + 2 * e + hf) * 32 + cj] = (_Float16) u1[e];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) gdn_scan_wy(const float * __restrict__ qn, const float * __restrict__ kn,
        const _Float16 * __restrict__ wy_w, const _Float16 * __restrict__ wy_u, const _Float16 * __restrict__ wy_m,
        const float * __restrict__ wy_sc, float * __restrict__ state, const int * __restrict__ par, long long slot_stride,
        int T, float * __restrict__ o) {
    __shared__ __attribute__((aligned(16))) _Float16 S16[32 * WY_GKP], A16[WY_GC * WY_GKP];
    __shared__ __attribute__((aligned(16))) _Float16 M16[WY_GC * WY_GSP], D16[32 * WY_GSP], Dc16[32 * WY_GSP];
    __shared__ float gam[WY_GC], dsc[WY_GC];
    const int h = blockIdx.x, kh = h & 15, jb = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int lc = lane & 15, hf = lane >> 4;
    state += par[0] * slot_stride;
    float * sg = state + ((long long) h * 128 + jb * 32) * 128;
    f32x8 as[2];
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            as[jt][e] = sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc];
            S16[(jt * 16 + 2 * e + hf) * WY_GKP + w * 16 + lc] = (_Float16) as[jt][e];
        }
    const int nc = (T + WY_GC - 1) / WY_GC;
    for (int chunk = 0; chunk < nc; ++chunk) {
        const int c0 = chunk * WY_GC;
        const long long ch_idx = (long long) chunk * 32 + h;
        __syncthreads();
        {
            const _Float16 * wp = wy_w + ch_idx * 4096;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int idx = tid + 256 * r, s = idx >> 4, c = (idx & 15) * 8;
                *(uint4 *)(A16 + s * WY_GKP + c) = *(const uint4 *)(wp + s * 128 + c);
            }
            const _Float16 * mp = wy_m + ch_idx * 1024;
            const int ms = tid >> 3, mc = (tid & 7) * 4;
            *(uint2 *)(M16 + ms * WY_GSP + mc) = *(const uint2 *)(mp + ms * 32 + mc);
            if (tid < 32) {
                gam[tid] = wy_sc[ch_idx * 64 + tid];
                dsc[tid] = wy_sc[ch_idx * 64 + 32 + tid];
            }
        }
        __syncthreads();
        float4 qv[8], kv[8];
        if (w < 4) {
            const int tt = w >> 1, tj = w & 1;
            const _Float16 * Ap = A16 + (tt * 16 + lc) * WY_GKP;
            const _Float16 * Bp = S16 + (tj * 16 + lc) * WY_GKP;
            f32x8 ws = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) ws = wmma(wy_frag_x16f(Ap + ks * 16), wy_frag_x16f(Bp + ks * 16), ws);
            const _Float16 * up = wy_u + ch_idx * 4096 + jb * 1024;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = tt * 16 + 2 * e + hf, c = tj * 16 + lc;
                const float d = (float) up[t * 32 + c] - ws[e];
                D16[c * WY_GSP + t] = (_Float16) d;
                Dc16[c * WY_GSP + t] = (_Float16)(dsc[t] * d);
            }
        } else {
            const int t4 = tid - 128;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = t4 + 128 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
                qv[r] = t < T ? *(const float4 *)(qn + ((long long) t * 16 + kh) * 128 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
        if (w >= 4) {
            const int t4 = tid - 128;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = t4 + 128 * r, s = idx >> 5, c = (idx & 31) * 4;
                A16[s * WY_GKP + c] = (_Float16) qv[r].x; A16[s * WY_GKP + c + 1] = (_Float16) qv[r].y;
                A16[s * WY_GKP + c + 2] = (_Float16) qv[r].z; A16[s * WY_GKP + c + 3] = (_Float16) qv[r].w;
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = tid + 128 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
                kv[r] = t < T ? *(const float4 *)(kn + ((long long) t * 16 + kh) * 128 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
        if (w >= 4) {
            const int tl = w - 4, tt = tl >> 1, tj = tl & 1;
            const _Float16 * Ap = A16 + (tt * 16 + lc) * WY_GKP;
            const _Float16 * Bp = S16 + (tj * 16 + lc) * WY_GKP;
            f32x8 oo = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) oo = wmma(wy_frag_x16f(Ap + ks * 16), wy_frag_x16f(Bp + ks * 16), oo);
#pragma unroll
            for (int e = 0; e < 8; ++e) oo[e] *= gam[tt * 16 + 2 * e + hf];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                oo = wmma(wy_frag_x16f(M16 + (tt * 16 + lc) * WY_GSP + ks * 16), wy_frag_x16f(D16 + (tj * 16 + lc) * WY_GSP + ks * 16), oo);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = c0 + tt * 16 + 2 * e + hf;
                if (t < T) o[((long long) t * 32 + h) * 128 + jb * 32 + tj * 16 + lc] = oo[e] * 0.08838834764831845f;
            }
        }
        __syncthreads();
        if (w < 4) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = tid + 128 * r, s = idx >> 5, c = (idx & 31) * 4;
                A16[s * WY_GKP + c] = (_Float16) kv[r].x; A16[s * WY_GKP + c + 1] = (_Float16) kv[r].y;
                A16[s * WY_GKP + c + 2] = (_Float16) kv[r].z; A16[s * WY_GKP + c + 3] = (_Float16) kv[r].w;
            }
        }
        __syncthreads();
        {
            const float gCm = gam[WY_GC - 1];
            h16x16 kt[2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int k = 0; k < 16; ++k) kt[ks][k] = A16[(ks * 16 + k) * WY_GKP + w * 16 + lc];
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                f32x8 a = as[jt];
#pragma unroll
                for (int e = 0; e < 8; ++e) a[e] *= gCm;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    a = wmma(wy_frag_x16f(Dc16 + (jt * 16 + lc) * WY_GSP + ks * 16), kt[ks], a);
                as[jt] = a;
#pragma unroll
                for (int e = 0; e < 8; ++e) S16[(jt * 16 + 2 * e + hf) * WY_GKP + w * 16 + lc] = (_Float16) a[e];
            }
        }
    }
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc] = as[jt][e];
}
