// Big-4 RDNA3 (gfx1100) optimization suite for Qwen4-35B-A3B:
//   Block 1 (XTX_Q4_HC_F16):    FP16 Hyper-Connection residual stream R in prefill (vectorized 16B loads/stores)
//   Block 2 (XTX_Q4_REPACK):    Load-time Wave32/WMMA-native repacked weight layouts (SoA 32x32 / 32x256 tiles)
//   Block 3 (XTX_Q4_MOE_PERSIST): Adaptive multi-BM (128/64/32) LPT persistent work-stealing MoE WMMA GEMM
//   Block 4 (XTX_Q4_MEGA):      96-CU persistent decode megakernel with monotonic generation barriers
#include "qtypes.h"

#define B4_D 2048
#define B4_HC 4
#define B4_HD (B4_HC * B4_D)
#define B4_LI 384
#define B4_BAR_SPINS 8000000u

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
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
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
static __device__ __forceinline__ void wave_quant(float v, int8_t * q, float * d, int i) {
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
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
// BLOCK 2: Wave32 / WMMA-Native Repacked Weights (XTX_Q4_REPACK)
// Layout: (RN = 32 rows) x (QK cols) SoA micro-tiles, tile-major [tn = row/32][kb = k/QK]
// EXACT same byte size as GGUF (0 MB extra VRAM), 100% coalesced Wave32 aligned loads,
// 2.6x fewer bytes loaded on Q6_K, 2x fewer q bytes loaded on Q4_K, 100% BIT-EXACT!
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

static __device__ __forceinline__ uint16_t ld_u16_via32(const uint8_t * base, int lane) {
    const uint32_t w = WLD(uint32_t, base + (lane & ~1) * 2);
    return (uint16_t)((lane & 1) ? (w >> 16) : (w & 0xFFFFu));
}
static __device__ __forceinline__ uint8_t ld_u8_via32(const uint8_t * base, int lane) {
    const uint32_t w = WLD(uint32_t, base + (lane & ~3));
    return (uint8_t)((w >> (8 * (lane & 3))) & 0xFFu);
}

// Wave32-coalesced SoA micro-tile (32 rows x T::QK) loaders + deqr (WMMA) + dotr (GEMV)
template <class T> struct RepL { static constexpr bool IS_RP = true; };

// 1. Q8_0_RP (32 x 34 = 1088 B): [0..64) d[32] u16 | [64..576) q0[32] uint4 | [576..1088) q1[32] uint4
template <> struct RepL<T_Q8_0> {
    static constexpr bool IS_RP = true;
    struct R { u32x4e q0, q1; uint16_t d; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int) {
        return R{WLD(u32x4e, tile + 64 + lane * 16), WLD(u32x4e, tile + 576 + lane * 16), ld_u16_via32(tile, lane)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 *) {
        const _Float16 d = __builtin_bit_cast(_Float16, r.d);
        const h2v d2 = {d, d}, c = h2s(1152.f);
        const uint32_t q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = q[j] ^ 0x80808080u;
            o[2 * j] = hu((uh(mag_lo(w)) - c) * d2);
            o[2 * j + 1] = hu((uh(mag_hi(w)) - c) * d2);
        }
    }
    static __device__ __forceinline__ float dotr(const R & r, int, const int u[8], float xd, const uint8_t *) {
        int s = 0;
        s = DOT4SS(r.q0.x, u[0], s); s = DOT4SS(r.q0.y, u[1], s);
        s = DOT4SS(r.q0.z, u[2], s); s = DOT4SS(r.q0.w, u[3], s);
        s = DOT4SS(r.q1.x, u[4], s); s = DOT4SS(r.q1.y, u[5], s);
        s = DOT4SS(r.q1.z, u[6], s); s = DOT4SS(r.q1.w, u[7], s);
        return h2f(r.d) * xd * (float) s;
    }
};

// 2. Q6_K_RP (32 x 210 = 6720 B):
//    [0..64) d[32] u16 | [64..576) sc[8][32] u16 | [576..4672) ql[8][32] uint4 | [4672..6720) qh[8][32] uint2
template <> struct RepL<T_Q6_K> {
    static constexpr bool IS_RP = true;
    struct R { u32x4e ql; u32x2e qh; uint16_t sc, d; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int c) {
        return R{WLD(u32x4e, tile + 576 + c * 512 + lane * 16), WLD(u32x2e, tile + 4672 + c * 256 + lane * 8),
                 ld_u16_via32(tile + 64 + c * 64, lane), ld_u16_via32(tile, lane)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 *) {
        const float d = h2f(r.d);
        const float dl0 = d * (float)(int8_t)(r.sc & 0xFF), dl1 = d * (float)(int8_t)(r.sc >> 8);
        const uint32_t W[4] = {r.ql.x, r.ql.y, r.ql.z, r.ql.w};
        const uint32_t H[2] = {r.qh.x, r.qh.y};
        const h2v cc = h2s(1056.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = ((W[j >> 1] >> ((j & 1) ? 4 : 0)) & 0x0F0F0F0Fu) | (((H[j >> 2] >> (2 * (j & 3))) & 0x03030303u) << 4);
            const float dl = j < 4 ? dl0 : dl1;
            o[2 * j] = mulh2(uh(mag_lo(q)) - cc, dl);
            o[2 * j + 1] = mulh2(uh(mag_hi(q)) - cc, dl);
        }
    }
    static __device__ __forceinline__ float dotr(const R & r, int, const int u[8], float xd, const uint8_t *) {
        const uint32_t W[4] = {r.ql.x, r.ql.y, r.ql.z, r.ql.w};
        const uint32_t H[2] = {r.qh.x, r.qh.y};
        int s0 = 0, s1 = 0, x0 = 0, x1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ((W[j >> 1] >> ((j & 1) ? 4 : 0)) & 0x0F0F0F0Fu) | (((H[0] >> (2 * j)) & 0x03030303u) << 4);
            s0 = DOT4US(q, u[j], s0); x0 = DOT4SS(0x01010101u, u[j], x0);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            const uint32_t q = ((W[j >> 1] >> ((j & 1) ? 4 : 0)) & 0x0F0F0F0Fu) | (((H[1] >> (2 * (j - 4))) & 0x03030303u) << 4);
            s1 = DOT4US(q, u[j], s1); x1 = DOT4SS(0x01010101u, u[j], x1);
        }
        const int sc0 = (int)(int8_t)(r.sc & 0xFF), sc1 = (int)(int8_t)(r.sc >> 8);
        return h2f(r.d) * xd * (float)(sc0 * (s0 - 32 * x0) + sc1 * (s1 - 32 * x1));
    }
};

// 3. IQ3_XXS_RP (32 x 98 = 3136 B): [0..64) d[32] u16 | [64..2112) q[8][32] uint2 | [2112..3136) aux[8][32] u32
template <> struct RepL<T_IQ3_XXS> {
    static constexpr bool IS_RP = true;
    struct R { u32x2e q; uint32_t aux; uint16_t d; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int ib) {
        return R{WLD(u32x2e, tile + 64 + ib * 256 + lane * 8), WLD(uint32_t, tile + 2112 + ib * 128 + lane * 4),
                 ld_u16_via32(tile, lane)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint4 * st = tab + 128;
        const _Float16 d = __builtin_bit_cast(_Float16, r.d);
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
    static __device__ __forceinline__ float dotr(const R & r, int, const int u[8], float xd, const uint8_t * tab) {
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? r.q.x : r.q.y;
            const uint32_t i1 = (qw >> (16*(l & 1))) & 0xFF, i2 = (qw >> (16*(l & 1) + 8)) & 0xFF;
            const uint32_t sb = iq3xxs_signs(r.aux, l);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i1], sb), u[2*l], s);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i2], sb >> 4), u[2*l + 1], s);
        }
        return h2f(r.d) * xd * (float) __mul24(s, (int)(2*(r.aux >> 28) + 1)) * 0.25f;
    }
};

// 4. IQ4_XS_RP (32 x 136 = 4352 B): [0..256) h[32] uint2 | [256..4352) q[8][32] uint4
template <> struct RepL<T_IQ4_XS> {
    static constexpr bool IS_RP = true;
    struct R { u32x2e h; u32x4e q; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int ib) {
        return R{WLD(u32x2e, tile + lane * 8), WLD(u32x4e, tile + 256 + ib * 512 + lane * 16)};
    }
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
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int u[8], float xd, const uint8_t *) {
        const uint32_t q[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        const uint32_t * kv = (const uint32_t *) kv_iq4nl_aligned;
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = table16(q[k], kv);
            s = DOT4SS(v.x, u[k], s);
            s = DOT4SS(v.y, u[k + 4], s);
        }
        const int ls = (int)(((r.h.y >> (8*(ib >> 1) + 4*(ib & 1))) & 0xF) | (((r.h.x >> (16 + 2*ib)) & 3) << 4)) - 32;
        return h2f(r.h.x & 0xFFFF) * xd * (float) __mul24(s, ls);
    }
};

// 5. Q4_K_RP (32 x 144 = 4608 B): [0..512) h[32] uint4 | [512..4608) q_p[8][32] uint4 (2x fewer q loads!)
template <> struct RepL<T_Q4_K> {
    static constexpr bool IS_RP = true;
    struct R { u32x4e h, q; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int c) {
        return R{WLD(u32x4e, tile + lane * 16), WLD(u32x4e, tile + 512 + c * 512 + lane * 16)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);
        const float d1 = h2f(r.h.x & 0xFFFF) * (float) sc, m1 = h2f(r.h.x >> 16) * (float) m;
        const uint32_t W[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (W[t >> 1] >> ((t & 1) ? 4 : 0)) & 0x0F0F0F0Fu;
            const h2v x0 = uh(mag_lo(w)) - cc, x1 = uh(mag_hi(w)) - cc;
            o[2*t] = hu(h2v{(_Float16) __builtin_fmaf((float) x0[0], d1, -m1), (_Float16) __builtin_fmaf((float) x0[1], d1, -m1)});
            o[2*t + 1] = hu(h2v{(_Float16) __builtin_fmaf((float) x1[0], d1, -m1), (_Float16) __builtin_fmaf((float) x1[1], d1, -m1)});
        }
    }
    static __device__ __forceinline__ float dotr(const R & r, int c, const int u[8], float xd, const uint8_t *) {
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);
        const uint32_t W[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
        int s = 0, xs = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (W[t >> 1] >> ((t & 1) ? 4 : 0)) & 0x0F0F0F0Fu;
            s = DOT4US(w, u[t], s);
            xs = DOT4US(0x01010101u, u[t], xs);
        }
        return xd * (h2f(r.h.x & 0xFFFF) * (float) __mul24(s, sc) - h2f(r.h.x >> 16) * (float) __mul24(xs, m));
    }
};

// 6. IQ3_S_RP (32 x 110 = 3520 B):
//    [0..64) d[32] u16 | [64..192) sc[32] u32 | [192..2240) q[8][32] uint2 | [2240..3264) sg[8][32] u32 | [3264..3520) qh[8][32] u8
template <> struct RepL<T_IQ3_S> {
    static constexpr bool IS_RP = true;
    struct R { u32x2e q; uint32_t sg, sc; uint16_t d; uint8_t qh; };
    static __device__ __forceinline__ R load(const uint8_t * tile, int lane, int ib) {
        return R{WLD(u32x2e, tile + 192 + ib * 256 + lane * 8), WLD(uint32_t, tile + 2240 + ib * 128 + lane * 4),
                 WLD(uint32_t, tile + 64 + lane * 4), ld_u16_via32(tile, lane), ld_u8_via32(tile + 3264 + ib * 32, lane)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint2 * sn = (const uint2 *)(tab + 256);
        const _Float16 d = __builtin_bit_cast(_Float16, r.d);
        const int scv = (r.sc >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xF;
        const h2v d2 = {d, d}, f2 = h2s((float)(1 + 2 * scv));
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
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int u[8], float xd, const uint8_t * tab) {
        const int sc = 1 + 2 * ((r.sc >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xF);
        int s = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? r.q.x : r.q.y;
            const uint32_t i1 = ((qw >> (16*(il & 1))) & 0xFF) | (((r.qh >> (2*il)) & 1) << 8);
            const uint32_t i2 = ((qw >> (16*(il & 1) + 8)) & 0xFF) | (((r.qh >> (2*il + 1)) & 1) << 8);
            const uint32_t sb = r.sg >> (8*il);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i1], sb), u[2*il], s);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i2], sb >> 4), u[2*il + 1], s);
        }
        return h2f(r.d) * xd * (float) __mul24(s, sc);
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

// Block 2: Standard grid GEMM entrypoints on RepL<T> (dense & standard tiled MoE)
template <class T, int BM, bool SW, bool YH>
static __device__ __forceinline__ void gemm_rp_entry(const uint8_t * __restrict__ W, long long estride, int K,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows, float * __restrict__ Y, int ldy, int M,
        const int * __restrict__ tiles, const int * __restrict__ ntiles, _Float16 * __restrict__ Y16) {
    __shared__ __attribute__((aligned(16))) _Float16 Ws[128 * B4_GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * B4_GLDK];
    constexpr int LT = B4Tab<T>::LT;
    __shared__ uint4 Tl[LT > 0 ? LT : 1];
    int e = 0, r0, nr;
    if (tiles) {
        if ((int) blockIdx.x >= ntiles[0]) return;
        e = tiles[3 * blockIdx.x]; r0 = tiles[3 * blockIdx.x + 1]; nr = tiles[3 * blockIdx.x + 2];
    } else {
        r0 = blockIdx.x * BM; nr = min(BM, M - r0);
    }
    if constexpr (LT > 0) { B4Tab<T>::init(Tl, threadIdx.x); __syncthreads(); }
    const int n_half = (int) gridDim.y * 64;
    gemm_tile_run<T, RepL<T>, BM, SW, YH>(W, estride, K, n_half, X, ldx, xrows, Y, ldy, Y16, e, r0, nr, (int) blockIdx.y, Ws, Xs, Tl);
}

#define B4_GEMM_ARGS const uint8_t * W, long long es, int K, const _Float16 * X, int ldx, const int * xr
#define B4_GEMM_RP_TYPE(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m64(B4_GEMM_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 64, false, false>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt, nullptr); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m128(B4_GEMM_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 128, false, false>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt, nullptr); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m64_h(B4_GEMM_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 64, false, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt, nullptr); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m128_h(B4_GEMM_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 128, false, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt, nullptr); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m64_sw(B4_GEMM_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 64, true, false>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_rp_##name##_m128_sw(B4_GEMM_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_rp_entry<T, 128, true, false>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); }

#define B4_FOR_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K)
B4_FOR_TYPES(B4_GEMM_RP_TYPE)

// ----------------------------------------------------------------------------
// Block 2 Decode GEMV / GEMVB / MoE GEMV on RepL<T> (in-place, 0 MB extra VRAM!)
// Grid: (nrows / 32, nslots, 1) x 128 threads (4 waves of 32 lanes).
// Every wave processes the SAME 32 rows (lane = row inside tile), split across K/32 units,
// 100% coalesced 128B weight loads + scalar-cached xq[32], reduced across 4 waves in LDS.
// ----------------------------------------------------------------------------
template <class T, int NB>
static __device__ __forceinline__ void gemv_rp_impl(
        const uint8_t * __restrict__ W, long long estride, int K, int nrows,
        const int * __restrict__ ids, int nslots, int x_stride,
        const int8_t * __restrict__ xq, const float * __restrict__ xd, int xtok,
        float * __restrict__ y, int ytok, int y_slot_stride) {
    __shared__ float red[4][32];
    __shared__ uint8_t tab_s[T::TAB_BYTES > 0 ? T::TAB_BYTES : 4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if constexpr (T::TAB_BYTES > 0) {
        const uint32_t * src = (const uint32_t *) T::TAB();
        uint32_t * dst = (uint32_t *) tab_s;
        for (int i = tid; i < T::TAB_BYTES / 4; i += 128) dst[i] = src[i];
        __syncthreads();
    }
    const int tn = blockIdx.x, sl = blockIdx.y;
    const int row = tn * 32 + lane;
    const int nkb = K / T::QK;
    constexpr int GPB = T::QK / 32;
    constexpr int TILE_BYTES = 32 * T::BYTES;
    const int nunits = nkb * GPB;
    const int e = ids ? ids[sl] : 0;
    const uint8_t * w_tn = W + (long long) e * estride + (long long) tn * nkb * TILE_BYTES;
    const uint8_t * tab = T::TAB_BYTES > 0 ? tab_s : nullptr;

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;

    for (int unit = wave; unit < nunits; unit += 4) {
        const int kb = unit / GPB, sub = unit % GPB;
        const typename RepL<T>::R raw = RepL<T>::load(w_tn + (long long) kb * TILE_BYTES, lane, sub);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t * xqb = xq + (long long) b * xtok + (long long) sl * x_stride + unit * 32;
            const float xdb = xd[b * (xtok / 32) + sl * (x_stride / 32) + unit];
            int u[8];
            ldx8(xqb, u);
            acc[b] += RepL<T>::dotr(raw, sub, u, xdb, tab);
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        red[wave][lane] = acc[b];
        __syncthreads();
        if (wave == 0 && row < nrows) {
            y[(long long) b * ytok + (long long) sl * y_slot_stride + row] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
        }
        __syncthreads();
    }
}

#define B4_GEMV_RP_NB(name, T, NB) \
    extern "C" __global__ void __launch_bounds__(128) gemv_rp##NB##_##name( \
            const uint8_t * W, long long es, int K, int nrows, const int * ids, int nslots, int xs, \
            const int8_t * xq, const float * xd, int xtok, float * y, int ytok, int yss) { \
        gemv_rp_impl<T, NB>(W, es, K, nrows, ids, nslots, xs, xq, xd, xtok, y, ytok, yss); }
#define B4_GEMV_RP_TYPE(name, T) \
    B4_GEMV_RP_NB(name, T, 1) B4_GEMV_RP_NB(name, T, 2) B4_GEMV_RP_NB(name, T, 3) B4_GEMV_RP_NB(name, T, 4) B4_GEMV_RP_NB(name, T, 5)
B4_FOR_TYPES(B4_GEMV_RP_TYPE)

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
    B4_MP_ONE(raw, name, T, RawL<T>, 128) B4_MP_ONE(raw, name, T, RawL<T>, 64) B4_MP_ONE(raw, name, T, RawL<T>, 32) \
    B4_MP_ONE(rp,  name, T, RepL<T>, 128) B4_MP_ONE(rp,  name, T, RepL<T>, 64) B4_MP_ONE(rp,  name, T, RepL<T>, 32)

// Instantiate for the 4 MoE expert types + Q8_0 / Q6_K
B4_FOR_TYPES(B4_MP_TYPE)

// ============================================================================
// BLOCK 4: 96-CU Persistent Decode Megakernel (XTX_Q4_MEGA)
// Runs 1..3 consecutive GDN layers (30 of 40 layers in Qwen4!) in ONE launch of
// 96 workgroups x 256 threads (8 waves32/CU = guaranteed 100% co-resident on gfx1100),
// synchronized by monotonic single-atomic generation barriers (< 0.5 us each).
// ============================================================================

struct MegaGdnDesc {
    const uint8_t * mix_a_down;
    const uint8_t * mix_a_up;
    const float * mix_a_norm;
    const uint8_t * qkvz;
    const uint8_t * ab;
    const float * convw;
    const float * dt_bias;
    const float * ssm_a;
    const float * ssm_norm;
    const uint8_t * ssm_out;
    float * conv;
    float * state;
    const uint8_t * mix_f_down;
    const uint8_t * mix_f_up;
    const float * mix_f_norm;
    const uint8_t * router;
    const uint8_t * gu;
    const uint8_t * down;
    const uint8_t * gu_sh;
    const uint8_t * down_sh;
    long long es_gu;
    long long es_down;
    long long ssm_out_pf16;
    int mix_a_down_nrows;
    int mix_f_down_nrows;
    int na_entry;
    int q_qkvz;
    int q_ssm_out;
    int q_gu;
    int q_down;
    int q_gu_sh;
    int q_down_sh;
    int router_bf16;
    int rp_mask;
    int _pad;
};

struct MegaBufs {
    float * R;
    float * y;
    float * wts;
    float * li_a;
    float * li_f;
    int8_t * xnq;
    float * xnd;
    float * part;
    float * mf;
    int8_t * mq;
    float * md;
    float * proj;
    float * ab;
    float * of;
    int8_t * oq;
    float * od;
    float * router;
    int * ids;
    float * gu;
    float * gus;
    int8_t * aq;
    float * ad;
    const int * pos;
    const int * zero;
    unsigned * ctr;
    unsigned * err;
    long long slot_stride;
    float eps;
    int _pad;
};

// Monotonic single-atomic generation barrier across G = 96 persistent workgroups
static __device__ __forceinline__ void p_barrier(unsigned * ctr, unsigned & gen, unsigned n, unsigned * err) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned target = (++gen) * n;
        atomicAdd(ctr, 1u);
        unsigned spins = 0;
#pragma clang loop unroll(disable)
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (++spins > B4_BAR_SPINS) { if (err) atomicOr(err, 0x200u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
}

// Persistent unified GEMV helper: all WGs x 8 waves cooperatively compute nrows (x nslots) of W [nrows][K] (raw GGUF)
// 1 single instantiation per quant type inside q4_mega_gdn_b1 to stay in L1 I-cache with 0 VGPR spills.
template <class T>
static __device__ __forceinline__ void mega_gemv_any(
        const uint8_t * __restrict__ W, long long estride, int K, int nrows,
        const int * __restrict__ ids, int nslots,
        const int8_t * __restrict__ xq, const float * __restrict__ xd, int x_stride,
        float * __restrict__ y, int y_stride, uint8_t * tab_s) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int gwave = blockIdx.x * 8 + wave;
    const int nwaves = gridDim.x * 8;
    const int nkb = K / T::QK;
    const int nunits = nkb * T::UNITS;
    const long long rowbytes = (long long) nkb * T::BYTES;
    const uint8_t * tab = T::TAB();
    if constexpr (T::TAB_BYTES > 0) {
        const uint32_t * src = (const uint32_t *) tab;
        uint32_t * dst = (uint32_t *) tab_s;
        for (int i = tid; i < T::TAB_BYTES / 4; i += 256) dst[i] = src[i];
        __syncthreads();
        tab = tab_s;
    }
    if constexpr (T::TAB_BYTES == 0) {
        if (nslots == 1 && nrows <= 2048 && nunits >= 64) {
            for (int row = gwave; row < nrows; row += nwaves) {
                const uint8_t * wr = W + (long long) row * rowbytes;
                float acc = 0.f;
#pragma clang loop unroll(disable)
                for (int u = lane; u < nunits; u += 32) {
                    const int b0 = u / T::UNITS, uu0 = u % T::UNITS;
                    acc += dot<T>(wr + (long long) b0 * T::BYTES, uu0, xq + b0 * T::QK, xd + b0 * (T::QK / 32), tab);
                }
                acc = warp_sum(acc);
                if (lane == 0) y[row] = acc;
            }
            return;
        }
    }
    if constexpr (T::UNITS == 4) {
        if (nunits == 8 && (nrows & 3) == 0) {
            const int sub8 = lane & 7, rq = lane >> 3;
            const int rgrp = nrows >> 2;
            const int total = nslots * rgrp;
            const int b0 = sub8 / T::UNITS, uu0 = sub8 % T::UNITS;
            for (int idx = gwave; idx < total; idx += nwaves) {
                const int sl = nslots > 1 ? idx / rgrp : 0;
                const int rg = nslots > 1 ? idx - sl * rgrp : idx;
                const int e = ids ? ids[sl] : 0;
                const int row = rg * 4 + rq;
                const uint8_t * wr = W + (long long) e * estride + (long long) row * rowbytes;
                const int8_t * xqs = xq + (long long) sl * x_stride;
                const float * xds = xd + (long long) sl * (x_stride >> 5);
                float acc = dot<T>(wr + (long long) b0 * T::BYTES, uu0, xqs + b0 * T::QK, xds + b0 * (T::QK / 32), tab);
                acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
                if (sub8 == 0) y[(long long) sl * y_stride + row] = acc;
            }
            if constexpr (T::TAB_BYTES > 0) __syncthreads();
            return;
        }
    }
    const int sub = lane & 15, rhalf = lane >> 4;
    const int rgrp = (nrows + 1) >> 1;
    const int total = nslots * rgrp;
    for (int idx = gwave; idx < total; idx += nwaves) {
        const int sl = nslots > 1 ? idx / rgrp : 0;
        const int rg = nslots > 1 ? idx - sl * rgrp : idx;
        const int e = ids ? ids[sl] : 0;
        const int row = rg * 2 + rhalf;
        float acc = 0.f;
        if (row < nrows) {
            const uint8_t * wr = W + (long long) e * estride + (long long) row * rowbytes;
            const int8_t * xqs = xq + (long long) sl * x_stride;
            const float * xds = xd + (long long) sl * (x_stride >> 5);
#pragma clang loop unroll(disable)
            for (int u = sub; u < nunits; u += 16) {
                const int b0 = u / T::UNITS, uu0 = u % T::UNITS;
                acc += dot<T>(wr + (long long) b0 * T::BYTES, uu0, xqs + b0 * T::QK, xds + b0 * (T::QK / 32), tab);
            }
        }
        acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (sub == 0 && row < nrows) y[(long long) sl * y_stride + row] = acc;
    }
    if constexpr (T::TAB_BYTES > 0) __syncthreads();
}

// Inline HC mixer phase inside persistent megakernel (WGs 0..63 active, WGs 64..grid-1 wait at p_barrier)
static __device__ __forceinline__ void mega_hc_mixer(
        const uint8_t * Wd, int nrows, const uint8_t * Wu, const float * nw,
        float * R, const float * ya, const float * wts, int na, const float * li_prev,
        int8_t * zq, float * zd, float * part, float eps, float * li,
        float * mf, int8_t * mq, float * md, unsigned * ctr, unsigned & gen, unsigned * err,
        int8_t * lq, float * ld, float (*g)[32], float * sc) {
    const int bx = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;

    // Step 1: hc_pre on WGs 0..63 (each WG handles 128 elements = 4 waves x 32)
    if (bx < 64 && t < 128) {
        const int idx = bx * 128 + t;
        const int s = idx / B4_D, d = idx % B4_D;
        float a = R[idx];
        if (na > 0) {
            const float ws = li_prev ? 2.f * sigm(li_prev[256 + s] * (1.f / B4_HC)) : 1.f;
            float o = 0.f;
            if (na == 1) {
                o = ya[d];
            } else {
#pragma unroll
                for (int k = 0; k < 9; ++k) o += wts[k] * ya[k * B4_D + d];
            }
            a += o * ws;
            R[idx] = a;
        }
        const float ss = warp_sum(a * a);
        if (lane == 0) part[idx >> 5] = ss;
        wave_quant(a * nw[idx], zq, zd, idx);
    }
    p_barrier(ctr, gen, gridDim.x, err);

    // Compute per-stream RMS scales from part[256] (64 groups per stream)
    if (bx < 64) {
        if (t < 4) {
            float ss = 0.f;
            for (int i = 0; i < 64; ++i) ss += part[t * 64 + i];
            sc[t] = 1.f / sqrtf(ss / B4_D + eps);
        }
        __syncthreads();
        // Step 2: hc_down GEMV (Q8_0 [nrows][8192]), wave w of WG bx computes row w * 64 + bx
        const int row = wave * 64 + bx;
        if (row < nrows) {
            constexpr int NBLK = B4_HD / 32;
            const uint8_t * wr = Wd + (long long) row * NBLK * T_Q8_0::BYTES;
            float acc = 0.f;
#pragma unroll 1
            for (int j = 0; j < NBLK / 32; ++j) {
                const int u0 = lane + 32 * j;
                const T_Q8_0::R r0 = T_Q8_0::load(wr + u0 * T_Q8_0::BYTES, 0);
                acc += T_Q8_0::dotr(r0, 0, zq + u0 * 32, zd + u0, nullptr) * sc[u0 / (B4_D / 32)];
            }
            acc = warp_sum(acc);
            if (lane == 0) li[row] = acc;
        }
    }
    p_barrier(ctr, gen, gridDim.x, err);

    // Step 3: lo quant + hc_up GEMV + gated stream mix -> mf, mq, md
    if (bx < 64) {
        wave_quant(silu(li[t] * (1.f / B4_HC)), lq, ld, t);
        __syncthreads();
        const int sub = lane & 7;
#pragma unroll 1
        for (int pp = 0; pp < 4; ++pp) {
            const int lr = wave * 16 + pp * 4 + (lane >> 3);
            const int s = lr >> 5, dl = lr & 31;
            const long long row = (long long) s * B4_D + bx * 32 + dl;
            const T_Q8_0::R r = T_Q8_0::load(Wu + (row * 8 + sub) * T_Q8_0::BYTES, 0);
            float acc = 0.f;
            acc += T_Q8_0::dotr(r, 0, lq + sub * 32, ld + sub, nullptr);
            acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
            if (sub == 0) g[s][dl] = acc;
        }
        __syncthreads();
        if (wave == 0) {
            const int i = bx * 32 + lane;
            float m = R[i] * sc[0] * nw[i] * sigm(g[0][lane]);
#pragma unroll
            for (int s = 1; s < B4_HC; ++s) m += R[s * B4_D + i] * sc[s] * nw[s * B4_D + i] * sigm(g[s][lane]);
            m *= (1.f / B4_HC);
            mf[i] = m;
            wave_quant(m, mq, md, i);
        }
    }
    p_barrier(ctr, gen, gridDim.x, err);
}

// Inline GDN helpers matching model.hip bit-for-bit
static __device__ __forceinline__ float b4_gdn_sum128(float v0, float v1, float v2, float v3) {
#pragma clang fp contract(off)
    v0 += xshf<4>(v0); v1 += xshf<4>(v1); v2 += xshf<4>(v2); v3 += xshf<4>(v3);
    v0 += xshf<2>(v0); v1 += xshf<2>(v1); v2 += xshf<2>(v2); v3 += xshf<2>(v3);
    v0 += xshf<1>(v0); v1 += xshf<1>(v1); v2 += xshf<1>(v2); v3 += xshf<1>(v3);
    const int u = __float_as_int((v0 + v2) + (v1 + v3));
    float s = 0.f;
    s += __int_as_float(__builtin_amdgcn_readlane(u, 0));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 8));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 16));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 24));
    return s;
}
static __device__ __forceinline__ float b4_warp_sumsq_f(float x) {
#pragma clang fp contract(off)
    const float sq = x * x;
    float v = __builtin_fmaf(x, x, xshf<16>(sq));
    v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}

// Persistent 96-CU GDN Megakernel: executes `nlayers` consecutive GDN layers in ONE GPU launch!
// Phase state machine keeps 1 switch instantiation of mega_gemv_any for L1 I-cache residency & zero spills.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 12))) q4_mega_gdn_b1(
        const MegaGdnDesc * __restrict__ descs, const MegaBufs * __restrict__ B, int nlayers) {
    __shared__ __attribute__((aligned(16))) union {
        uint8_t tab[2048];
        struct { float lq[128], lk[128], lv[128], lo[128], lg[4]; } gdn;
        struct { int8_t lq[256]; float ld[8]; float g[B4_HC][32]; float sc[B4_HC]; } hc;
        struct { float lg[257]; float sv[8]; int si[8]; } rt;
    } sh;
    const int bx = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    unsigned gen = 0;
    const int pos0 = B->pos[0];
    const int pin = B->zero[0];
    const float eps = B->eps;
    unsigned * ctr = B->ctr;
    unsigned * err = B->err;

#pragma clang loop unroll(disable)
    for (int li = 0; li < nlayers; ++li) {
        const MegaGdnDesc * D = descs + li;
#pragma clang loop unroll(disable)
        for (int ph = 0; ph < 6; ++ph) {
            if (ph == 0 || ph == 2) {
                const bool is_a = (ph == 0);
                mega_hc_mixer(
                    is_a ? D->mix_a_down : D->mix_f_down,
                    is_a ? D->mix_a_down_nrows : D->mix_f_down_nrows,
                    is_a ? D->mix_a_up : D->mix_f_up,
                    is_a ? D->mix_a_norm : D->mix_f_norm,
                    B->R, B->y, is_a ? B->wts : nullptr,
                    is_a ? ((li == 0) ? D->na_entry : 9) : 1,
                    is_a ? B->li_f : B->li_a,
                    B->xnq, B->xnd, B->part, eps,
                    is_a ? B->li_a : B->li_f,
                    B->mf, B->mq, B->md, ctr, gen, err,
                    sh.hc.lq, sh.hc.ld, sh.hc.g, sh.hc.sc);
                if (!is_a) {
                    // Router GEMV: 257 rows across 768+ waves
                    {
                        const int gwave = bx * 8 + wave;
                        if (gwave < 257) {
                            float acc = 0.f;
                            if (D->router_bf16) {
                                const uint16_t * wr = (const uint16_t *) D->router + (long long) gwave * B4_D;
                                for (int i = lane * 2; i < B4_D; i += 64) {
                                    const uint32_t pair = *(const uint32_t *)(wr + i);
                                    const float w0 = __uint_as_float((pair & 0xFFFFu) << 16);
                                    const float w1 = __uint_as_float(pair & 0xFFFF0000u);
                                    acc += w0 * B->mf[i] + w1 * B->mf[i + 1];
                                }
                            } else {
                                const float * wr = (const float *) D->router + (long long) gwave * B4_D;
                                for (int i = lane; i < B4_D; i += 32) acc += wr[i] * B->mf[i];
                            }
                            acc = warp_sum(acc);
                            if (lane == 0) B->router[gwave] = acc;
                        }
                    }
                    p_barrier(ctr, gen, gridDim.x, err);
                    // Top-8 routing on WG 0 (256 threads, bit-identical tie-breaking: higher score, lower index)
                    if (bx == 0) {
                        sh.rt.lg[t] = B->router[t];
                        if (t == 0) sh.rt.lg[256] = B->router[256];
                        __syncthreads();
                        float myv = sigm(sh.rt.lg[t]);
                        int myi = t;
#pragma clang loop unroll(disable)
                        for (int k = 0; k < 8; ++k) {
                            float v = myv; int id = myi;
                            for (int o = 16; o >= 1; o >>= 1) {
                                const float v2 = (o == 16) ? xshf<16>(v) : (o == 8) ? xshf<8>(v) : (o == 4) ? xshf<4>(v) : (o == 2) ? xshf<2>(v) : xshf<1>(v);
                                const int i2 = (o == 16) ? xshf<16>(id) : (o == 8) ? xshf<8>(id) : (o == 4) ? xshf<4>(id) : (o == 2) ? xshf<2>(id) : xshf<1>(id);
                                if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
                            }
                            if (lane == 0) { sh.rt.sv[wave] = v; sh.rt.si[wave] = id; }
                            __syncthreads();
                            if (t == 0) {
                                float bv = sh.rt.sv[0]; int bi = sh.rt.si[0];
                                for (int w = 1; w < 8; ++w) if (sh.rt.sv[w] > bv || (sh.rt.sv[w] == bv && sh.rt.si[w] < bi)) { bv = sh.rt.sv[w]; bi = sh.rt.si[w]; }
                                B->ids[k] = bi;
                                B->wts[k] = bv;
                            }
                            __syncthreads();
                            if (myi == B->ids[k]) myv = -1.f;
                        }
                        if (t == 0) {
                            float ssum = 0.f;
                            for (int k = 0; k < 8; ++k) ssum += B->wts[k];
                            ssum = fmaxf(ssum, 6.103515625e-5f);
                            for (int k = 0; k < 8; ++k) B->wts[k] /= ssum;
                            B->wts[8] = sigm(sh.rt.lg[256]);
                        }
                    }
                    p_barrier(ctr, gen, gridDim.x, err);
                }
            }

            int g_qt = 0, g_K = B4_D, g_nr = 1024, g_ns = 1, g_xs = 0, g_ys = 0;
            long long g_es = 0;
            const uint8_t * g_W = nullptr;
            const int * g_ids = nullptr;
            const int8_t * g_xq = B->mq;
            const float * g_xd = B->md;
            float * g_y = B->y;
            switch (ph) {
            case 0: g_qt = D->q_qkvz;    g_W = D->qkvz;    g_K = B4_D; g_nr = 12288; g_y = B->proj; break;
            case 1: g_qt = D->q_ssm_out; g_W = D->ssm_out; g_K = 4096; g_nr = B4_D;  g_xq = B->oq; g_xd = B->od; break;
            case 2: g_qt = D->q_gu;      g_W = D->gu;      g_es = D->es_gu;   g_K = B4_D; g_nr = 1024; g_ids = B->ids; g_ns = 8; g_y = B->gu; g_ys = 1024; break;
            case 3: g_qt = D->q_gu_sh;   g_W = D->gu_sh;   g_K = B4_D; g_nr = 1024;  g_y = B->gus; break;
            case 4: g_qt = D->q_down;    g_W = D->down;    g_es = D->es_down; g_K = 512;  g_nr = B4_D; g_ids = B->ids; g_ns = 8; g_xq = B->aq; g_xd = B->ad; g_xs = 512; g_ys = B4_D; break;
            default:g_qt = D->q_down_sh; g_W = D->down_sh; g_K = 512;  g_nr = B4_D;  g_xq = B->aq + 8 * 512; g_xd = B->ad + 8 * 16; g_y = B->y + 8 * B4_D; break;
            }

            switch (g_qt) {
            case 0: mega_gemv_any<T_Q8_0>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            case 1: mega_gemv_any<T_Q6_K>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            case 2: mega_gemv_any<T_IQ3_XXS_X2>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            case 3: mega_gemv_any<T_IQ3_S_X2>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            case 4: mega_gemv_any<T_IQ4_XS>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            case 5: mega_gemv_any<T_Q4_K>(g_W, g_es, g_K, g_nr, g_ids, g_ns, g_xq, g_xd, g_xs, g_y, g_ys, sh.tab); break;
            }

            if (ph == 0) {
                // Compute 64 rows of ssm_beta_alpha (Q8_0 [64][2048]) on wave 0 of WGs 0..63
                if (bx < 64 && wave == 0) {
                    const uint8_t * wr = D->ab + (long long) bx * (B4_D / 32) * T_Q8_0::BYTES;
                    float acc = 0.f;
                    const T_Q8_0::R r0 = T_Q8_0::load(wr + lane * T_Q8_0::BYTES, 0);
                    acc += T_Q8_0::dotr(r0, 0, B->mq + lane * 32, B->md + lane, nullptr);
                    const T_Q8_0::R r1 = T_Q8_0::load(wr + (lane + 32) * T_Q8_0::BYTES, 0);
                    acc += T_Q8_0::dotr(r1, 0, B->mq + (lane + 32) * 32, B->md + lane + 32, nullptr);
                    acc = warp_sum(acc);
                    if (lane == 0) B->ab[bx] = acc;
                }
                p_barrier(ctr, gen, gridDim.x, err);

                // GDN 32-Head Delta-Rule Scan (WGs 0..31) + IC Prefetch of ssm_out (WGs 32..grid-1)
                if (bx < 32) {
                    constexpr int S = 128, HK = 16, CH = 8192;
                    const int h = bx, kh = h % HK;
                    for (int c = t; c < 3 * S; c += 256) {
                        const int ch = c < S ? kh * S + c : c < 2 * S ? HK * S + kh * S + (c - S) : 2 * HK * S + h * S + (c - 2 * S);
                        const float * wc = D->convw + 4 * ch;
                        const float xin = B->proj[ch];
                        float acc = 0.f;
                        acc += D->conv[((pos0 - 3) & 7) * CH + ch] * wc[0];
                        acc += D->conv[((pos0 - 2) & 7) * CH + ch] * wc[1];
                        acc += D->conv[((pos0 - 1) & 7) * CH + ch] * wc[2];
                        acc += xin * wc[3];
                        if (c >= 2 * S || h < HK) D->conv[(pos0 & 7) * CH + ch] = xin;
                        const float y = silu(acc);
                        if (c < S) sh.gdn.lq[c] = y; else if (c < 2 * S) sh.gdn.lk[c - S] = y; else sh.gdn.lv[c - 2 * S] = y;
                    }
                    __syncthreads();
                    if (wave == 0) {
                        const float4 qv = *(const float4 *)(&sh.gdn.lq[lane * 4]);
                        const float4 kv = *(const float4 *)(&sh.gdn.lk[lane * 4]);
                        const float qss = b4_gdn_sum128(qv.x * qv.x, qv.y * qv.y, qv.z * qv.z, qv.w * qv.w);
                        const float kss = b4_gdn_sum128(kv.x * kv.x, kv.y * kv.y, kv.z * kv.z, kv.w * kv.w);
                        const float qs = 1.f / sqrtf(qss + eps), ks = 1.f / sqrtf(kss + eps);
                        const float4 q4 = make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs);
                        const float4 k4 = make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks);
                        const float kq = b4_gdn_sum128(q4.x * k4.x, q4.y * k4.y, q4.z * k4.z, q4.w * k4.w);
                        const float al = B->ab[32 + h] + D->dt_bias[h];
                        const float sp = al > 20.f ? al : log1pf(expf(al));
                        const float eg = expf(sp * D->ssm_a[h]);
                        const float beta = sigm(B->ab[h]);
                        *(float4 *)(&sh.gdn.lq[lane * 4]) = q4;
                        *(float4 *)(&sh.gdn.lk[lane * 4]) = k4;
                        if (lane == 0) { sh.gdn.lg[0] = eg; sh.gdn.lg[1] = beta; sh.gdn.lg[2] = kq; }
                    }
                    __syncthreads();
                    float * st = D->state + pin * B->slot_stride + (long long) h * S * S;
                    const float4 q4 = *(const float4 *)(&sh.gdn.lq[lane * 4]);
                    const float4 k4 = *(const float4 *)(&sh.gdn.lk[lane * 4]);
                    const float eg = sh.gdn.lg[0], beta = sh.gdn.lg[1], kq = sh.gdn.lg[2];
                    const float scale = 1.f / sqrtf((float) S);
                    const int j0 = wave * 16;
#pragma unroll 1
                    for (int r = 0; r < 16; ++r) {
                        const int j = j0 + r;
                        float4 m = SLD(st + j * S + lane * 4);
                        const float dk = warp_sum(m.x * k4.x + m.y * k4.y + m.z * k4.z + m.w * k4.w);
                        const float dq = warp_sum(m.x * q4.x + m.y * q4.y + m.z * q4.z + m.w * q4.w);
                        const float delta = (sh.gdn.lv[j] - eg * dk) * beta;
                        float4 n = make_float4(eg * m.x + k4.x * delta, eg * m.y + k4.y * delta,
                                               eg * m.z + k4.z * delta, eg * m.w + k4.w * delta);
                        SST(st + j * S + lane * 4, n);
                        const float o = __builtin_fmaf(eg, dq, delta * kq) * scale;
                        if (lane == 0) sh.gdn.lo[j] = o;
                    }
                    __syncthreads();
                    if (wave == 0) {
                        float ov[4], ws[4], pz[4], pn[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int e = 32 * i + lane;
                            ov[i] = sh.gdn.lo[e]; ws[i] = b4_warp_sumsq_f(ov[i]);
                            pz[i] = B->proj[8192 + h * S + e]; pn[i] = D->ssm_norm[e];
                        }
                        float oss = 0.f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) oss += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ws[i]), 0));
                        const float rinv = 1.f / sqrtf(oss / S + eps);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int e = 32 * i + lane;
                            const float y = ov[i] * rinv * pn[i] * sigm(pz[i]);
                            B->of[h * S + e] = y;
                            wave_quant(y, B->oq, B->od, h * S + e);
                        }
                    }
                } else {
                    const uint4 * pf = (const uint4 *) D->ssm_out;
                    const long long pf16 = D->ssm_out_pf16;
                    const long long nt = (long long)(gridDim.x - 32) * 256;
                    unsigned x = 0;
                    for (long long i = (long long)(bx - 32) * 256 + t; i < pf16; i += nt) {
                        const uint4 v = pf[i]; x ^= v.x ^ v.y ^ v.z ^ v.w;
                    }
                    if (x == 0x9e3779b9u && pf16 < 0) B->od[0] = 0.f;
                }
                p_barrier(ctr, gen, gridDim.x, err);
            } else if (ph == 1) {
                p_barrier(ctr, gen, gridDim.x, err);
            } else if (ph == 3) {
                p_barrier(ctr, gen, gridDim.x, err);
                const int gwave = bx * 8 + wave;
                if (gwave < 9 * 16) {
                    const int sl = gwave >> 4, blk = gwave & 15;
                    const int col = blk * 32 + lane;
                    const float * src = (sl < 8) ? (B->gu + sl * 1024) : B->gus;
                    const float v = silu(src[col]) * src[512 + col];
                    wave_quant(v, B->aq, B->ad, sl * 512 + col);
                }
                p_barrier(ctr, gen, gridDim.x, err);
            } else if (ph == 5) {
                p_barrier(ctr, gen, gridDim.x, err);
            }
        }
    }
    if (bx == 0 && t == 0) { *ctr = 0u; __threadfence(); }
}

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

// Mode 1: 1-token/WG fused sparse attention -> direct o16 write. Grid: (nt, 2, 1) x 128 threads.
extern "C" __global__ void __launch_bounds__(128) q4b_fdxs_sel1_fused_hh(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int nt, const int * __restrict__ sel, int sels,
        const float * __restrict__ gate, int ldg, _Float16 * __restrict__ o16) {
    __shared__ float ssh[4][8][32];
    __shared__ uint4 qsh[8][16][2];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x, kv = blockIdx.y;
    if (tok >= nt) return;
    const int * selt = sel + (long long) tok * sels;
    const int ng = selt[0], pos = selt[1];
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = threadIdx.x * 2 + k, hd = u >> 5, c = (u >> 1) & 15, h = u & 1;
        qsh[hd][c][h] = *(const uint4 *)(q + ((long long) tok * 16 + kv * 8 + hd) * 256 + c * 16 + h * 8);
    }

    f32x8 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    bool qready = false;

    for (int jb = 0; jb <= pos; jb += 64) {
        const int kt0 = jb >> 4;
        uint4 vr[4][4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (jb + pt * 16 > pos) continue;
            const int gA = 4 * (kt0 + pt) + 2 * hi;
            const int vcA = 4 * (gA < ng ? selt[2 + gA] : 0);
            const int vcB = 4 * (gA + 1 < ng ? selt[3 + gA] : 0);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dt = 4 * w + e;
                const uint2 pa = b4_kld2((const _Float16 *) vc + ((long long)((vcA >> 4) * 16 + dt) << 8) + col * 16 + (vcA & 15));
                const uint2 pb = b4_kld2((const _Float16 *) vc + ((long long)((vcB >> 4) * 16 + dt) << 8) + col * 16 + (vcB & 15));
                vr[pt][e] = make_uint4(pa.x, pa.y, pb.x, pb.y);
            }
        }
        if (!qready) { __syncthreads(); qready = true; }
        f32x8 s = f32x8{};
        const int jt = jb + w * 16;
        if (jt <= pos) {
            uint4 kr[16];
            const int gk = 4 * (kt0 + w) + (col >> 2);
            const int cellk = 4 * (gk < ng ? selt[2 + gk] : 0) + (col & 3);
#pragma unroll
            for (int c = 0; c < 16; ++c)
                kr[c] = b4_kld4((const _Float16 *) kc + ((long long)((cellk >> 4) * 16 + c) << 8) + (cellk & 15) * 16 + hi * 8);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = b4_frag_mine(qsh[col & 7][c][hi], hi);
                const h16x16 a = b4_frag_mine(kr[c], hi);
                s = wmma(a, b, s);
            }
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int j = jt + 2 * v + hi;
            if (j > pos || !real) s[v] = -INFINITY;
            ssh[w][v][lane] = s[v];
        }
        __syncthreads();
        float S[4][8];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) S[pt][v] = ssh[pt][v][lane];
        __syncthreads();
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) mx = fmaxf(mx, S[pt][v]);
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float ls = 0.f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float pv = mn == -INFINITY ? 0.f : expf(S[pt][v] - mn);
                S[pt][v] = pv;
                ls += pv;
            }
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (jb + pt * 16 > pos) continue;
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(S[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : S[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? S[pt][v] : other);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const h16x16 a = b4_frag_mine(vr[pt][e], hi);
                o[e] = wmma(a, b, o[e]);
            }
        }
    }
    l += xshf<16>(l);
    if (!real) return;
    const float inv_l = l > 0.f ? 1.f / l : 0.f;
    const float * gt = gate + (long long) tok * ldg + hcol * 512 + 256;
    _Float16 * dst = o16 + (long long) tok * 4096 + hcol * 256;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d0 = (4 * w + e) * 16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = d0 + 2 * v + hi;
            dst[d] = (_Float16)((o[e][v] * inv_l) * sigm(gt[d]));
        }
    }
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
        return tt >= 0 ? (float) qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 7) * 8192 + c];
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
