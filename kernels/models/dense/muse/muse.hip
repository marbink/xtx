// Muse-Glimmer kernels of the dense family (code object `dense_muse`; manifests/muse.manifest): the Q4_K embedding, the
// LM head scale and soft cap, the QK-norm of the batched prefill, and the WMMA attention (prefill and decode). The common dense kernels are in
// kernels/models/dense/common/dense.hip; the launch code is src/models/dense/muse/kernels.rs. The same includes and flags
// as dense.hip (the kernels moved from there with their code unchanged).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"

// token ids tok[0..T) -> rows of a Q4_K [n_vocab][n] table (n % 256 == 0), dequantised to y[T][n] (f32); an id out of
// range gives a row of zeros. Block layout of ggml block_q4_K: d @0, dmin @2, scales[12] @4, qs[128] @16; element i of a
// block is sub-block c = i / 32 (pair j = c / 2, low nibble for c even, high for c odd) at qs[32 j + i % 32]. Value =
// (d * sc_c) * q - (dmin * m_c), each product and the difference rounded to f32 (no fused multiply-add), as ggml's
// dequantize_row_q4_K and the CPU reference of the tests.
extern "C" __global__ void __launch_bounds__(256) dn_embed_q4_k(const uint8_t * __restrict__ w, const int * __restrict__ tok,
        float * __restrict__ y, int n, int n_vocab) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int id = tok[t];
    float v = 0.f;
    if ((unsigned) id < (unsigned) n_vocab) {
        const uint8_t * b = w + ((size_t) id * (n / 256) + i / 256) * 144;
        const int c = (i & 255) >> 5, l = i & 31, j = c >> 1;
        const uint8_t * s = b + 4;
        int sc, m;
        if (c < 4) { sc = s[c] & 63; m = s[c + 4] & 63; }
        else { sc = (s[c + 4] & 0xF) | ((s[c - 4] >> 6) << 4); m = (s[c + 4] >> 4) | ((s[c] >> 6) << 4); }
        const int q = (b[16 + 32 * j + l] >> (4 * (c & 1))) & 0xF;
        const float d1 = __fmul_rn(__half2float(*(const __half *) b), (float) sc);
        const float m1 = __fmul_rn(__half2float(*(const __half *)(b + 2)), (float) m);
        v = __fsub_rn(__fmul_rn(d1, (float) q), m1);
    }
    y[(size_t) t * n + i] = v;
}

// LM head scale and soft cap (n values, y may be x), in the order of llama.cpp (ggml_scale, ggml_scale by 1 / c,
// ggml_tanh, ggml_scale by c): y = c * tanh((x * s) * inv_c), with inv_c = 1 / c rounded to f32 on the host; c = 0:
// y = x * s (no cap)
extern "C" __global__ void __launch_bounds__(256) dn_softcap(const float * x, float * y, int n, float s, float inv_c, float c) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float a = __fmul_rn(x[i], s);
    y[i] = c == 0.f ? a : __fmul_rn(tanhf(__fmul_rn(a, inv_c)), c);
}

// QK-norm of T tokens in place (Muse-Glimmer batched prefill): grid (n_q + n_k, T), block 256. Head row hb of token z:
// Q head hb at x + z * stride + hb * d (hb < n_q), K head hb - n_q at x + z * stride + koff + (hb - n_q) * d; weight wq or
// wk ([d]). The arithmetic of dn_rmsnorm on one row of d values.
extern "C" __global__ void __launch_bounds__(256) dn_rmsnorm_heads(float * x, int stride, int koff, const float * __restrict__ wq,
        const float * __restrict__ wk, int n_q, int d, float eps) {
    __shared__ float red[32];
    const int hb = blockIdx.x, z = blockIdx.y;
    float * xr = x + (size_t) z * stride + (hb < n_q ? (size_t) hb * d : (size_t) koff + (size_t)(hb - n_q) * d);
    const float * w = hb < n_q ? wq : wk;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) s += xr[i] * xr[i];
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) d + eps);
    for (int i = threadIdx.x; i < d; i += 256) xr[i] = (xr[i] * sc) * w[i];
}

// dn_rmsnorm (dense.hip) for a constant row length N: the same operations in the same order (bit-exact), but all the loads
// of a thread start before the first use. The loop of dn_rmsnorm waits for the memory N / 256 times, one after the other.
template <int N, class OUT>
static __device__ __forceinline__ void mrmsnorm(const float * x, const float * __restrict__ w, OUT * y, float eps) {
    static_assert(N % 256 == 0, "mrmsnorm: N");
    constexpr int C = N / 256;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) blockIdx.x * N + tid;
    OUT * yr = y + (size_t) blockIdx.x * N + tid;
    float xv[C], wv[C];
#pragma unroll
    for (int i = 0; i < C; ++i) xv[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w[tid + i * 256];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(xv[i], xv[i], s);   // explicit: a contracted `s += x * x` can fuse x0 * x0 into x1 * x1
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) N + eps);
#pragma unroll
    for (int i = 0; i < C; ++i) yr[i * 256] = (OUT)((xv[i] * sc) * wv[i]);
}
extern "C" __global__ void __launch_bounds__(256) dn_mrmsnorm_6656(const float * x, const float * w, float * y, float eps) { mrmsnorm<6656>(x, w, y, eps); }
// the same with an f16 result (dn_rmsnorm_h)
extern "C" __global__ void __launch_bounds__(256) dn_mrmsnorm_h_6656(const float * x, const float * w, _Float16 * y, float eps) { mrmsnorm<6656>(x, w, y, eps); }

// The end of a block of the prefill in one pass over the rows: t' = mrmsnorm(t, w1), x += t', y16 = dn_rmsnorm_h(x, w2). The same bits as
// the three launches. One workgroup for each row
extern "C" __global__ void __launch_bounds__(256) dn_mnext_6656(float * x, const float * t, const float * __restrict__ w1, const float * __restrict__ w2,
        __half * y, float eps1, float eps2) {
    constexpr int N = 6656, C = N / 256;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float * xr = x + (size_t) blockIdx.x * N + tid;
    const float * tr = t + (size_t) blockIdx.x * N + tid;
    __half * yr = y + (size_t) blockIdx.x * N + tid;
    float tv[C], xv[C], wv[C];
#pragma unroll
    for (int i = 0; i < C; ++i) tv[i] = tr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) xv[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w1[tid + i * 256];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(tv[i], tv[i], s);
    s = block_sum<256>(s, red);
    float sc = 1.0f / sqrtf(s / (float) N + eps1);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float r = (tv[i] * sc) * wv[i];
        asm volatile("" : "+v"(r));                    // no fused multiply-add: the sum of the rounded product, as dn_add
        xv[i] += r;
    }
#pragma unroll
    for (int i = 0; i < C; ++i) xr[i * 256] = xv[i];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w2[tid + i * 256];
    s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(xv[i], xv[i], s);
    s = block_sum<256>(s, red);
    sc = 1.0f / sqrtf(s / (float) N + eps2);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float r = (xv[i] * sc) * wv[i];
        asm volatile("" : "+v"(r));
        yr[i * 256] = __float2half(r);
    }
}

#include "models/dense/muse/mattn_pre.h"
extern "C" __global__ void __launch_bounds__(256) dn_mattn_pre_d128_g16(const float * q, int q_stride, const _Float16 * kc,
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p) {
    mattn_pre<8>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, T, slot_p); }
extern "C" __global__ void __launch_bounds__(256) dn_mattn_tree_d128_g16(const float * q, int q_stride, const _Float16 * kc,
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p, const int * tpos, const int * anc) {
    mattn_pre<8, true>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, T, slot_p, tpos, anc); }
// the gated merge of the splits (the same code as dn_attn_merge_pre_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_pre_d128_gate(const float * op, const float * ml, const float * gate, __half * out, int ns) {
    dn::attn_merge<128, true, true, __half>(op, ml, gate, out, ns); }

extern "C" __global__ void __launch_bounds__(128) dn_mattn_dec_d128_g16(const float * q, const _Float16 * kc, const _Float16 * vc, int kv_ctx,
        int win, const int * pos_p, float scale, float * op, float * ml) {
    mattn_dec<0>(q, 0, kc, vc, kv_ctx, win, pos_p, scale, op, ml, nullptr, 1); }

// the gated merge of the dn_mattn_dec splits (dn::attn_merge, the same code as dn_attn_merge_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_d128_gate(const float * op, const float * ml, const float * gate, float * out, int ns) {
    dn::attn_merge<128, true>(op, ml, gate, out, ns); }
