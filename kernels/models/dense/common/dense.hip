// Dense decoder kernels (docs/REFACTOR_PLAN.md 10.4), code object `dense`: embedding, RMSNorm, RoPE with the KV store,
// SwiGLU, residual add, and the decode attention of attn_dense.h. f32 activations, f16 KV cache. The matrix-vector multiplications use
// the core GEMV (kernels/core/gemv.hip) and the core q8 activation quantisation; the argmax is the core one.
// Arithmetic order of llama.cpp where it matters: RMSNorm = (x * 1/sqrt(mean(x^2) + eps)) * w; RoPE "norm" (adjacent
// pairs) with theta = pos * theta_scale^i / freq_factor[i] (ggml_rope_ext, ext_factor 0, freq_scale 1).
// Kernels that take T tokens use grid.y = T (decode: T = 1).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"
#include "models/dense/common/attn_dense.h"

// token ids tok[0..T) -> rows of a Q8_0 [n_vocab][n] table, dequantised to y[T][n] (f32). An id out of range gives a
// row of zeros (no read outside the table).
extern "C" __global__ void __launch_bounds__(256) dn_embed_q8_0(const uint8_t * __restrict__ w, const int * __restrict__ tok,
        float * __restrict__ y, int n, int n_vocab) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int id = tok[t];
    float v = 0.f;
    if ((unsigned) id < (unsigned) n_vocab) {
        const uint8_t * b = w + ((size_t) id * (n / 32) + i / 32) * 34;
        v = __half2float(*(const __half *) b) * (float)(int8_t) b[2 + (i & 31)];
    }
    y[(size_t) t * n + i] = v;
}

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

// one workgroup per row (grid.x = rows): y = (x * 1/sqrt(mean(x^2) + eps)) * w; y may be x
extern "C" __global__ void __launch_bounds__(256) dn_rmsnorm(const float * x, const float * __restrict__ w, float * y, int n, float eps) {
    __shared__ float red[32];
    const float * xr = x + (size_t) blockIdx.x * n;
    float * yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = (xr[i] * sc) * w[i];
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

// dn_rmsnorm with an f16 output (the input of the prefill GEMMs): one workgroup per row, y16 row stride n
extern "C" __global__ void __launch_bounds__(256) dn_rmsnorm_h(const float * __restrict__ x, const float * __restrict__ w, __half * __restrict__ y, int n, float eps) {
    __shared__ float red[32];
    const float * xr = x + (size_t) blockIdx.x * n;
    __half * yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        float r = (xr[i] * sc) * w[i];
        // the f32 value of dn_rmsnorm, then one f16 rounding: without the barrier the compiler fuses the product and the
        // conversion into v_fma_mixlo_f16 (one rounding to f16, which differs from f16(dn_rmsnorm) by 1 ulp at times)
        asm volatile("" : "+v"(r));
        yr[i] = __float2half(r);
    }
}

// RoPE "norm" on Q (in place) and K, and the store of K and V (f16) at slot pos % kv_ctx of the layer cache
// kc / vc ([n_kv][kv_ctx][D]). grid (n_head + n_kv, T), block D / 2 (one rotation pair per thread). Token t has the
// position pos_p[0] + t and its rows at q + t * q_stride, k / v + t * kv_stride. Pairs i >= n_rot / 2 are not rotated.
// ff: frequency factors [n_rot / 2] or null.
template <int D>
__device__ __forceinline__ void rope_kv(float * __restrict__ q, int q_stride, const float * __restrict__ k, const float * __restrict__ v,
        int kv_stride, __half * __restrict__ kc, __half * __restrict__ vc, int kv_ctx, const int * __restrict__ pos_p,
        const float * __restrict__ ff, float theta_scale, int n_rot, int n_head) {
    const int t = blockIdx.y, i = threadIdx.x, hb = blockIdx.x;
    if (i >= D / 2) return;
    const int pos = pos_p[0] + t;
    float c = 1.f, s = 0.f;
    if (2 * i < n_rot) {
        float th = (float) pos * powf(theta_scale, (float) i);
        if (ff) th /= ff[i];
        c = cosf(th); s = sinf(th);
    }
    if (hb < n_head) {
        float * x = q + (size_t) t * q_stride + (size_t) hb * D;
        const float x0 = x[2 * i], x1 = x[2 * i + 1];
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
        return;
    }
    const int hk = hb - n_head;
    const float * xk = k + (size_t) t * kv_stride + (size_t) hk * D;
    const float * xv = v + (size_t) t * kv_stride + (size_t) hk * D;
    const float x0 = xk[2 * i], x1 = xk[2 * i + 1];
    const size_t o = ((size_t) hk * kv_ctx + (size_t)(pos % kv_ctx)) * D + 2 * i;
    kc[o] = __float2half(x0 * c - x1 * s);
    kc[o + 1] = __float2half(x0 * s + x1 * c);
    vc[o] = __float2half(xv[2 * i]);
    vc[o + 1] = __float2half(xv[2 * i + 1]);
}
#define DN_ROPE(D) \
extern "C" __global__ void __launch_bounds__(D / 2) dn_rope_kv_d##D(float * q, int q_stride, const float * k, const float * v, int kv_stride, \
        __half * kc, __half * vc, int kv_ctx, const int * pos_p, const float * ff, float theta_scale, int n_rot, int n_head) { \
    rope_kv<D>(q, q_stride, k, v, kv_stride, kc, vc, kv_ctx, pos_p, ff, theta_scale, n_rot, n_head); }
DN_ROPE(64)
DN_ROPE(128)

// y = silu(g) * u (n values)
extern "C" __global__ void __launch_bounds__(256) dn_swiglu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = silu(g[i]) * u[i];
}

// y = a + b (n values); y may be a or b
extern "C" __global__ void __launch_bounds__(256) dn_add(const float * a, const float * b, float * y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// decode attention (grid (n_kv, NS), block 256) and the merge of the splits (grid n_head, block D); see attn_dense.h
#define DN_ATTN(D, G) \
extern "C" __global__ void __launch_bounds__(dn::ATT_NT) dn_attn_dec_d##D##_g##G(const float * q, const __half * kc, const __half * vc, \
        int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml) { \
    dn::attn_dec<D, G>(q, kc, vc, kv_ctx, win, pos_p, scale, op, ml); }
DN_ATTN(64, 4)
DN_ATTN(128, 16)
#define DN_MERGE(D, GATE, SUF) \
extern "C" __global__ void __launch_bounds__(D) dn_attn_merge_d##D##SUF(const float * op, const float * ml, const float * gate, float * out, int ns) { \
    dn::attn_merge<D, GATE>(op, ml, gate, out, ns); }
DN_MERGE(64, false, )
DN_MERGE(128, false, )
DN_MERGE(128, true, _gate)

// prefill attention (causal, T query tokens from the device position; grid (n_kv, NS, T), block 256) and its merge with an
// f16 output (grid (n_head, T), block D): the input of the O GEMM
#define DN_ATTN_PRE(D, G) \
extern "C" __global__ void __launch_bounds__(dn::ATT_NT) dn_attn_pre_d##D##_g##G(const float * q, int q_stride, const __half * kc, const __half * vc, \
        int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml) { \
    dn::attn_dec<D, G, true>(q, kc, vc, kv_ctx, win, pos_p, scale, op, ml, q_stride); } \
extern "C" __global__ void __launch_bounds__(D) dn_attn_merge_pre_d##D(const float * op, const float * ml, __half * out, int ns) { \
    dn::attn_merge<D, false, true, __half>(op, ml, nullptr, out, ns); }
DN_ATTN_PRE(64, 4)
DN_ATTN_PRE(128, 16)
// the prefill merge with the element-wise sigmoid gate (gate [T][n_head][D] f32, contiguous): out = f16(r * sigmoid(gate))
extern "C" __global__ void __launch_bounds__(128) dn_attn_merge_pre_d128_gate(const float * op, const float * ml, const float * gate, __half * out, int ns) {
    dn::attn_merge<128, true, true, __half>(op, ml, gate, out, ns); }
