// Muse-Glimmer kernels of the dense family (code object `dense_muse`; manifests/muse.manifest): the Q4_K embedding, the
// LM head scale and soft cap, and the QK-norm of the batched prefill. The common dense kernels are in
// kernels/models/dense/common/dense.hip; the launch code is src/models/dense/muse/kernels.rs. The same includes and flags
// as dense.hip (the kernels moved from there with their code unchanged).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"
#include "models/dense/common/rope_dense.h"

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

// ------------------------------------------------------------------------ decode fusions (docs/REFACTOR_PLAN.md 11.15, stage 4)
// The fused kernels compute every value with the operations of the kernels they replace, in the same order, so the
// outputs are bit-identical: each product that the old kernel stored to memory is rounded to f32 here too (an empty asm
// barrier stops the compiler from fusing it with the next add into one fma), the sums of squares run in the order of
// dn_rmsnorm (thread i adds i, i + 256, ...; then block_sum), and the q8 quantisation is wave_quant (lib/wave.h), the
// arithmetic of the core quantize_q8 (amax of the 32 values of a wave, d = amax / 127, q = round(v / d)).

// Post norm, residual add, next norm and q8 quantisation of one row of n values (n % 256 == 0, n <= 256 * 32); grid 1,
// block 256. Replaces dn_rmsnorm (t in place), dn_add, dn_rmsnorm (to a scratch row) and quantize_q8:
//   tn = (t * 1/sqrt(mean(t^2) + eps_t)) * wt;  x = add ? x + tn : tn;  y = (x * 1/sqrt(mean(x^2) + eps)) * wn;
//   xq, xd = q8(y).
// add = 0 is the embedding norm (t may be x). t is read only (the old kernel wrote tn back to t; nobody reads it).
extern "C" __global__ void __launch_bounds__(256) dn_norm_add_norm_q8(const float * t, const float * __restrict__ wt, float eps_t, float * x,
        int add, const float * __restrict__ wn, float eps, int8_t * __restrict__ xq, float * __restrict__ xd, int n) {
    constexpr int NPT = 32;
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += t[i] * t[i];
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) n + eps_t);
    float v[NPT];
    float s2 = 0.f;
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + threadIdx.x;
        if (i < n) {
            float tn = (t[i] * sc) * wt[i];
            asm volatile("" : "+v"(tn));
            const float xv = add ? x[i] + tn : tn;
            x[i] = xv;
            v[j] = xv;
            s2 += xv * xv;
        }
    }
    s2 = block_sum<256>(s2, red);
    const float sc2 = 1.0f / sqrtf(s2 / (float) n + eps);
#pragma unroll
    for (int j = 0; j < NPT; ++j) {
        const int i = j * 256 + threadIdx.x;
        if (i < n) {
            float y = (v[j] * sc2) * wn[i];
            asm volatile("" : "+v"(y));
            wave_quant(y, xq, xd, i);
        }
    }
}

// SwiGLU and q8 quantisation (n % 256 == 0): grid n / 256, block 256. Replaces dn_swiglu + quantize_q8:
// y = silu(g) * u (rounded to f32 as dn_swiglu stores it); xq, xd = q8(y).
extern "C" __global__ void __launch_bounds__(256) dn_swiglu_q8(const float * __restrict__ g, const float * __restrict__ u,
        int8_t * __restrict__ xq, float * __restrict__ xd) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float y = silu(g[i]) * u[i];
    asm volatile("" : "+v"(y));
    wave_quant(y, xq, xd, i);
}

// QK-norm, RoPE and the KV store of one decode token (head dim D): grid n_head + n_kv, block D. Replaces dn_rmsnorm_heads
// (t 1) + dn_rope_kv_d<D>. Block hb normalises its head row in place (Q head hb at q + hb * D, or K head hb - n_head at
// k + (hb - n_head) * D; weight wq / wk [D]) with the arithmetic of dn_rmsnorm_heads (the threads >= D of its 256-thread
// block add 0 to the sum: the same value), then, after the barrier, runs rope_kv<D> (rope_dense.h) on the same block
// index: RoPE of the Q head in place, or RoPE of the K head and the f16 store of K and V at slot pos % kv_ctx.
template <int D>
__device__ __forceinline__ void qk_norm_rope_kv(float * q, float * k, const float * v, const float * __restrict__ wq, const float * __restrict__ wk,
        float eps, __half * kc, __half * vc, int kv_ctx, const int * pos_p, const float * ff, float theta_scale, int n_rot, int n_head) {
    __shared__ float red[32];
    const int hb = blockIdx.x, i = threadIdx.x;
    float * xr = hb < n_head ? q + (size_t) hb * D : k + (size_t)(hb - n_head) * D;
    const float * w = hb < n_head ? wq : wk;
    float s = 0.f;
    if (i < D) s += xr[i] * xr[i];
    s = block_sum<D>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) D + eps);
    if (i < D) xr[i] = (xr[i] * sc) * w[i];
    __syncthreads();
    rope_kv<D>(q, 0, k, v, 0, kc, vc, kv_ctx, pos_p, ff, theta_scale, n_rot, n_head);
}
extern "C" __global__ void __launch_bounds__(128) dn_qk_norm_rope_kv_d128(float * q, float * k, const float * v, const float * wq, const float * wk,
        float eps, __half * kc, __half * vc, int kv_ctx, const int * pos_p, const float * ff, float theta_scale, int n_rot, int n_head) {
    qk_norm_rope_kv<128>(q, k, v, wq, wk, eps, kc, vc, kv_ctx, pos_p, ff, theta_scale, n_rot, n_head);
}
