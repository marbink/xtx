// RoPE "norm" with the KV store of the dense decoder (device template, no kernel), shared by the code objects `dense`
// (dn_rope_kv_d64 / d128, kernels/models/dense/common/dense.hip) and `dense_muse` (the fused QK-norm + RoPE + KV store of
// the Muse decode step, kernels/models/dense/muse/muse.hip). Moved from dense.hip unchanged. Needs hip_runtime.h and
// hip_fp16.h before it.
#pragma once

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
