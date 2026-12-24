// Speculative decoding of Muse-Glimmer (code object `dense_muse_spec`; src/models/dense/muse/spec.rs and dflash.rs): the verify
// batch of 2 to 8 tokens and the DFlash2 drafter. The matrices use the core GEMVs over several tokens (kernels/core/gemv.hip).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"
#include "models/dense/muse/mattn_dec.h"

// verify attention: grid (n_kv, NS, T); block attention of the drafter: grid (n_kv, NS, T / 4). Position and sequence per row
extern "C" __global__ void __launch_bounds__(128) dn_mattn_ver_d128_g16(const float * q, int q_stride, const _Float16 * kc, const _Float16 * vc,
        int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, const int * slot_p, int B) {
    mattn_dec<1>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, slot_p, B); }
extern "C" __global__ void __launch_bounds__(128) dn_mattn_blk_d128_g4(const float * q, int q_stride, const _Float16 * kc, const _Float16 * vc,
        int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, const int * slot_p, int B) {
    mattn_dec<2>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, slot_p, B); }
// merge of the splits: grid (query heads, T); T rows of all heads
extern "C" __global__ void __launch_bounds__(128) dn_sp_merge_gate(const float * op, const float * ml, const float * gate, float * out, int ns) {
    dn::attn_merge<128, true, true>(op, ml, gate, out, ns); }
extern "C" __global__ void __launch_bounds__(128) dn_sp_merge(const float * op, const float * ml, const float * gate, float * out, int ns) {
    dn::attn_merge<128, false, true>(op, ml, gate, out, ns); }

extern "C" __global__ void __launch_bounds__(128) dn_sp_merge_gate_h(const float * op, const float * ml, const float * gate, __half * out, int ns) {
    dn::attn_merge<128, true, true, __half>(op, ml, gate, out, ns); }

// y[t][i] = silu(gu[t][i]) * gu[t][ff + i], grid (ceil(ff / 256), T): the arithmetic of dn_swiglu
extern "C" __global__ void __launch_bounds__(256) dn_sp_swiglu(const float * __restrict__ gu, float * __restrict__ y, int ff) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float * g = gu + (size_t) blockIdx.y * 2 * ff;
    if (i < ff) y[(size_t) blockIdx.y * ff + i] = silu(g[i]) * g[ff + i];
}

// the same with an f16 result (the input of the 16-token products)
extern "C" __global__ void __launch_bounds__(256) dn_sp_swiglu_h(const float * __restrict__ gu, __half * __restrict__ y, int ff) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float * g = gu + (size_t) blockIdx.y * 2 * ff;
    if (i < ff) y[(size_t) blockIdx.y * ff + i] = __float2half(silu(g[i]) * g[ff + i]);
}

// the target features of the drafter: f16(x[t][n] * s) -> y[t][k * n ..] of rows of nk * n values, grid (n / 256, T); the RMSNorm
// after `fc` removes the scale. nk = 1, k = 0, s = 1: only the conversion to f16
extern "C" __global__ void __launch_bounds__(256) dn_sp_tap_h(const float * __restrict__ x, __half * __restrict__ y, int n, int nk, int k, float s) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[((size_t) blockIdx.y * nk + k) * n + i] = __float2half(x[(size_t) blockIdx.y * n + i] * s);
}

// the K largest of n values per row, as partials: grid (ceil(n / 8192), T). Workgroup (g, t) writes its K largest in
// decreasing order (ties: the lower index first) to out[(t * grid.x + g) * K + r] = (value, index); the host merges them.
// A place without a value has the index -1.
template <int K>
static __device__ __forceinline__ void topk(const float * __restrict__ x, float2 * __restrict__ out, int n) {
    constexpr int C = 32, NW = 8;
    __shared__ float rv[NW];
    __shared__ int ri[NW];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, base = blockIdx.x * 256 * C + tid;
    const float * xr = x + (size_t) blockIdx.y * n;
    float v[C];
#pragma unroll
    for (int c = 0; c < C; ++c) { const int i = base + 256 * c; v[c] = i < n ? xr[i] : -INFINITY; }
    for (int r = 0; r < K; ++r) {
        float m = -INFINITY;
        int im = 0x7fffffff;
#pragma unroll
        for (int c = 0; c < C; ++c) if (v[c] > m) { m = v[c]; im = base + 256 * c; }   // increasing index: ties keep the lower one
        warp_amax(m, im);
        __syncthreads();
        if (lane == 0) { rv[w] = m; ri[w] = im; }
        __syncthreads();
        m = rv[0]; im = ri[0];
#pragma unroll
        for (int i = 1; i < NW; ++i) if (rv[i] > m || (rv[i] == m && ri[i] < im)) { m = rv[i]; im = ri[i]; }
        const bool ok = im != 0x7fffffff;
        if (tid == 0) out[((size_t) blockIdx.y * gridDim.x + blockIdx.x) * K + r] = make_float2(m, __int_as_float(ok ? im : -1));
        if (K > 1 && ok && ((im - base) & 255) == 0 && im >= base) {
            const int cc = (im - base) >> 8;
#pragma unroll
            for (int c = 0; c < C; ++c) if (c == cc) v[c] = -INFINITY;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) dn_sp_top1(const float * x, float2 * out, int n) { topk<1>(x, out, n); }
extern "C" __global__ void __launch_bounds__(256) dn_sp_top16(const float * x, float2 * out, int n) { topk<16>(x, out, n); }

// DFlash2 convolution along each block of B tokens (kernel 2, groups of 16 channels), grid (n / 256, T):
//   y[t][i] = sum over tap of (dyn[t][side][tap][i / 16] + base[side][tap][i]) * x[t - tap][i]   (x before the block: 0)
extern "C" __global__ void __launch_bounds__(256) dn_df_conv(const float * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ base,
        float * __restrict__ y, int n, int side, int B) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y, ng = n / 16, g = i / 16;
    if (i >= n) return;
    const float * d = dyn + ((size_t) t * 4 + side * 2) * ng;
    const float * b = base + (size_t) side * 2 * n;
    float r = (d[g] + b[i]) * x[(size_t) t * n + i];
    if (t % B > 0) r += (d[ng + g] + b[n + i]) * x[(size_t)(t - 1) * n + i];
    y[(size_t) t * n + i] = r;
}

// RoPE on Q (in place) and K, and the store of K and V (f16) at slot pos % kv_ctx: grid (n_head + n_kv, T), block 64; the
// arguments and the arithmetic of dn_rope_kv (kernels/models/dense/common/dense.hip). NEOX: pairs (i, i + D / 2), else (2 i, 2 i + 1).
// slot_p: row t is the token at position pos_p[t] of sequence slot_p[t] (caches as in mattn_dec.h); null: position pos_p[0] + t,
// one sequence. store_p: K and V of row t go to position store_p[t] (null: its position). n_head 0: K and V only. n_rot 0: no rotation.
template <bool NEOX>
static __device__ __forceinline__ void rope_rows(float * __restrict__ q, int q_stride, const float * __restrict__ k, const float * __restrict__ v,
        int kv_stride, __half * __restrict__ kc, __half * __restrict__ vc, int kv_ctx, const int * __restrict__ pos_p, float theta_scale, int n_rot,
        int n_head, const int * __restrict__ slot_p, const int * __restrict__ store_p) {
    constexpr int D = 128;
    const int t = blockIdx.y, i = threadIdx.x, hb = blockIdx.x, pos = slot_p ? pos_p[t] : pos_p[0] + t;
    const int a = NEOX ? i : 2 * i, b = NEOX ? i + D / 2 : 2 * i + 1;
    float c = 1.f, s = 0.f;
    if (2 * i < n_rot) {
        const float th = (float) pos * powf(theta_scale, (float) i);
        c = cosf(th); s = sinf(th);
    }
    if (hb < n_head) {
        float * x = q + (size_t) t * q_stride + (size_t) hb * D;
        const float x0 = x[a], x1 = x[b];
        x[a] = x0 * c - x1 * s;
        x[b] = x0 * s + x1 * c;
        return;
    }
    const int hk = hb - n_head, nkv = gridDim.x - n_head;
    const float * xk = k + (size_t) t * kv_stride + (size_t) hk * D;
    const float * xv = v + (size_t) t * kv_stride + (size_t) hk * D;
    const float x0 = xk[a], x1 = xk[b];
    const size_t o = (((size_t)(slot_p ? slot_p[t] : 0) * nkv + hk) * kv_ctx + (size_t)((store_p ? store_p[t] : pos) % kv_ctx)) * D;
    kc[o + a] = __float2half(x0 * c - x1 * s);
    kc[o + b] = __float2half(x0 * s + x1 * c);
    vc[o + a] = __float2half(xv[a]);
    vc[o + b] = __float2half(xv[b]);
}
#define ROPE_ROWS(name, NEOX) \
extern "C" __global__ void __launch_bounds__(64) name(float * q, int q_stride, const float * k, const float * v, int kv_stride, __half * kc, \
        __half * vc, int kv_ctx, const int * pos_p, float theta_scale, int n_rot, int n_head, const int * slot_p, const int * store_p) { \
    rope_rows<NEOX>(q, q_stride, k, v, kv_stride, kc, vc, kv_ctx, pos_p, theta_scale, n_rot, n_head, slot_p, store_p); }
ROPE_ROWS(dn_sp_rope_kv, false)
ROPE_ROWS(dn_df_rope_kv, true)
// The accepted branch of a tree of drafts: K and V of the n positions from `from` move to the positions from `to` (to < from), for each layer.
// tab [layer][3]: address of K, address of V, kv_ctx. Grid (layers * 2, KV heads)
extern "C" __global__ void __launch_bounds__(64) dn_sp_kv_move(const uint64_t * tab, int slot, int from, int to, int n) {
    constexpr int D = 128;
    const uint64_t * r = tab + (blockIdx.x >> 1) * 3;
    const int ctx = (int) r[2];
    uint32_t * c = (uint32_t *) r[blockIdx.x & 1] + ((size_t) slot * gridDim.y + blockIdx.y) * ctx * (D / 2) + threadIdx.x;
    for (int i = 0; i < n; ++i) c[(size_t)((to + i) % ctx) * (D / 2)] = c[(size_t)((from + i) % ctx) * (D / 2)];
}
