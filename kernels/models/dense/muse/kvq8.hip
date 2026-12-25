// The kernels of the q8_0 V cache of the global layers of Muse-Glimmer (code object `dense_muse_kvq8`, -ctv q8_0): the layout is in vq8.h, the launch
// code in src/models/dense/muse/kvq8.rs. The attention kernels are those of the f16 cache with another read of V (template argument Q8).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"
#include "models/dense/muse/mattn_pre.h"

// y = H_128 x over the 128 lanes of a workgroup (value v of thread t); sh: LDS [128]
static __device__ __forceinline__ float wht128(float v, float * sh) {
    const int t = threadIdx.x;
    float o;
    o = xshf<1>(v); v = (t & 1) ? o - v : v + o;
    o = xshf<2>(v); v = (t & 2) ? o - v : v + o;
    o = xshf<4>(v); v = (t & 4) ? o - v : v + o;
    o = xshf<8>(v); v = (t & 8) ? o - v : v + o;
    o = xshf<16>(v); v = (t & 16) ? o - v : v + o;
#pragma unroll
    for (int s = 32; s < 128; s <<= 1) {
        __syncthreads(); sh[t] = v; __syncthreads();
        o = sh[t ^ s];
        v = (t & s) ? o - v : v + o;
    }
    return v * 0.08838834764831845f;   // 1 / sqrt(128)
}

// one rotated row of 128 values as q8_0 at key pos of a cache head
static __device__ __forceinline__ void q8_row(float x, uint8_t * vh, int kv_ctx, int pos) {
    const int d = threadIdx.x;
    float m = fabsf(x);
    m = fmaxf(m, xshf<1>(m)); m = fmaxf(m, xshf<2>(m)); m = fmaxf(m, xshf<4>(m)); m = fmaxf(m, xshf<8>(m)); m = fmaxf(m, xshf<16>(m));
    // the scale is rounded to f16 first: the values are rounded with the scale that the attention reads
    const float s = __half2float(__float2half(m / 127.f));
    vh[(size_t) pos * 128 + d] = (uint8_t)(int8_t)(int) fminf(fmaxf(roundf(s > 0.f ? x / s : 0.f), -127.f), 127.f);
    if ((d & 31) == 0) ((__half *)(vh + (size_t) kv_ctx * 128))[(size_t) pos * 4 + (d >> 5)] = __float2half(s);
}
// the store of K (f16, or KQ8: rotated, q8_0) and V (rotated, q8_0) of a global layer (no RoPE): grid (n_kv, T). The arguments of dn_sp_rope_kv
template <bool KQ8>
static __device__ __forceinline__ void kv_store(const float * __restrict__ k, const float * __restrict__ v, int kv_stride, uint8_t * __restrict__ kc,
        uint8_t * __restrict__ vc, int kv_ctx, const int * __restrict__ pos_p, const int * __restrict__ slot_p, const int * __restrict__ store_p) {
    __shared__ float sh[128];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int pos = store_p ? store_p[t] : slot_p ? pos_p[t] : pos_p[0] + t;
    const size_t kvh = (size_t)(slot_p ? slot_p[t] : 0) * gridDim.x + h, i = (size_t) t * kv_stride + (size_t) h * 128 + d;
    if constexpr (KQ8) q8_row(wht128(k[i], sh), kc + kvh * kv_ctx * VQ8_ROW, kv_ctx, pos);
    else ((__half *) kc)[(kvh * kv_ctx + pos) * 128 + d] = __float2half(k[i]);
    q8_row(wht128(v[i], sh), vc + kvh * kv_ctx * VQ8_ROW, kv_ctx, pos);
}
#define KV_STORE(name, KQ8) \
extern "C" __global__ void __launch_bounds__(128) name(const float * k, const float * v, int kv_stride, uint8_t * kc, uint8_t * vc, int kv_ctx, \
        const int * pos_p, const int * slot_p, const int * store_p) { kv_store<KQ8>(k, v, kv_stride, kc, vc, kv_ctx, pos_p, slot_p, store_p); }
KV_STORE(dn_kvq8_store, false)
KV_STORE(dn_kvq8_store_k, true)
// Q = H_128 Q in place, before the attention with a q8_0 K cache: grid (n_head, T)
extern "C" __global__ void __launch_bounds__(128) dn_kvq8_rotq(float * q, int q_stride) {
    __shared__ float sh[128];
    float * x = q + (size_t) blockIdx.y * q_stride + (size_t) blockIdx.x * 128 + threadIdx.x;
    *x = wht128(*x, sh);
}

// dn_sp_kv_move when the global layers have a q8_0 cache: in the kv_ctx of these layers, bit 62 is set for V and bit 61 for K
extern "C" __global__ void __launch_bounds__(64) dn_kvq8_move(const uint64_t * tab, int slot, int from, int to, int n) {
    const uint64_t * r = tab + (blockIdx.x >> 1) * 3;
    const size_t ctx = (size_t)(r[2] & 0x7fffffffu), kvh = (size_t) slot * gridDim.y + blockIdx.y;
    const int t = threadIdx.x;
    uint32_t * c = (uint32_t *) r[blockIdx.x & 1];
    size_t row = 64;                                                     // dwords from one key to the next
    if (r[2] >> (61 + (blockIdx.x & 1)) & 1) {
        if (t >= 34) return;
        c += kvh * ctx * (VQ8_ROW / 4);
        if (t < 32) { c += t; row = 32; }
        else { c += ctx * 32 + (t - 32); row = 2; }
    } else c += kvh * ctx * 64 + t;
    for (int i = 0; i < n; ++i) c[(size_t)(to + i) % ctx * row] = c[(size_t)(from + i) % ctx * row];
}

// the merge of the splits (as dn::attn_merge, gated) with the inverse rotation before the gate: grid (n_head, T)
template <class OUT>
static __device__ __forceinline__ void merge_rot(const float * __restrict__ op, const float * __restrict__ ml, const float * __restrict__ gate, OUT * __restrict__ out, int ns) {
    __shared__ float sh[128];
    const int d = threadIdx.x;
    const size_t hq = (size_t) blockIdx.y * gridDim.x + blockIdx.x;
    const float * m = ml + hq * ns * 2;
    float M = -INFINITY, num = 0.f, den = 0.f;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, m[2 * s]);
    for (int s = 0; s < ns; ++s) {
        if (m[2 * s] == -INFINITY) continue;
        const float w = expf(m[2 * s] - M);
        num += w * op[(hq * ns + s) * 128 + d];
        den += w * m[2 * s + 1];
    }
    const float r = wht128(den > 0.f ? num / den : 0.f, sh) * sigm(gate[hq * 128 + d]);
    if constexpr (std::is_same<OUT, __half>::value) out[hq * 128 + d] = __float2half(r);
    else out[hq * 128 + d] = r;
}
extern "C" __global__ void __launch_bounds__(128) dn_kvq8_merge(const float * op, const float * ml, const float * gate, float * out, int ns) { merge_rot(op, ml, gate, out, ns); }
extern "C" __global__ void __launch_bounds__(128) dn_kvq8_merge_h(const float * op, const float * ml, const float * gate, __half * out, int ns) { merge_rot(op, ml, gate, out, ns); }

// the attention kernels with the arguments of the f16 kernels (dn_mattn_dec / _ver / _pre / _tree)
#define KVQ8_ATTN(S, KQ8) \
extern "C" __global__ void __launch_bounds__(128) dn_kvq8_dec##S(const float * q, const _Float16 * kc, const _Float16 * vc, int kv_ctx, \
        int win, const int * pos_p, float scale, float * op, float * ml) { \
    mattn_dec<0, true, KQ8>(q, 0, kc, vc, kv_ctx, 0, pos_p, scale, op, ml, nullptr, 1); } \
extern "C" __global__ void __launch_bounds__(128) dn_kvq8_ver##S(const float * q, int q_stride, const _Float16 * kc, const _Float16 * vc, \
        int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, const int * slot_p, int B) { \
    mattn_dec<1, true, KQ8>(q, q_stride, kc, vc, kv_ctx, 0, pos_p, scale, op, ml, slot_p, B); } \
extern "C" __global__ void __launch_bounds__(256) dn_kvq8_pre##S(const float * q, int q_stride, const _Float16 * kc, \
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p) { \
    mattn_pre<8, false, true, KQ8>(q, q_stride, kc, vc, kv_ctx, 0, pos_p, scale, op, ml, T, slot_p); } \
extern "C" __global__ void __launch_bounds__(256) dn_kvq8_tree##S(const float * q, int q_stride, const _Float16 * kc, \
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p, const int * tpos, const int * anc) { \
    mattn_pre<8, true, true, KQ8>(q, q_stride, kc, vc, kv_ctx, 0, pos_p, scale, op, ml, T, slot_p, tpos, anc); }
KVQ8_ATTN(, false)
KVQ8_ATTN(_k, true)
