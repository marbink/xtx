// Wave32 helpers shared by the kernels (moved from kernels/model.h in P1 step 1.2, unchanged): lane exchange,
// wave / block reductions, argmax, silu / sigmoid, q8 quantisation of a wave's values. Templates and static device
// functions only (no kernels). ld_dev (device-coherent load) was added in P5 step 5.4.
#pragma once


// Lane exchange lane <-> lane ^ O inside a wave32 without LDS (Opt 2): DPP row_xmask for O < 16 (xor inside a row of
// 16 lanes), v_permlanex16 for O = 16 (lane i of one row <-> lane i of the other). Exactly the values __shfl_xor(v, O, 32)
// returns (ds_bpermute, ~LDS latency per step), so every reduction below gives the same bits as before.
template <int O> static __device__ __forceinline__ int xshf(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(v, v, 0x160 + O, 0xf, 0xf, false);
}
template <int O> static __device__ __forceinline__ float xshf(float v) { return __int_as_float(xshf<O>(__float_as_int(v))); }
// lane 0's value broadcast (all lanes active)
static __device__ __forceinline__ float lane0(float v) { return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v))); }
static __device__ __forceinline__ float warp_sum(float v) {
    v += xshf<16>(v); v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
    return v;
}
// (value, index) maximum, ties -> lower index: merge with lane ^ O
template <int O> static __device__ __forceinline__ void amax_xor(float & v, int & idx) {
    const float v2 = xshf<O>(v); const int i2 = xshf<O>(idx);
    const bool take = (v2 > v) | ((v2 == v) & (i2 < idx));
    v = take ? v2 : v; idx = take ? i2 : idx;
}
static __device__ __forceinline__ void warp_amax(float & v, int & idx) {
    amax_xor<16>(v, idx); amax_xor<8>(v, idx); amax_xor<4>(v, idx); amax_xor<2>(v, idx); amax_xor<1>(v, idx);
}
// block-wide sum over NT threads (NT/32 waves), result broadcast to all threads; `red` is LDS of >= 32 floats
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

// one wave quantises its 32 consecutive values (llama.cpp q8_1 rounding, same as quantize_q8 in gemv.hip)
static __device__ __forceinline__ void wave_quant(float v, int8_t * q, float * d, int i) {
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
}

// device-coherent load (bypasses the per-CU cache) of data written by other workgroups of the same launch
template <class X> static __device__ __forceinline__ X ld_dev(const X * p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
