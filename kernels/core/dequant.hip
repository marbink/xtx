// Dequantisation to f32 for all Qwen3.6 and Qwen4 weight types (correctness reference path; prefill will get its own kernels).
// Layouts and tables from ggml (vendor/ggml-common.h, MIT, (c) the ggml authors, see vendor/LICENSE.ggml).
// One thread per contiguous group of 32 output elements; kernel name dequant_<type>(w, y, n_groups).
#include "lib/qtypes.h"

template <class T>
static __device__ __forceinline__ void dequant_impl(const uint8_t * __restrict__ w, float * __restrict__ y, long ngroups) {
    const long g = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups) return;
    constexpr int GPB = T::QK / 32; // groups per block
    float o[32];
    T::deq(w + (g / GPB) * T::BYTES, (int)(g % GPB), o);
    float4 * y4 = (float4 *)(y + 32*g);
#pragma unroll
    for (int i = 0; i < 8; ++i) y4[i] = make_float4(o[4*i], o[4*i + 1], o[4*i + 2], o[4*i + 3]);
}

#define DEQ_KERNEL(name, T) \
    extern "C" __global__ void dequant_##name(const uint8_t * w, float * y, long ngroups) { dequant_impl<T>(w, y, ngroups); }
XTX_FOR_TYPES(DEQ_KERNEL)
XTX_FOR_FLOAT_TYPES(DEQ_KERNEL)
DEQ_KERNEL(f16, T_F16)
