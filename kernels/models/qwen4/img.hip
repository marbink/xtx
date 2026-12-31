// Image cells in the batched prefill: the rows of the image encoder replace the embeddings that q4b_embed / q4b_embed_rh wrote
// for the placeholder token. rows [n][2048] f32 (pinned host memory), at [n]: the token index in the ubatch. grid n x 64.
#include <hip/hip_runtime.h>
template <typename T>
static __device__ __forceinline__ void img_rows(const float * __restrict__ rows, const int * __restrict__ at, T * __restrict__ R) {
    constexpr int D = 2048, HC = 4;
    const int k = blockIdx.x, g = threadIdx.x;
    const float * src = rows + (long long) k * D + g * 32;
    T * dst = R + (long long) at[k] * (D * HC) + g * 32;
    for (int i = 0; i < 32; ++i) {
        const float v = sizeof(T) == 2 ? fminf(fmaxf(src[i], -65504.f), 65504.f) : src[i];
        for (int s = 0; s < HC; ++s) dst[s * D + i] = (T) v;
    }
}
extern "C" __global__ void __launch_bounds__(64) q4_img_rows(const float * __restrict__ rows, const int * __restrict__ at, float * __restrict__ R) { img_rows(rows, at, R); }
extern "C" __global__ void __launch_bounds__(64) q4_img_rows_h(const float * __restrict__ rows, const int * __restrict__ at, _Float16 * __restrict__ R) { img_rows(rows, at, R); }
