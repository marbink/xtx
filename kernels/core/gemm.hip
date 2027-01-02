// Generic prefill GEMM kernels (gfx1100): quantised-weight WMMA GEMM per type (plain, swiglu epilogue, fast dequantisation,
// pipelined, probe, f16 output variants), f32 / bf16 weight GEMM, and the int8 WMMA path for Q8_0 (q8x_quant, gemm_*_i8).
// Matrix products use RDNA3 WMMA (v_wmma_f32_16x16x16_f16, wave32): f16 inputs, f32 accumulation. The templates are in
// lib/gemm.h. Built with -mllvm -amdgpu-use-amdgpu-trackers (kernels/build.list), as prefill.hip before P5 step 5.3.
#include "lib/gemm.h"

XTX_FOR_TYPES(GEMM_KERNELS)
XTX_FOR_TYPES(GEMM_SW_KERNELS)
XTX_FOR_FD_TYPES(GEMM_FD_KERNELS)
XTX_FOR_PL_TYPES(GEMM_PL_ALL)
XTX_FOR_PL_TYPES(GEMM_PL_H)
XTX_FOR_PL_TYPES(GEMM_PL_W4_ALL)
// GEMM of nw weight rows with 0 < nw % 128 <= 16: BM X rows per workgroup for the full N tiles, gemm_tail_impl for the last rows.
// grid ceil(M / BM) x ceil(nw / 128)
#define GEMM_TAIL(BM) \
    extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m##BM##_tail(const uint8_t * W, int K, const _Float16 * X, int ldx, float * Y, int ldy, int M, int nw) { \
        const int n0 = nw / 128 * 128; \
        if ((int) blockIdx.y * 128 < n0) { if ((int) blockIdx.x * BM < M) gemm_pl_impl<T_Q8_0, BM, false, 0, 1>(W, 0, K, X, ldx, nullptr, Y, ldy, M, nullptr, nullptr); } \
        else gemm_tail_impl<T_Q8_0>(W, K, X, ldx, Y, ldy, M, n0, nw - n0); }
GEMM_TAIL(32) GEMM_TAIL(64) GEMM_TAIL(96)
extern "C" __global__ void __launch_bounds__(128) gemmw_bf16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M, int split) { gemmw_impl<false>(W, K, N, X, ldx, Y, ldy, M, split); }
extern "C" __global__ void __launch_bounds__(128) gemmw_f32(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M, int split) { gemmw_impl<true>(W, K, N, X, ldx, Y, ldy, M, split); }
extern "C" __global__ void __launch_bounds__(256) gemmf_f32(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_F32>(W, K, N, X, ldx, Y, ldy, M); }
extern "C" __global__ void __launch_bounds__(256) gemmf_bf16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_BF16>(W, K, N, X, ldx, Y, ldy, M); }
extern "C" __global__ void __launch_bounds__(256) gemmf_f16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_F16>(W, K, N, X, ldx, Y, ldy, M); }
// X f16 [M][ldx] (K columns) -> Xq int8 [M][K] (row stride K), Xd f32 [M][K / 32]. One thread per 32-block. grid ceil(M * K / 32 / 256) x 256
extern "C" __global__ void __launch_bounds__(256) q8x_quant(const _Float16 * __restrict__ X, int ldx, int K, int M,
        int8_t * __restrict__ Xq, float * __restrict__ Xd) {
    const int nb = K / 32;
    const long long g = (long long) blockIdx.x * 256 + threadIdx.x;
    if (g >= (long long) M * nb) return;
    const int r = (int)(g / nb), b = (int)(g % nb);
    const h16x8 * src = (const h16x8 *)(X + (long long) r * ldx + b * 32);
    float v[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const h16x8 h = src[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[8 * i + j] = (float) h[j]; }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float d = amax / 127.f, id = amax > 0.f ? 127.f / amax : 0.f;
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t p = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) p |= ((uint32_t)(uint8_t)(int8_t) fminf(127.f, fmaxf(-127.f, rintf(v[4 * i + j] * id)))) << (8 * j);
        w[i] = p;
    }
    uint4 * dst = (uint4 *)(Xq + (long long) r * K + b * 32);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]); dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    Xd[(long long) r * nb + b] = d;
}
#define GEMM_I8_ARGS const uint8_t * W, int K, const int8_t * Xq, const float * Xd
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m64_i8(GEMM_I8_ARGS, float * Y, int ldy, int M) { gemm_i8_impl<64, false>(W, K, Xq, Xd, Y, ldy, M, nullptr); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m128_i8(GEMM_I8_ARGS, float * Y, int ldy, int M) { gemm_i8_impl<128, false>(W, K, Xq, Xd, Y, ldy, M, nullptr); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m64_sw_i8(GEMM_I8_ARGS, _Float16 * Y, int ldy, int M) { gemm_i8_impl<64, true>(W, K, Xq, Xd, nullptr, ldy, M, Y); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m128_sw_i8(GEMM_I8_ARGS, _Float16 * Y, int ldy, int M) { gemm_i8_impl<128, true>(W, K, Xq, Xd, nullptr, ldy, M, Y); }
