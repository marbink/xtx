// GEMVs of Muse-Glimmer with q8 activations (code object `dense_muse_gemv2`), with the operations of kernels/core/gemv.hip.
// dn_gemv2_*: two matrices with the same input in one launch (Q|K|V and the attention gate). As two launches, these small matrices (10
// to 21 MB) lose time at the start and at the end of each one, when a part of the GPU is idle. A row has the same bits as with two
// launches. Workgroups 0 .. ra / rows per workgroup - 1 do matrix A, the next ones matrix B. For 2 and 3 tokens it was slower: only one token.
// dn_gemv_q4_k_t32_b*: Q4_K for 1 to 8 tokens.
#include "lib/qtypes.h"
#include "lib/wave.h"

template <int TPR>
static __device__ __forceinline__ float row_sum(float v) {
    if constexpr (TPR >= 32) v += xshf<16>(v);
    v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
// workgroup bx of the GEMV over NB tokens: token b reads xq + b * xtok and writes y + b * ytok; a token has the same bits for each NB
template <class T, int TPR, int UNR, int NB>
static __device__ __forceinline__ void part(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, int K, int nrows, int xtok, int ytok, int bx) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, row = (bx * 4 + wave) * (32 / TPR) + lane / TPR, sub = lane % TPR;
    const int nblk = K / T::QK, nunits = nblk * T::UNITS;
    if (row >= nrows) return;                                            // wave-uniform: nrows is a multiple of 32 / TPR
    const uint8_t * w = W + (size_t) row * nblk * T::BYTES;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
#pragma unroll UNR
    for (int t = sub; t < nunits; t += TPR) {
        const int blk = t / T::UNITS, u = t % T::UNITS;
        const typename T::R r = T::load(w + blk * T::BYTES, u);
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] += T::dotr(r, u, xq + (size_t) b * xtok + blk * T::QK, xd + (size_t) b * xtok / 32 + blk * (T::QK / 32), T::TAB());
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) { const float a = row_sum<TPR>(acc[b]); if (sub == 0) y[(size_t) b * ytok + row] = a; }
}
#define G2(na, TA, TPRA, UA, nb, TB) \
    extern "C" __global__ void __launch_bounds__(128) dn_gemv2_##na##_##nb(const uint8_t * wa, const uint8_t * wb, const int8_t * xq, const float * xd, \
            float * ya, float * yb, int K, int ra, int rb) { \
        const int ga = ra / (4 * (32 / TPRA)), g = blockIdx.x; \
        if (g < ga) part<TA, TPRA, UA, 1>(wa, xq, xd, ya, K, ra, 0, 0, g); else part<TB, 16, 1, 1>(wb, xq, xd, yb, K, rb, 0, 0, g - ga); }
G2(q4_k, T_Q4_K, 32, 1, iq3_xxs, T_IQ3_XXS_X2) G2(q4_k, T_Q4_K, 32, 1, iq3_s, T_IQ3_S_X2)
G2(q5_k, T_Q5_K, 32, 2, iq3_xxs, T_IQ3_XXS_X2) G2(q5_k, T_Q5_K, 32, 2, iq3_s, T_IQ3_S_X2)

// Q4_K with 32 lanes for each row (one row for each wave): 2 % faster than the default of the core (16 lanes) on the matrices of this model
#define G1(NB) \
    extern "C" __global__ void __launch_bounds__(128) dn_gemv_q4_k_t32_b##NB(const uint8_t * W, const int8_t * xq, const float * xd, float * y, int K, int nrows, \
            int xtok, int ytok) { part<T_Q4_K, 32, 1, NB>(W, xq, xd, y, K, nrows, xtok, ytok, blockIdx.x); }
G1(1) G1(2) G1(3) G1(4) G1(5) G1(6) G1(7) G1(8)
