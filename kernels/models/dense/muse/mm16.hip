// Matrix products for 1 to 16 tokens (code object `dense_muse_mm`; the verify batch of speculative decoding, src/models/dense/muse/
// spec.rs): Y[t][n] = sum over k of X[t][k] * W[n][k] with quantised weights, f16 activations and WMMA.
// The prefill GEMMs (kernels/lib/gemm.h) put each weight tile in LDS, which pays for 64 rows or more. Here one wave has 16
// weight rows x 16 tokens and keeps all in registers: lane l dequantises 32 weights of row l % 16 (lanes 16 .. 31: the next
// 32) and gets the other 32 from lane l ^ 16. The 8 waves of a workgroup work on the same 16 rows and share the K range; LDS
// has their 8 partial sums at the end only.
// The value of token t depends on row t of X only, and the operations are the same for each number of tokens: a token has
// the same bits in a batch of 1 and in a batch of 16.
#include "lib/gemm.h"

static __device__ __forceinline__ uint32_t swap16(uint32_t v) { return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, false); }

// 32 weights as 16 packed f16 pairs: the registers of a unit, then the values. As the FDS of gemm.h, but the scale of a group is one f16
// value (d * group scale, rounded one time) and the weights use packed f16 operations: a weight differs by 2^-11 of its value at most
template <class T> struct Deq {
    using R = typename FDS<T>::R;
    static constexpr int LT = FDQ<T>::LT;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) { FDQ<T>::init(tab, tid); }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return FDS<T>::load(b, c); }
    static __device__ __forceinline__ void run(const R & r, int c, uint32_t * o, const uint4 * tab) { FDS<T>::deqr(r, c, o, tab); }
};
// Q5_K: the values of T_Q5_K::deq, rounded to f16 (one fma, as Q4_K)
template <> struct Deq<T_Q5_K> {
    struct R { u32x4e h, hb0, hb1, q0, q1; };
    static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ R load(const uint8_t * b, int c) {
        const int j = c / 2;
        return R{WLD(u32x4e, b), WLD(u32x4e, b + 16), WLD(u32x4e, b + 32), WLD(u32x4e, b + 48 + 32 * j), WLD(u32x4e, b + 64 + 32 * j)};
    }
    static __device__ __forceinline__ void run(const R & r, int c, uint32_t * o, const uint4 *) {
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);
        const float d1 = h2f(r.h.x & 0xFFFF) * (float) sc, m1 = h2f(r.h.x >> 16) * (float) m;
        const uint32_t q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        const uint32_t hb[8] = {r.hb0.x, r.hb0.y, r.hb0.z, r.hb0.w, r.hb1.x, r.hb1.y, r.hb1.z, r.hb1.w};
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = ((q[t] >> (4 * (c % 2))) & 0x0F0F0F0Fu) | (((hb[t] >> c) & 0x01010101u) << 4);
            const h2v x0 = uh(mag_lo(w)) - cc, x1 = uh(mag_hi(w)) - cc;
            o[2*t] = hu(h2v{(_Float16) __builtin_fmaf((float) x0[0], d1, -m1), (_Float16) __builtin_fmaf((float) x0[1], d1, -m1)});
            o[2*t + 1] = hu(h2v{(_Float16) __builtin_fmaf((float) x1[0], d1, -m1), (_Float16) __builtin_fmaf((float) x1[1], d1, -m1)});
        }
    }
};
// IQ2_S: d * (2 sc + 1) / 8 * (+- g), with the grid (1024 x 8 bytes) in LDS
template <> struct Deq<T_IQ2_S> {
    using R = T_IQ2_S::R;
    static constexpr int LT = 512;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) { tab[tid] = ((const uint4 *) iq2s_grid)[tid]; tab[256 + tid] = ((const uint4 *) iq2s_grid)[256 + tid]; }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return T_IQ2_S::load(b, c); }
    static __device__ __forceinline__ void run(const R & r, int, uint32_t * o, const uint4 * tab) {
        const uint32_t qh = (r.qh >> 16) & 0xFF, sc = r.sc >> 24;
        const float d = h2f(r.d & 0xFFFF) * 0.125f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint2 g = ((const uint2 *) tab)[((r.g >> (8 * il)) & 0xFF) | (((qh >> (2 * il)) & 3) << 8)];
            const float db = d * (float)(2 * ((sc >> (4 * (il / 2))) & 0xF) + 1);
            const uint32_t s = r.sg >> (8 * il);
            const uint32_t v[4] = {mag_lo(g.x), mag_hi(g.x), mag_lo(g.y), mag_hi(g.y)};
            const h2v cc = h2s(1024.f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t sm = (((s >> (2 * j)) & 1) << 15) | (((s >> (2 * j + 1)) & 1) << 31);
                o[4 * il + j] = hu(uh(hu(uh(v[j]) - cc) ^ sm) * h2s(db));
            }
        }
    }
};

static __device__ __forceinline__ h2v fma2(h2v a, h2v b, h2v c) { return __builtin_elementwise_fma(a, b, c); }
template <> struct Deq<T_Q4_K> {
    using R = FDS<T_Q4_K>::R;
    static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return FDS<T_Q4_K>::load(b, c); }
    static __device__ __forceinline__ void run(const R & r, int c, uint32_t * o, const uint4 *) {
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);
        const h2v d1 = h2s(h2f(r.h.x & 0xFFFF) * (float) sc), m1 = h2s(-(h2f(r.h.x >> 16) * (float) m)), cc = h2s(1024.f);
        const uint32_t qa[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (qa[t] >> (4 * (c % 2))) & 0x0F0F0F0Fu;
            o[2*t] = hu(fma2(uh(mag_lo(w)) - cc, d1, m1));
            o[2*t + 1] = hu(fma2(uh(mag_hi(w)) - cc, d1, m1));
        }
    }
};
template <> struct Deq<T_IQ3_S> {
    using F = FDS<T_IQ3_S>; using R = F::R;
    static constexpr int LT = FDQ<T_IQ3_S>::LT;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) { FDQ<T_IQ3_S>::init(tab, tid); }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return F::load(b, c); }
    static __device__ __forceinline__ void run(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint2 * sn = (const uint2 *)(tab + 256);
        const h2v f = h2s(h2f(r.d & 0xFFFF) * (float)(1 + 2*((r.sc >> (4*(ib % 2))) & 0xF)));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? r.q.x : r.q.y;
            const uint2 g1 = gt[((qw >> (16*(il & 1))) & 0xFF) | (((r.qh >> (2*il)) & 1) << 8)], g2 = gt[((qw >> (16*(il & 1) + 8)) & 0xFF) | (((r.qh >> (2*il + 1)) & 1) << 8)];
            const uint2 m1 = sn[(r.sg >> (8*il)) & 0xF], m2 = sn[(r.sg >> (8*il + 4)) & 0xF];
            o[4*il + 0] = hu(uh(g1.x ^ m1.x) * f); o[4*il + 1] = hu(uh(g1.y ^ m1.y) * f);
            o[4*il + 2] = hu(uh(g2.x ^ m2.x) * f); o[4*il + 3] = hu(uh(g2.y ^ m2.y) * f);
        }
    }
};
template <> struct Deq<T_IQ3_XXS> {
    using F = FDS<T_IQ3_XXS>; using R = F::R;
    static constexpr int LT = FDQ<T_IQ3_XXS>::LT;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) { FDQ<T_IQ3_XXS>::init(tab, tid); }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return F::load(b, c); }
    static __device__ __forceinline__ void run(const R & r, int, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint4 * st = tab + 128;
        const h2v f = h2s(h2f(r.d & 0xFFFF) * ((float)(2 * (r.aux >> 28) + 1) * 0.25f));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? r.q.x : r.q.y;
            const uint2 g1 = gt[(qw >> (16*(l & 1))) & 0xFF], g2 = gt[(qw >> (16*(l & 1) + 8)) & 0xFF];
            const uint4 sm = st[(r.aux >> (7*l)) & 127];
            o[4*l + 0] = hu(uh(g1.x ^ sm.x) * f); o[4*l + 1] = hu(uh(g1.y ^ sm.y) * f);
            o[4*l + 2] = hu(uh(g2.x ^ sm.z) * f); o[4*l + 3] = hu(uh(g2.y ^ sm.w) * f);
        }
    }
};
// a[i] = the values of lanes 0 .. 15 in both lane halves, b[i] = those of lanes 16 .. 31 (a and b start as copies of own)
static __device__ __forceinline__ void spread8(uint32_t * a, uint32_t * b) {
#define PX(d, v) "v_permlanex16_b32 %" #d ", %" #v ", %16, %17 op_sel:[1,0]\n"
    asm volatile("s_mov_b32 exec_lo, 0xffff0000\n"
        PX(0, 8) PX(1, 9) PX(2, 10) PX(3, 11) PX(4, 12) PX(5, 13) PX(6, 14) PX(7, 15)
        "s_mov_b32 exec_lo, 0x0000ffff\n"
        PX(8, 8) PX(9, 9) PX(10, 10) PX(11, 11) PX(12, 12) PX(13, 13) PX(14, 14) PX(15, 15)
        "s_mov_b32 exec_lo, -1\n"
        : "+&v"(a[0]), "+&v"(a[1]), "+&v"(a[2]), "+&v"(a[3]), "+&v"(a[4]), "+&v"(a[5]), "+&v"(a[6]), "+&v"(a[7]),
          "+&v"(b[0]), "+&v"(b[1]), "+&v"(b[2]), "+&v"(b[3]), "+&v"(b[4]), "+&v"(b[5]), "+&v"(b[6]), "+&v"(b[7])
        : "s"(0x76543210), "s"(0xfedcba98));
#undef PX
}

template <class T>
static __device__ __forceinline__ void mm16(const uint8_t * __restrict__ W, int K, const _Float16 * __restrict__ X, int ldx,
        float * __restrict__ Y, int ldy, int M, int bx) {
    constexpr int NW = 8, STEP = 64 * NW, GPB = T::QK / 32, LT = Deq<T>::LT;
    __shared__ uint4 Tl[LT > 0 ? LT : 1];
    __shared__ f32x8 part[NW][32];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    if constexpr (LT > 0) { Deq<T>::init(Tl, tid); __syncthreads(); }
    const uint8_t * wrow = W + (size_t)(bx * 16 + col) * ((size_t)(K / T::QK) * T::BYTES);
    const _Float16 * xrow = X + (size_t)(col < M ? col : 0) * ldx;
    f32x8 acc = f32x8{};
    constexpr int XN = 8, XS = 8;
    struct In { typename Deq<T>::R raw; uint4 x[XN]; } in[2];
    auto load = [&](In & r, int k0) __attribute__((always_inline)) {
        const int kg = k0 / 32 + hi;
        r.raw = Deq<T>::load(wrow + (kg / GPB) * T::BYTES, kg % GPB);
#pragma unroll
        for (int c = 0; c < XN; ++c) r.x[c] = *(const uint4 *)(xrow + k0 + XS * c);
    };
    // the products of 64 weights; the loads of the next step (into the other registers) overlap them
    auto step = [&](In & r, In & next, int k0) __attribute__((always_inline)) {
        const int kg = k0 / 32 + hi;
        uint32_t own[16], b[2][16];
        Deq<T>::run(r.raw, kg % GPB, own, Tl);
        if (k0 + STEP < K) load(next, k0 + STEP);
#pragma unroll
        for (int i = 0; i < 16; ++i) b[0][i] = b[1][i] = own[i];
        spread8(b[0], b[1]); spread8(b[0] + 8, b[1] + 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            struct B8 { uint32_t v[8]; } f;
#pragma unroll
            for (int i = 0; i < 8; ++i) f.v[i] = b[c >> 1][(c & 1) * 8 + i];
            struct U8 { uint4 a, b; } u{r.x[2 * c], r.x[2 * c + 1]};
            acc = wmma(__builtin_bit_cast(h16x16, u), __builtin_bit_cast(h16x16, f), acc);
        }
    };
    int k0 = w * 64;
    if (k0 < K) load(in[0], k0);
    while (k0 < K) {
        step(in[0], in[1], k0);
        k0 += STEP;
        if (k0 >= K) break;
        step(in[1], in[0], k0);
        k0 += STEP;
    }
    part[w][lane] = acc;
    __syncthreads();
    // element v of lane l: token 2 v + hi, row col; thread tid writes element w of lane `lane`
    const int t = 2 * w + hi;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) s += part[i][lane][w];
    if (t < M) Y[(size_t) t * ldy + bx * 16 + col] = s;
}
#define MM16(name, T) \
    extern "C" __global__ void __launch_bounds__(256) dn_mm16_##name(const uint8_t * W, int K, const _Float16 * X, int ldx, float * Y, int ldy, int M) { \
        mm16<T>(W, K, X, ldx, Y, ldy, M, blockIdx.x); }
MM16(q4_k, T_Q4_K) MM16(iq3_s, T_IQ3_S) MM16(iq3_xxs, T_IQ3_XXS) MM16(iq2_s, T_IQ2_S) MM16(q5_k, T_Q5_K)

// two matrices with the same input in one launch (as gemv2.hip): rows / 16 workgroups for A, then those of B
#define MM16X2(na, TA, nb, TB) \
    extern "C" __global__ void __launch_bounds__(256) dn_mm16x2_##na##_##nb(const uint8_t * wa, const uint8_t * wb, int K, const _Float16 * X, \
            float * ya, float * yb, int ga, int lda, int ldb, int M) { \
        const int g = blockIdx.x; \
        if (g < ga) mm16<TA>(wa, K, X, K, ya, lda, M, g); else mm16<TB>(wb, K, X, K, yb, ldb, M, g - ga); }
MM16X2(q4_k, T_Q4_K, iq3_xxs, T_IQ3_XXS) MM16X2(q4_k, T_Q4_K, iq3_s, T_IQ3_S) MM16X2(q5_k, T_Q5_K, iq3_xxs, T_IQ3_XXS) MM16X2(q5_k, T_Q5_K, iq3_s, T_IQ3_S)
