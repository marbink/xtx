// WMMA GEMM templates (templates, macros and helpers only; no kernel is defined here). Split out of prefill.hip in P5 step
// 5.3, unchanged. core/gemm.hip instantiates them at run-time shapes (K, N, M are arguments; tile sizes are compile-time
// constants of the templates). A model file may include this header to build its own GEMM-based fused kernel.
//   - quantised-weight GEMM gemm_impl and the fast-dequantisation (FDQ) and pipelined (gemm_pl_impl) variants,
//   - f32 / bf16 weight GEMM (gemmf_impl, gemmw_impl),
//   - int8 WMMA GEMM for Q8_0 weights (gemm_i8_impl).
#pragma once
#include "lib/qtypes.h"
#include "lib/wmma.h"

// ---------------------------------------------------------------- fast weight dequantisation for the GEMM (FD kernels)
// FDQ<T>::deqh(b, c, o, tab) writes the 32 weights of T::deq(b, c, .) as 16 packed f16 pairs, bit-identical to the old
// path's (_Float16) of T::deq's f32 values for every block (argument per type below; the GPU check
// kernels deq_check_* were removed in P1, the Tier 1 GEMM test compares the GEMMs with the CPU reference). Building blocks:
//   mag_lo / mag_hi: v_perm puts bytes 0, 1 (2, 3) of w under 0x64: f16 0x64XX = 1024 + XX exactly, and 1024 + XX - C
//     (C an integer) is exact in f16 (v_pk_add_f16), as is any multiplication of f16 values whose result fits 11 bits.
//   mulh2(x, s): f16 x (exact) times f32 s, rounded once to f16 (v_fma_mix*_f16, addend -0 = a multiplication, also for the
//     sign of zero). Where the f32 multiplication is exact (stated per type), this equals the old f32 multiplication -> f16 conversion.
// IQ tables (grid values as f16, sign masks, kvalues) are built in LDS once per work-group by init(tab, tid) (LT
// uint4 = LT * 16 bytes; LT = 0: none), instead of dependent global table loads.
typedef _Float16 h2v __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ uint32_t hu(h2v v) { return __builtin_bit_cast(uint32_t, v); }
static __device__ __forceinline__ h2v uh(uint32_t v) { return __builtin_bit_cast(h2v, v); }
static __device__ __forceinline__ uint32_t mag_lo(uint32_t w) { return __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u); }
static __device__ __forceinline__ uint32_t mag_hi(uint32_t w) { return __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u); }
static __device__ __forceinline__ uint32_t mulh2(h2v x, float s) {
    return hu(h2v{(_Float16)((float) x[0] * s), (_Float16)((float) x[1] * s)});
}
static __device__ __forceinline__ h2v h2s(float v) { const _Float16 h = (_Float16) v; return h2v{h, h}; }
template <class T> struct FDQ { static constexpr bool ON = false; static constexpr int LT = 0; };
// Q8_0: old = f16(d * q), d f16, q int8: d * q (<= 11 + 8 bits) is exact in f32, so old = d * q rounded once to f16.
// New: (1024 + (q ^ 0x80)) - 1152 = q exactly in f16, then v_pk_mul_f16 by d: IEEE f16 multiplication = d * q rounded once.
template <> struct FDQ<T_Q8_0> {
    static constexpr bool ON = true; static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ void deqh(const uint8_t * b, int, uint32_t * o, const uint4 *) {
        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) b);
        const h2v d2 = {d, d}, c = h2s(1152.f);
        const u32x4e q0 = WLD(u32x4e, b + 2), q1 = WLD(u32x4e, b + 18);
        const uint32_t q[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = q[j] ^ 0x80808080u;
            o[2 * j] = hu((uh(mag_lo(w)) - c) * d2);
            o[2 * j + 1] = hu((uh(mag_hi(w)) - c) * d2);
        }
    }
};
// Q6_K: old = f16(dl * (q - 32)), dl = d * sc (f32, 11 + 7 bits: exact), q - 32 in [-32, 31] (5 bits): the f32 multiplication
// has <= 23 bits, exact. New: q - 32 exact in f16 (1024 + q - 1056), mulh2 by the same dl: one rounding of the same
// exact multiplication. Zero: q = 32 gives +0 in both, so the sign of the multiplication is the same.
template <> struct FDQ<T_Q6_K> {
    static constexpr bool ON = true; static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ void deqh(const uint8_t * b, int c, uint32_t * o, const uint4 *) {
        const int ip = c / 4, k = c % 4;
        const float d = ldh(b + 208);
        const float dl0 = d * (float)(int8_t) b[192 + 8*ip + 2*k], dl1 = d * (float)(int8_t) b[193 + 8*ip + 2*k];
        const u32x4e l0 = WLD(u32x4e, b + 64*ip + 32*(k & 1)), l1 = WLD(u32x4e, b + 64*ip + 32*(k & 1) + 16);
        const u32x4e g0 = WLD(u32x4e, b + 128 + 32*ip), g1 = WLD(u32x4e, b + 128 + 32*ip + 16);
        const uint32_t L[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w}, H[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        const int ls = (k & 2) ? 4 : 0, hs = 2 * k;
        const h2v cc = h2s(1056.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = ((L[j] >> ls) & 0x0F0F0F0Fu) | (((H[j] >> hs) & 0x03030303u) << 4);
            const float dl = j < 4 ? dl0 : dl1;
            o[2 * j] = mulh2(uh(mag_lo(q)) - cc, dl);
            o[2 * j + 1] = mulh2(uh(mag_hi(q)) - cc, dl);
        }
    }
};

// IQ3_XXS: old = f16(db * g * (+-1)), db = d * (0.5 + s) * 0.5 = d * (2s + 1) / 4 (f32, 11 + 5 bits: exact), g a grid
// byte in {4, 12, .., 62}: the f32 multiplication is exact, old = d * (2s + 1) / 4 * (+-g) rounded once. New: LDS grid as f16
// and the 128 sign patterns (ksigns_iq2xs, with the parity bit) as 8 f16 sign masks each; (+-g) * ((2s + 1) / 4) is
// exact in f16 (odd part <= 31 * 31 < 2^11, value in [1, 480.5]), then one v_pk_mul_f16 by d = the same exact multiplication
// rounded once (also for subnormal / overflowing results; sign of zero: both = sign(d) xor sign).
template <> struct FDQ<T_IQ3_XXS> {
    static constexpr bool ON = true; static constexpr int LT = 256;    // [0, 128): grid 256 x 4 f16, [128, 256): signs
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
        const uint32_t g = iq3xxs_grid[tid];
        ((uint2 *) tab)[tid] = make_uint2(hu(h2v{(_Float16)(g & 0xFF), (_Float16)((g >> 8) & 0xFF)}),
                                          hu(h2v{(_Float16)((g >> 16) & 0xFF), (_Float16)(g >> 24)}));
        if (tid < 128) {
            const uint32_t sg = ksigns_iq2xs[tid];
            uint32_t m[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) m[i] = (((sg >> (2 * i)) & 1) << 15) | (((sg >> (2 * i + 1)) & 1) << 31);
            tab[128 + tid] = make_uint4(m[0], m[1], m[2], m[3]);
        }
    }
    static __device__ __forceinline__ void deqh(const uint8_t * b, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint4 * st = tab + 128;
        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) b);
        const uint2 q = ld64(b + 2 + 8*ib);
        const uint32_t aux = ld32(b + 66 + 4*ib);
        const h2v d2 = {d, d}, f2 = h2s((float)(2 * (aux >> 28) + 1) * 0.25f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? q.x : q.y;
            const uint2 g1 = gt[(qw >> (16*(l & 1))) & 0xFF], g2 = gt[(qw >> (16*(l & 1) + 8)) & 0xFF];
            const uint4 sm = st[(aux >> (7*l)) & 127];
            o[4*l + 0] = hu(uh(g1.x ^ sm.x) * f2 * d2);
            o[4*l + 1] = hu(uh(g1.y ^ sm.y) * f2 * d2);
            o[4*l + 2] = hu(uh(g2.x ^ sm.z) * f2 * d2);
            o[4*l + 3] = hu(uh(g2.y ^ sm.w) * f2 * d2);
        }
    }
};
// IQ3_S: old = f16(+-(d * (1 + 2 sc)) * g), d * (1 + 2 sc) f32 (11 + 5 bits), g in {1, 3, .., 15}: exact multiplication. New: LDS
// grid (512 x 4 f16) and the 16 sign nibbles as 4 f16 sign masks; (+-g) * (1 + 2 sc) exact in f16 (<= 465), then one
// v_pk_mul_f16 by d: the same exact multiplication rounded once (sign of zero as IQ3_XXS).
template <> struct FDQ<T_IQ3_S> {
    static constexpr bool ON = true; static constexpr int LT = 264;    // [0, 256): grid 512 x 4 f16, [256, 264): sign nibbles
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t g = iq3s_grid[tid + 256 * h];
            ((uint2 *) tab)[tid + 256 * h] = make_uint2(hu(h2v{(_Float16)(g & 0xFF), (_Float16)((g >> 8) & 0xFF)}),
                                                        hu(h2v{(_Float16)((g >> 16) & 0xFF), (_Float16)(g >> 24)}));
        }
        if (tid < 16) ((uint2 *)(tab + 256))[tid] = make_uint2(((tid & 1) << 15) | (((tid >> 1) & 1) << 31),
                                                               (((tid >> 2) & 1) << 15) | (((tid >> 3) & 1) << 31));
    }
    static __device__ __forceinline__ void deqh(const uint8_t * b, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint2 * sn = (const uint2 *)(tab + 256);
        const _Float16 d = __builtin_bit_cast(_Float16, *(const uint16_t *) b);
        const h2v d2 = {d, d}, f2 = h2s((float)(1 + 2*((b[106 + ib/2] >> (4*(ib % 2))) & 0xF)));
        const uint2 q = ld64(b + 2 + 8*ib);
        const uint32_t qh = b[66 + ib], sg = ld32(b + 74 + 4*ib);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? q.x : q.y;
            const uint32_t i1 = ((qw >> (16*(il & 1))) & 0xFF) | (((qh >> (2*il)) & 1) << 8);
            const uint32_t i2 = ((qw >> (16*(il & 1) + 8)) & 0xFF) | (((qh >> (2*il + 1)) & 1) << 8);
            const uint2 g1 = gt[i1], g2 = gt[i2];
            const uint2 m1 = sn[(sg >> (8*il)) & 0xF], m2 = sn[(sg >> (8*il + 4)) & 0xF];
            o[4*il + 0] = hu(uh(g1.x ^ m1.x) * f2 * d2);
            o[4*il + 1] = hu(uh(g1.y ^ m1.y) * f2 * d2);
            o[4*il + 2] = hu(uh(g2.x ^ m2.x) * f2 * d2);
            o[4*il + 3] = hu(uh(g2.y ^ m2.y) * f2 * d2);
        }
    }
};
// IQ4_XS: old = f16(dl * kv), dl = d * ls (f32, 11 + 5 bits), kv = kvalues_iq4nl (|kv| <= 127): exact f32 multiplication (<= 23
// bits). New: LDS table of the 256 bytes -> (f16 kv[lo nibble], f16 kv[hi nibble]), v_perm of two entries -> the f16
// pairs of 2 consecutive bytes, mulh2 by the same dl: the exact multiplication rounded once (kv != 0; zero only for dl = +-0,
// sign = sign(dl) xor sign(kv) in both).
template <> struct FDQ<T_IQ4_XS> {
    static constexpr bool ON = true; static constexpr int LT = 64;     // 256 x (2 f16)
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
        ((uint32_t *) tab)[tid] = hu(h2v{(_Float16) kvalues_iq4nl[tid & 0xF], (_Float16) kvalues_iq4nl[tid >> 4]});
    }
    static __device__ __forceinline__ void deqh(const uint8_t * b, int ib, uint32_t * o, const uint4 * tab) {
        const uint32_t * kt = (const uint32_t *) tab;
        const float dl = ldh(b) * (float) T_IQ4_XS::scale(b, ib);
        const u32x4e qv = WLD(u32x4e, b + 8 + 16*ib);
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t e0 = kt[q[t] & 0xFF], e1 = kt[(q[t] >> 8) & 0xFF], e2 = kt[(q[t] >> 16) & 0xFF], e3 = kt[q[t] >> 24];
            o[2*t]         = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x05040100u)), dl);   // weights 4t, 4t + 1
            o[2*t + 1]     = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x05040100u)), dl);   // 4t + 2, 4t + 3
            o[8 + 2*t]     = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x07060302u)), dl);   // 16 + 4t, ..
            o[8 + 2*t + 1] = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x07060302u)), dl);
        }
    }
};
// Q4_K: old = f16(d1 * q - m1) with d1 = d * sc, m1 = dmin * m (f32, exact), q a nibble; the compiler computes it as one
// v_fma_mix*_f16 (d1, (float) q, -m1) in the old kernels. New: q exact in f16 (1024 + q - 1024), the same fma with the
// same operand values (v_fma_mix converts the f16 q to f32 exactly): the same instruction on the same values.
template <> struct FDQ<T_Q4_K> {
    static constexpr bool ON = true; static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ void deqh(const uint8_t * b, int c, uint32_t * o, const uint4 *) {
        const int j = c / 2, hs = 4 * (c % 2);
        int sc, m; q4k_scale_min(b + 4, c, sc, m);
        const float d1 = ldh(b) * (float) sc, m1 = ldh(b + 2) * (float) m;
        const u32x4e q0 = WLD(u32x4e, b + 16 + 32*j), q1 = WLD(u32x4e, b + 32 + 32*j);
        const uint32_t qa[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (qa[t] >> hs) & 0x0F0F0F0Fu;
            const h2v x0 = uh(mag_lo(w)) - cc, x1 = uh(mag_hi(w)) - cc;
            o[2*t] = hu(h2v{(_Float16) __builtin_fmaf((float) x0[0], d1, -m1), (_Float16) __builtin_fmaf((float) x0[1], d1, -m1)});
            o[2*t + 1] = hu(h2v{(_Float16) __builtin_fmaf((float) x1[0], d1, -m1), (_Float16) __builtin_fmaf((float) x1[1], d1, -m1)});
        }
    }
};

// ---------------------------------------------------------------- quantised-weight GEMM: Y[r][n] = sum_k X[r][k] W[n][k]
// W: GGML blocks (rows of K), dequantised per 32-element group into LDS as f16 (T::deq, bit-exact vs gguf-py, then
// rounded to f16). X: f16 activations, row r of the tile = X[xrows ? xrows[r0+i] : r0+i]. Y: f32 rows r0+i.
// Tiles: dense (tiles == null): blockIdx.x * BM .. ; grouped MoE: tiles[3b..3b+2] = (expert, first row, rows), only
// blockIdx.x < ntiles[0] work. Weight rows n0 = blockIdx.y * 128. 256 threads = 8 waves as 2 (M) x 4 (N), each wave
// BM/2 x 32 outputs. N must be a multiple of 128, K of 64.
#define GBK 64
#define GLDK (GBK + 8)
// SW (swiglu epilogue switch): W = [gate rows 0..H-1 | up rows H..2H-1] (H = gridDim.y * 64); the tile of blockIdx.y holds gate rows
// d0 .. d0+63 and up rows H+d0 .. H+d0+63 (d0 = blockIdx.y * 64): LDS weight row s = wn*32 + j*16 + c gets weight row
// j*H + d0 + wn*16 + c, so lane (lane & 15) = c of wave wn holds gate (j = 0) and up (j = 1) of output d0 + wn*16 + c in
// acc[i][0] / acc[i][1]. Only the B columns a WMMA uses change (and c = d % 16, the column inside the 16-wide WMMA, is the
// same as in the plain tile); X tile, K steps, WMMA order and accumulation are those of the plain GEMM. Epilogue = the
// expression of swiglu_b: Y16[row][d] = (f16)(silu(g) * u), row stride ldy halves; Y (f32) is not written.
template <class T, int BM, bool PF = false, bool SW = false, bool FD = false>
static __device__ __forceinline__ void gemm_impl(const uint8_t * __restrict__ W, long long estride, int K,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows, float * __restrict__ Y, int ldy, int M,
        const int * __restrict__ tiles, const int * __restrict__ ntiles, _Float16 * __restrict__ Y16 = nullptr) {
    constexpr int BN = 128, TM = BM / 32;
    __shared__ __attribute__((aligned(16))) _Float16 Ws[BN * GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * GLDK];
    static_assert(!FD || FDQ<T>::ON, "FD: no fast dequantisation for this type");
    constexpr int LT = FD ? FDQ<T>::LT : 0;
    __shared__ uint4 Tl[LT > 0 ? LT : 1];                           // FD: the type's LDS tables
    int e = 0, r0, nr;
    if (tiles) {
        if ((int) blockIdx.x >= ntiles[0]) return;
        e = tiles[3 * blockIdx.x]; r0 = tiles[3 * blockIdx.x + 1]; nr = tiles[3 * blockIdx.x + 2];
    } else {
        r0 = blockIdx.x * BM; nr = min(BM, M - r0);
    }
    const int n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if constexpr (LT > 0) { FDQ<T>::init(Tl, tid); __syncthreads(); }
    const long long rowbytes = (long long)(K / T::QK) * T::BYTES;
    constexpr int GPB = T::QK / 32;
    // producer roles
    const int wr = tid >> 1, wg = tid & 1;                          // weight row of the tile, 32-group within GBK
    const uint8_t * wrow = SW
        ? W + (long long) e * estride + (long long)(((wr >> 4) & 1) * (int)(gridDim.y * 64) + (int) blockIdx.y * 64 + (wr >> 5) * 16 + (wr & 15)) * rowbytes
        : W + (long long) e * estride + (long long)(n0 + wr) * rowbytes;
    constexpr int XV = BM * 8 / 256;                                // uint4 (8 halves) per thread
    const _Float16 * xp[XV];
    int xo[XV];
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int idx = tid * XV + v, r = idx >> 3, c = idx & 7;
        xo[v] = r * GLDK + c * 8;
        const int rr = r < nr ? (xrows ? xrows[r0 + r] : r0 + r) : -1;
        xp[v] = rr >= 0 ? X + (long long) rr * ldx + c * 8 : nullptr;
    }
    const int wm = wave >> 2, wn = wave & 3;
    f32x8 acc[TM][2];
#pragma unroll
    for (int i = 0; i < TM; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }
    // produce: the raw loads and the dequantisation of the weight group (T::deq) and the X loads of the K step at k0.
    // store: the two barriers around the LDS writes. mma: the WMMA of the K step. PF: the produce of step k0 + GBK is issued
    // between store and mma of step k0 (registers double buffered), so its global loads and its ALU work overlap the WMMA chain
    // (the order of the WMMA and of the accumulation is unchanged: same results)
    auto produce = [&](const int k0, float * o, uint4 * xv) __attribute__((always_inline)) {
        const int kg = k0 / 32 + wg;
        if constexpr (FD) {   // o[0..15] = the bits of the 16 packed f16 pairs of FDQ<T>::deqh (bit casts, no conversion)
            uint32_t oh[16];
            FDQ<T>::deqh(wrow + (kg / GPB) * T::BYTES, kg % GPB, oh, Tl);
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] = __builtin_bit_cast(float, oh[i]);
        }
        else T::deq(wrow + (kg / GPB) * T::BYTES, kg % GPB, o);
#pragma unroll
        for (int v = 0; v < XV; ++v) xv[v] = xp[v] ? *(const uint4 *)(xp[v] + k0) : make_uint4(0, 0, 0, 0);
    };
    auto store = [&](const float * o, const uint4 * xv) __attribute__((always_inline)) {
        __syncthreads();
        if constexpr (FD) {
            uint4 * dst = (uint4 *)(Ws + wr * GLDK + wg * 32);
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[j] = make_uint4(__builtin_bit_cast(uint32_t, o[4 * j]), __builtin_bit_cast(uint32_t, o[4 * j + 1]),
                                                            __builtin_bit_cast(uint32_t, o[4 * j + 2]), __builtin_bit_cast(uint32_t, o[4 * j + 3]));
        } else {
            _Float16 * dst = Ws + wr * GLDK + wg * 32;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h16x8 hv;
#pragma unroll
                for (int i = 0; i < 8; ++i) hv[i] = (_Float16) o[8 * j + i];
                *(h16x8 *)(dst + 8 * j) = hv;
            }
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) *(uint4 *)(Xs + xo[v]) = xv[v];
        __syncthreads();
    };
    auto mma = [&]() __attribute__((always_inline)) {
        // 16-row sub-tiles past the tile's rows are skipped (wave-uniform), which matters for the MoE tiles
#pragma unroll
        for (int kk = 0; kk < GBK; kk += 16) {
            h16x16 a[TM], b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = *(const h16x16 *)(Ws + (wn * 32 + j * 16 + (lane & 15)) * GLDK + kk);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if ((wm * TM + i) * 16 >= nr) break;
                a[i] = *(const h16x16 *)(Xs + (wm * TM * 16 + i * 16 + (lane & 15)) * GLDK + kk);
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = wmma(a[i], b[j], acc[i][j]);
            }
        }
    };
    if constexpr (PF) {
        float o[32]; uint4 xv[XV];
        produce(0, o, xv);
        for (int k0 = 0; k0 < K; k0 += GBK) {
            store(o, xv);
            float on[32]; uint4 xn[XV];
            const bool more = k0 + GBK < K;
            if (more) produce(k0 + GBK, on, xn);
            mma();
            if (more) {
#pragma unroll
                for (int i = 0; i < (FD ? 16 : 32); ++i) o[i] = on[i];
#pragma unroll
                for (int v = 0; v < XV; ++v) xv[v] = xn[v];
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += GBK) {
            float o[32]; uint4 xv[XV];
            produce(k0, o, xv);
            store(o, xv);
            mma();
        }
    }
    if constexpr (SW) {
        (void) Y;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                const int d = (int) blockIdx.y * 64 + wn * 16 + (lane & 15);
                if (t < nr) {
                    const float g = acc[i][0][v], u = acc[i][1][v];
                    Y16[(long long)(r0 + t) * ldy + d] = (_Float16)(silu(g) * u);
                }
            }
    } else {
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                const int n = n0 + wn * 32 + j * 16 + (lane & 15);
                if (t < nr) Y[(long long)(r0 + t) * ldy + n] = acc[i][j][v];
            }
    }
}
#define GEMM_KERNELS(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64p(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128p(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); }
// gate/up GEMM + swiglu epilogue (SW above): same arguments as gemm_*, Y = the f16 output [rows][H] (ldy halves)
#define GEMM_SW_KERNELS(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_sw(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, false, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_sw(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, false, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64p_sw(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128p_sw(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); }
// the same kernels with the fast dequantisation (FD, FDQ above): gemm_<type>_m{64,128}[p][_sw]_fd, chosen at run time by
// the fast-dequantisation switch (src/core/prefill.rs); outputs bit-identical to the kernels without _fd
#define GEMM_FD_KERNELS(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, false, false, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, false, false, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64p_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, true, false, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128p_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, true, false, true>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_sw_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, false, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_sw_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, false, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64p_sw_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 64, true, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128p_sw_fd(const uint8_t * W, long long es, int K, \
        const _Float16 * X, int ldx, const int * xr, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_impl<T, 128, true, true, true>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); }
#define XTX_FOR_FD_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K) \
    X(iq2_s, T_IQ2_S) X(q5_k, T_Q5_K)

// ---------------------------------------------------------------- GEMM pipelining experiments (gemm_*_fd_pl*, gemm_*_fd_x*)
// FDS<T>: FDQ<T>::deqh split in two: load(b, c) = all global loads of the 32-weight group into registers (R), deqr(R, c, o,
// tab) = the dequantisation of those registers; deqr(load(b, c), c, o, tab) gives the values of deqh (the same operations on
// the same bytes), so the kernels below are bit-identical to the _fd kernels.
// FDS<T>::loadu(a, c) = load(b, c) with an accessor a of the block's bytes at offset o: a.q4(o) 16 bytes, a.q2(o) 8, a.q1(o)
// 4, a.b1(o) 1 byte. BPtr: pointer b. BBuf (PL & 8): buffer loads, wave-uniform base + offset in SGPRs (resource, soffset)
// + the lane's 32-bit byte offset (voffset): no per-lane 64-bit address arithmetic. Same bytes, same values.
struct BPtr {
    const uint8_t * b;
    __device__ __forceinline__ u32x4e q4(int o) const { return WLD(u32x4e, b + o); }
    __device__ __forceinline__ uint2 q2(int o) const { return ld64(b + o); }
    __device__ __forceinline__ uint32_t q1(int o) const { return ld32(b + o); }
    __device__ __forceinline__ uint32_t b1(int o) const { return b[o]; }
};
struct BBuf {
    __amdgpu_buffer_rsrc_t r; int so; uint32_t vo;      // so: wave-uniform byte offset of the block, vo: the lane's
    __device__ __forceinline__ u32x4e q4(int o) const { return __builtin_amdgcn_raw_buffer_load_b128(r, vo, so + o, 0); }
    __device__ __forceinline__ uint2 q2(int o) const { const u32x2e v = __builtin_amdgcn_raw_buffer_load_b64(r, vo, so + o, 0); return make_uint2(v.x, v.y); }
    __device__ __forceinline__ uint32_t q1(int o) const { return __builtin_amdgcn_raw_buffer_load_b32(r, vo, so + o, 0); }
    __device__ __forceinline__ uint32_t b1(int o) const { return __builtin_amdgcn_raw_buffer_load_b8(r, vo, so + o, 0); }
};
// raw buffer resource over [p, p + 4 GiB) (gfx11 dword 3: 0x31004000)
static __device__ __forceinline__ __amdgpu_buffer_rsrc_t brsrc(const void * p) { return __builtin_amdgcn_make_buffer_rsrc((void *) p, (short) 0, -1, 0x31004000); }
template <class T> struct FDS { static constexpr bool ON = false; };
template <> struct FDS<T_Q8_0> {
    static constexpr bool ON = true;
    struct R { u32x4e q0, q1; uint32_t d; };
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int) { return R{a.q4(2), a.q4(18), a.q1(0)}; }
    static __device__ __forceinline__ R load(const uint8_t * b, int) { return R{WLD(u32x4e, b + 2), WLD(u32x4e, b + 18), ld32(b)}; }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 *) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, c = h2s(1152.f);
        const uint32_t q[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = q[j] ^ 0x80808080u;
            o[2 * j] = hu((uh(mag_lo(w)) - c) * d2);
            o[2 * j + 1] = hu((uh(mag_hi(w)) - c) * d2);
        }
    }
};
template <> struct FDS<T_Q6_K> {
    static constexpr bool ON = true;
    struct R { u32x4e l0, l1, g0, g1; uint32_t sc, d; };   // sc: bytes 0, 1 = the two int8 scales; d: f16 bits in 31..16
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int c) {
        const int ip = c / 4, k = c % 4;
        return R{a.q4(64*ip + 32*(k & 1)), a.q4(64*ip + 32*(k & 1) + 16), a.q4(128 + 32*ip),
                 a.q4(128 + 32*ip + 16), a.q1(192 + 8*ip + 2*k), a.q1(206)};
    }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) {
        const int ip = c / 4, k = c % 4;
        return R{WLD(u32x4e, b + 64*ip + 32*(k & 1)), WLD(u32x4e, b + 64*ip + 32*(k & 1) + 16), WLD(u32x4e, b + 128 + 32*ip),
                 WLD(u32x4e, b + 128 + 32*ip + 16), ld32(b + 192 + 8*ip + 2*k), ld32(b + 206)};
    }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
        const int k = c % 4;
        const float d = h2f(r.d >> 16);
        const float dl0 = d * (float)(int8_t)(r.sc & 0xFF), dl1 = d * (float)(int8_t)((r.sc >> 8) & 0xFF);
        const uint32_t L[8] = {r.l0.x, r.l0.y, r.l0.z, r.l0.w, r.l1.x, r.l1.y, r.l1.z, r.l1.w};
        const uint32_t H[8] = {r.g0.x, r.g0.y, r.g0.z, r.g0.w, r.g1.x, r.g1.y, r.g1.z, r.g1.w};
        const int ls = (k & 2) ? 4 : 0, hs = 2 * k;
        const h2v cc = h2s(1056.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = ((L[j] >> ls) & 0x0F0F0F0Fu) | (((H[j] >> hs) & 0x03030303u) << 4);
            const float dl = j < 4 ? dl0 : dl1;
            o[2 * j] = mulh2(uh(mag_lo(q)) - cc, dl);
            o[2 * j + 1] = mulh2(uh(mag_hi(q)) - cc, dl);
        }
    }
};
template <> struct FDS<T_IQ3_XXS> {
    static constexpr bool ON = true;
    struct R { uint2 q; uint32_t aux, d; };
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int ib) { return R{a.q2(2 + 8*ib), a.q1(66 + 4*ib), a.q1(0)}; }
    static __device__ __forceinline__ R load(const uint8_t * b, int ib) { return R{ld64(b + 2 + 8*ib), ld32(b + 66 + 4*ib), ld32(b)}; }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint4 * st = tab + 128;
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, f2 = h2s((float)(2 * (r.aux >> 28) + 1) * 0.25f);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? r.q.x : r.q.y;
            const uint2 g1 = gt[(qw >> (16*(l & 1))) & 0xFF], g2 = gt[(qw >> (16*(l & 1) + 8)) & 0xFF];
            const uint4 sm = st[(r.aux >> (7*l)) & 127];
            o[4*l + 0] = hu(uh(g1.x ^ sm.x) * f2 * d2);
            o[4*l + 1] = hu(uh(g1.y ^ sm.y) * f2 * d2);
            o[4*l + 2] = hu(uh(g2.x ^ sm.z) * f2 * d2);
            o[4*l + 3] = hu(uh(g2.y ^ sm.w) * f2 * d2);
        }
    }
};
template <> struct FDS<T_IQ3_S> {
    static constexpr bool ON = true;
    struct R { uint2 q; uint32_t qh, sg, sc, d; };     // qh, sc: the bytes b[66 + ib], b[106 + ib / 2]
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int ib) {
        return R{a.q2(2 + 8*ib), a.b1(66 + ib), a.q1(74 + 4*ib), a.b1(106 + ib/2), a.q1(0)};
    }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return loadu(BPtr{b}, c); }
    static __device__ __forceinline__ void deqr(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint2 * gt = (const uint2 *) tab;
        const uint2 * sn = (const uint2 *)(tab + 256);
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t)(r.d & 0xFFFF));
        const h2v d2 = {d, d}, f2 = h2s((float)(1 + 2*((r.sc >> (4*(ib % 2))) & 0xF)));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? r.q.x : r.q.y;
            const uint32_t i1 = ((qw >> (16*(il & 1))) & 0xFF) | (((r.qh >> (2*il)) & 1) << 8);
            const uint32_t i2 = ((qw >> (16*(il & 1) + 8)) & 0xFF) | (((r.qh >> (2*il + 1)) & 1) << 8);
            const uint2 g1 = gt[i1], g2 = gt[i2];
            const uint2 m1 = sn[(r.sg >> (8*il)) & 0xF], m2 = sn[(r.sg >> (8*il + 4)) & 0xF];
            o[4*il + 0] = hu(uh(g1.x ^ m1.x) * f2 * d2);
            o[4*il + 1] = hu(uh(g1.y ^ m1.y) * f2 * d2);
            o[4*il + 2] = hu(uh(g2.x ^ m2.x) * f2 * d2);
            o[4*il + 3] = hu(uh(g2.y ^ m2.y) * f2 * d2);
        }
    }
};
template <> struct FDS<T_IQ4_XS> {
    static constexpr bool ON = true;
    struct R { uint2 h; u32x4e q; };                   // h: bytes 0..7 (d, scales_h, scales_l)
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int ib) { return R{a.q2(0), a.q4(8 + 16*ib)}; }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return loadu(BPtr{b}, c); }
    static __device__ __forceinline__ void deqr(const R & r, int ib, uint32_t * o, const uint4 * tab) {
        const uint32_t * kt = (const uint32_t *) tab;
        const uint32_t sh = r.h.x >> 16, sl = (r.h.y >> (8*(ib/2))) & 0xFF;
        const int sc = (int)(((sl >> (4*(ib & 1))) & 0xF) | (((sh >> (2*ib)) & 3) << 4)) - 32;   // T_IQ4_XS::scale
        const float dl = h2f(r.h.x & 0xFFFF) * (float) sc;
        const uint32_t q[4] = {r.q.x, r.q.y, r.q.z, r.q.w};
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t e0 = kt[q[t] & 0xFF], e1 = kt[(q[t] >> 8) & 0xFF], e2 = kt[(q[t] >> 16) & 0xFF], e3 = kt[q[t] >> 24];
            o[2*t]         = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x05040100u)), dl);
            o[2*t + 1]     = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x05040100u)), dl);
            o[8 + 2*t]     = mulh2(uh(__builtin_amdgcn_perm(e1, e0, 0x07060302u)), dl);
            o[8 + 2*t + 1] = mulh2(uh(__builtin_amdgcn_perm(e3, e2, 0x07060302u)), dl);
        }
    }
};
template <> struct FDS<T_Q4_K> {
    static constexpr bool ON = true;
    struct R { u32x4e h, q0, q1; };                    // h: bytes 0..15 (d, dmin, the 12 scale bytes)
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int c) {
        const int j = c / 2;
        return R{a.q4(0), a.q4(16 + 32*j), a.q4(32 + 32*j)};
    }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return loadu(BPtr{b}, c); }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
        const int hs = 4 * (c % 2);
        const uint32_t scw[3] = {r.h.y, r.h.z, r.h.w};
        int sc, m; q4k_sm_reg(scw, c, sc, m);          // = q4k_scale_min(b + 4, c)
        const float d1 = h2f(r.h.x & 0xFFFF) * (float) sc, m1 = h2f(r.h.x >> 16) * (float) m;
        const uint32_t qa[8] = {r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w};
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t w = (qa[t] >> hs) & 0x0F0F0F0Fu;
            const h2v x0 = uh(mag_lo(w)) - cc, x1 = uh(mag_hi(w)) - cc;
            o[2*t] = hu(h2v{(_Float16) __builtin_fmaf((float) x0[0], d1, -m1), (_Float16) __builtin_fmaf((float) x0[1], d1, -m1)});
            o[2*t + 1] = hu(h2v{(_Float16) __builtin_fmaf((float) x1[0], d1, -m1), (_Float16) __builtin_fmaf((float) x1[1], d1, -m1)});
        }
    }
};
// IQ2_S: old = f16(+-(d * (sc + 0.5) / 4) * g), g in {8, 25, 43}: exact in f32 (11 + 5 + 6 bits). New: +-g exact in f16, mulh2 by the same
// scale: one rounding of the same product. LDS table: the grid (1024 x 8 values) as 4-bit codes (g >> 4 = 0, 1, 2; values 0..3 in
// the low nibbles, 4..7 in the high ones), 4 KB: with the 8 KB of the byte grid only 2 (not 3) workgroups fit in the LDS of a WGP.
template <> struct FDS<T_IQ2_S> {
    static constexpr bool ON = true;
    struct R { uint32_t g, sg, d, qh, sc; };
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int ib) { return R{a.q1(2 + 4*ib), a.q1(34 + 4*ib), a.q1(0), a.b1(66 + ib), a.b1(74 + ib)}; }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return loadu(BPtr{b}, c); }
    static __device__ __forceinline__ void deqr(const R & r, int, uint32_t * o, const uint4 * tab) {
        const float d = h2f(r.d & 0xFFFF) * 0.125f;
        const h2v cc = h2s(1024.f);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t w = ((const uint32_t *) tab)[((r.g >> (8*il)) & 0xFF) | (((r.qh >> (2*il)) & 3) << 8)];
            const uint32_t a = __builtin_amdgcn_perm(0u, 0x002B1908u, w & 0x03030303u), b = __builtin_amdgcn_perm(0u, 0x002B1908u, (w >> 4) & 0x03030303u);
            const uint32_t v[4] = {mag_lo(a), mag_hi(a), mag_lo(b), mag_hi(b)};
            const float db = d * (float)(2*((r.sc >> (4*(il/2))) & 0xF) + 1);
            const uint32_t s = r.sg >> (8*il);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t sm = (((s >> (2*j)) & 1) << 15) | (((s >> (2*j + 1)) & 1) << 31);
                o[4*il + j] = mulh2(uh(hu(uh(v[j]) - cc) ^ sm), db);
            }
        }
    }
};
template <> struct FDQ<T_IQ2_S> {
    static constexpr bool ON = true;
    static constexpr int LT = 256;
    static __device__ __forceinline__ void init(uint4 * tab, int tid) {
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { const uint2 g = ((const uint2 *) iq2s_grid)[4*tid + i]; w[i] = ((g.x >> 4) & 0x03030303u) | (g.y & 0x30303030u); }
        tab[tid] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    static __device__ __forceinline__ void deqh(const uint8_t * b, int ib, uint32_t * o, const uint4 * tab) { FDS<T_IQ2_S>::deqr(FDS<T_IQ2_S>::load(b, ib), ib, o, tab); }
};
// Q5_K: as Q4_K, with the fifth bit of each value from the 32 bytes at 16 (bit c of byte l)
template <> struct FDS<T_Q5_K> {
    static constexpr bool ON = true;
    struct R { u32x4e h, hb0, hb1, q0, q1; };
    template <class A> static __device__ __forceinline__ R loadu(const A & a, int c) {
        const int j = c / 2;
        return R{a.q4(0), a.q4(16), a.q4(32), a.q4(48 + 32*j), a.q4(64 + 32*j)};
    }
    static __device__ __forceinline__ R load(const uint8_t * b, int c) { return loadu(BPtr{b}, c); }
    static __device__ __forceinline__ void deqr(const R & r, int c, uint32_t * o, const uint4 *) {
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
template <> struct FDQ<T_Q5_K> {
    static constexpr bool ON = true; static constexpr int LT = 0;
    static __device__ __forceinline__ void init(uint4 *, int) {}
    static __device__ __forceinline__ void deqh(const uint8_t * b, int c, uint32_t * o, const uint4 * tab) { FDS<T_Q5_K>::deqr(FDS<T_Q5_K>::load(b, c), c, o, tab); }
};
// registers the compiler must treat as unknown (probe a: data loaded once, dequantised again every K step)
template <class V> static __device__ __forceinline__ void opaque(V & v) {
    static_assert(sizeof(V) % 4 == 0, "opaque: dword multiple");
    uint32_t w[sizeof(V) / 4];
    __builtin_memcpy(w, &v, sizeof(V));
#pragma unroll
    for (unsigned i = 0; i < sizeof(V) / 4; ++i) asm volatile("" : "+v"(w[i]));
    __builtin_memcpy(&v, w, sizeof(V));
}
// gemm_pl_impl: the FD GEMM of gemm_impl (same tile, roles, K steps, WMMA order and accumulation: bit-identical outputs) with
// PL (bit mask, GEMM pipelining switch):
//   1: software pipelining: the global loads of step k0 + GBK (FDS<T>::load, raw bytes, and the X tile) are issued after the
//      LDS store of step k0 and before its WMMA; their dequantisation and store follow the WMMA, so the load latency is
//      covered by the MMA phase (the wait for them comes after it)
//   4: fragment prefetch: the A / B fragments of sub-step kk + 16 are read from LDS before the WMMA of kk
// PR (timing probes, WRONG outputs, XTX_GEMM_PROBE; PL = 0): 1 (a) no global loads in the loop (the first step's bytes are
// dequantised again every step), 2 (b) no WMMA (fragments read and consumed by an empty asm), 3 (c) the fragments of kk = 0
// only, reused by all 32 WMMA, 4 (d) all fragments of two sub-steps read before their 16 WMMA, 5 (e) no barrier before
// the LDS store.
// YH (f16 output switch): plain epilogue stores f16 (Y is a _Float16 array, row stride ldy halves; values saturated to +-65504)
template <class T, int BM, bool SW, int PR, int PL, int WMV = 2, bool YH = false>
static __device__ __forceinline__ void gemm_pl_impl(const uint8_t * __restrict__ W, long long estride, int K,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows, float * __restrict__ Y, int ldy, int M,
        const int * __restrict__ tiles, const int * __restrict__ ntiles, _Float16 * __restrict__ Y16 = nullptr) {
    static_assert(FDS<T>::ON, "gemm_pl_impl: no split dequantisation for this type");
    // WMV: waves along M (2: 2 x 4 waves of BM/2 x 32 outputs; 4: 4 x 2 waves of BM/4 x 64, with BM = 256 the 64 x 64 wave
    // tile: 16 WMMA per 8 fragments instead of 8 per 6). Each output's K accumulation order is the same.
    constexpr int BN = 128, WNV = 8 / WMV, TM = BM / (16 * WMV), TN = WMV;
    static_assert(WMV == 2 || (WMV == 4 && PR == 0 && !(PL & 4)), "gemm_pl_impl: WMV 4: no probes, no PL 4");
    __shared__ __attribute__((aligned(16))) _Float16 Ws[BN * GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * GLDK];
    constexpr int LT = FDQ<T>::LT;
    __shared__ uint4 Tl[LT > 0 ? LT : 1];
    int e = 0, r0, nr;
    if (tiles) {
        if ((int) blockIdx.x >= ntiles[0]) return;
        e = tiles[3 * blockIdx.x]; r0 = tiles[3 * blockIdx.x + 1]; nr = tiles[3 * blockIdx.x + 2];
    } else {
        r0 = blockIdx.x * BM; nr = min(BM, M - r0);
    }
    const int n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    if constexpr (LT > 0) { FDQ<T>::init(Tl, tid); __syncthreads(); }
    const long long rowbytes = (long long)(K / T::QK) * T::BYTES;
    constexpr int GPB = T::QK / 32;
    // PL & 2: conflict-free LDS stores. W: a 16-lane pass stores 16 consecutive rows at the same column (dword offsets
    // 36 r + c, r = 0..15: 16 distinct multiples of 4 mod 64); X: lanes 0..7 / 8..15 of a pass store rows q, q + 8
    // (36 * 8 = 32 mod 64: the two 32-dword rows fill the 64 banks). Same LDS contents, only the thread roles change.
    // PL & 8 (needs 2): buffer loads (BBuf): wave-uniform base and K offset in SGPRs + a 32-bit per-lane byte offset, no
    // 64-bit VALU address adds per load. Needs the weight matrix of one expert and X under 4 GiB.
    constexpr bool CF = (PL & 2) != 0, SA = (PL & 8) != 0;
    static_assert(!SA || CF, "gemm_pl_impl: PL bit 8 needs bit 2");
    const int wr = CF ? (tid & 127) : (tid >> 1);
    const int wg = CF ? __builtin_amdgcn_readfirstlane(tid >> 7) : (tid & 1);   // CF: the same in a wave
    const uint8_t * wrow = SW
        ? W + (long long) e * estride + (long long)(((wr >> 4) & 1) * (int)(gridDim.y * 64) + (int) blockIdx.y * 64 + (wr >> 5) * 16 + (wr & 15)) * rowbytes
        : W + (long long) e * estride + (long long)(n0 + wr) * rowbytes;
    const uint8_t * wbase = W + (long long) e * estride;                     // SA
    const uint32_t woff = (uint32_t)(wrow - wbase);
    constexpr int XV = BM * 8 / 256;
    // rows past the tile load (and store) row 0 of the tile: no select after the load, so its wait can come late. Row t of
    // the WMMA output depends on row t of the X tile only, and rows t >= nr are not written: the outputs are the same.
    const _Float16 * xp[XV];
    uint32_t xb[XV];                      // SA: byte offset of xp[v] from X
    int xo[XV];
    const int r1 = xrows ? xrows[r0] : r0;
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int q = tid >> 4;
        const int idx = tid * XV + v;
        const int r = CF ? (q & 7) + 8 * ((tid >> 3) & 1) + 16 * (q >> 3) + 32 * v : idx >> 3, c = CF ? (tid & 7) : (idx & 7);
        xo[v] = r * GLDK + c * 8;
        xp[v] = X + (long long)(r < nr ? (xrows ? xrows[r0 + r] : r0 + r) : r1) * ldx + c * 8;
        xb[v] = (uint32_t)((const uint8_t *) xp[v] - (const uint8_t *) X);
    }
    const int wm = wave / WNV, wn = wave % WNV;
    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    typename FDS<T>::R raw;
    u32x4e xv[XV];
    auto load = [&](const int k0) __attribute__((always_inline)) {
        const int kg = k0 / 32 + wg;
        if constexpr (SA) {
            raw = FDS<T>::loadu(BBuf{brsrc(wbase), (kg / GPB) * T::BYTES, woff}, kg % GPB);
            const __amdgpu_buffer_rsrc_t xr = brsrc(X);
#pragma unroll
            for (int v = 0; v < XV; ++v) xv[v] = __builtin_amdgcn_raw_buffer_load_b128(xr, xb[v], 2 * k0, 0);
        } else {
            raw = FDS<T>::load(wrow + (kg / GPB) * T::BYTES, kg % GPB);
#pragma unroll
            for (int v = 0; v < XV; ++v) xv[v] = *(const u32x4e *)(xp[v] + k0);
        }
    };
    auto deq_store = [&](const int k0) __attribute__((always_inline)) {
        uint32_t o[16];
        FDS<T>::deqr(raw, (k0 / 32 + wg) % GPB, o, Tl);
        if constexpr (PR != 5) __syncthreads();
        uint4 * dst = (uint4 *)(Ws + wr * GLDK + wg * 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = make_uint4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
#pragma unroll
        for (int v = 0; v < XV; ++v) *(u32x4e *)(Xs + xo[v]) = xv[v];
        __syncthreads();
    };
    auto frag_b = [&](int j, int kk) __attribute__((always_inline)) { return *(const h16x16 *)(Ws + (wn * 16 * TN + j * 16 + (lane & 15)) * GLDK + kk); };
    auto frag_a = [&](int i, int kk) __attribute__((always_inline)) { return *(const h16x16 *)(Xs + (wm * TM * 16 + i * 16 + (lane & 15)) * GLDK + kk); };
    auto ok = [&](int i) __attribute__((always_inline)) { return (wm * TM + i) * 16 < nr; };
    auto mma = [&]() __attribute__((always_inline)) {
        if constexpr (PR == 3) {             // probe c: fragments of kk = 0 only
            h16x16 a[TM], b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = frag_b(j, 0);
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = frag_a(i, 0);
#pragma unroll
            for (int kk = 0; kk < GBK; kk += 16)
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (!ok(i)) break;
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[i][j] = wmma(a[i], b[j], acc[i][j]);
                }
        } else if constexpr (PR == 4) {      // probe d: all fragments of two sub-steps, then their WMMA
#pragma unroll
            for (int k2 = 0; k2 < GBK; k2 += 32) {
                h16x16 a[2][TM], b[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) b[h][j] = frag_b(j, k2 + 16 * h);
#pragma unroll
                    for (int i = 0; i < TM; ++i) if (ok(i)) a[h][i] = frag_a(i, k2 + 16 * h);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        if (!ok(i)) break;
#pragma unroll
                        for (int j = 0; j < 2; ++j) acc[i][j] = wmma(a[h][i], b[h][j], acc[i][j]);
                    }
            }
        } else if constexpr (PL & 4) {       // fragment prefetch (ping-pong buffers, unrolled): same WMMA order as below
            h16x16 a[2][TM], b[2][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[0][j] = frag_b(j, 0);
#pragma unroll
            for (int i = 0; i < TM; ++i) if (ok(i)) a[0][i] = frag_a(i, 0);
#pragma unroll
            for (int kk = 0; kk < GBK; kk += 16) {
                const int c = (kk / 16) & 1;
                if (kk + 16 < GBK) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) b[c ^ 1][j] = frag_b(j, kk + 16);
#pragma unroll
                    for (int i = 0; i < TM; ++i) if (ok(i)) a[c ^ 1][i] = frag_a(i, kk + 16);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (!ok(i)) break;
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[i][j] = wmma(a[c][i], b[c][j], acc[i][j]);
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < GBK; kk += 16) {
                h16x16 a[TM], b[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) b[j] = frag_b(j, kk);
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (!ok(i)) break;
                    a[i] = frag_a(i, kk);
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if constexpr (PR == 2) asm volatile("" :: "v"(a[i]), "v"(b[j]));   // probe b: no WMMA
                        else acc[i][j] = wmma(a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
    };
    if constexpr (PR == 1) {                 // probe a: one load, the same bytes dequantised every step
        load(0);
        for (int k0 = 0; k0 < K; k0 += GBK) {
            opaque(raw);
#pragma unroll
            for (int v = 0; v < XV; ++v) opaque(xv[v]);
            deq_store(k0);
            mma();
        }
    } else if constexpr (PL & 1) {
        load(0);
        for (int k0 = 0; k0 < K; k0 += GBK) {
            deq_store(k0);                   // waits for the loads issued before the previous step's WMMA
            if (k0 + GBK < K) load(k0 + GBK);
            mma();
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += GBK) {
            load(k0);
            deq_store(k0);
            mma();
        }
    }
    if constexpr (SW) {
        (void) Y;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; j += 2)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                const int d = (int) blockIdx.y * 64 + wn * 8 * TN + j * 8 + (lane & 15);   // the outputs of a wave: 16 gate, 16 up, ...
                if (t < nr) {
                    const float g = acc[i][j][v], u = acc[i][j + 1][v];
                    Y16[(long long)(r0 + t) * ldy + d] = (_Float16)(silu(g) * u);
                }
            }
    } else {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                    const int n = n0 + wn * 16 * TN + j * 16 + (lane & 15);
                    if constexpr (YH) { if (t < nr) ((_Float16 *) Y)[(long long)(r0 + t) * ldy + n] = (_Float16) __builtin_amdgcn_fmed3f(acc[i][j][v], -65504.f, 65504.f); }
                    else if (t < nr) Y[(long long)(r0 + t) * ldy + n] = acc[i][j][v];
                }
    }
}
// Narrow N tile: the last ntv <= 16 weight rows (from row n0) for 128 X rows per workgroup, one wave per 16 X rows. No LDS: the A
// fragments come from global memory and the B fragment is the ntv rows, dequantised as in gemm_pl_impl (lanes past ntv repeat the
// last row and are not written). Each output gets the same WMMA chain as in the 128-row tile: bit-identical.
// K % 128 == 0; types without a lookup table (FDQ<T>::LT == 0).
template <class T>
static __device__ __forceinline__ void gemm_tail_impl(const uint8_t * __restrict__ W, int K, const _Float16 * __restrict__ X, int ldx,
        float * __restrict__ Y, int ldy, int M, int n0, int ntv) {
    static_assert(FDQ<T>::LT == 0, "gemm_tail_impl: type with a lookup table");
    constexpr int GPB = T::QK / 32, D = 4;             // D: groups of 32 K in flight
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * 128 + (threadIdx.x >> 5) * 16;
    if (r0 >= M) return;
    const int l = lane & 15, rr = r0 + l < M ? r0 + l : r0;
    const _Float16 * xr = X + (long long) rr * ldx;
    const uint8_t * wl = W + (long long)(n0 + min(l, ntv - 1)) * ((long long)(K / T::QK) * T::BYTES);
    typename FDS<T>::R raw[D];
    h16x16 xa[D][2];
    f32x8 acc = {};
    auto ld = [&](int sl, int g) __attribute__((always_inline)) {
        raw[sl] = FDS<T>::load(wl + (g / GPB) * T::BYTES, g % GPB);
        xa[sl][0] = *(const h16x16 *)(xr + g * 32);
        xa[sl][1] = *(const h16x16 *)(xr + g * 32 + 16);
    };
    auto use = [&](int sl, int g) __attribute__((always_inline)) {
        uint32_t o[16];
        FDS<T>::deqr(raw[sl], g % GPB, o, nullptr);
        h16x16 b[2];
        __builtin_memcpy(b, o, 64);
        acc = wmma(xa[sl][0], b[0], acc);
        acc = wmma(xa[sl][1], b[1], acc);
    };
    const int NG = K / 32;
#pragma unroll
    for (int sl = 0; sl < D; ++sl) ld(sl, sl);
    for (int g = 0; g < NG - D; g += D) {
#pragma unroll
        for (int sl = 0; sl < D; ++sl) { use(sl, g + sl); ld(sl, g + sl + D); }
    }
#pragma unroll
    for (int sl = 0; sl < D; ++sl) use(sl, NG - D + sl);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const int r = r0 + 2 * v + (lane >> 4);
        if (r < M && l < ntv) Y[(long long) r * ldy + n0 + l] = acc[v];
    }
}
#define GEMM_PL_ARGS const uint8_t * W, long long es, int K, const _Float16 * X, int ldx, const int * xr
#define GEMM_PL_KERNELS(name, T, P) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_fd_pl##P(GEMM_PL_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 64, false, 0, P>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_fd_pl##P(GEMM_PL_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 128, false, 0, P>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_sw_fd_pl##P(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 64, true, 0, P>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_sw_fd_pl##P(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 128, true, 0, P>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); }
#define GEMM_PROBE_KERNEL(name, T, X_, PRV) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_fd_x##X_(GEMM_PL_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 128, false, PRV, 0>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); }
#define GEMM_PL_ALL(name, T) GEMM_PL_KERNELS(name, T, 0) GEMM_PL_KERNELS(name, T, 1) GEMM_PL_KERNELS(name, T, 4) GEMM_PL_KERNELS(name, T, 5) \
    GEMM_PL_KERNELS(name, T, 3) GEMM_PL_KERNELS(name, T, 11) \
    GEMM_PROBE_KERNEL(name, T, a, 1) GEMM_PROBE_KERNEL(name, T, b, 2) GEMM_PROBE_KERNEL(name, T, c, 3) GEMM_PROBE_KERNEL(name, T, d, 4) \
    GEMM_PROBE_KERNEL(name, T, e, 5)
#define GEMM_PL_W4(name, T, P) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m256_fd_pl##P(GEMM_PL_ARGS, float * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 256, false, 0, P, 4>(W, es, K, X, ldx, xr, Y, ldy, M, tl, nt); }
#define GEMM_PL_W4_SW(name, T, P) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m256_sw_fd_pl##P(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 256, true, 0, P, 4>(W, es, K, X, ldx, xr, nullptr, ldy, M, tl, nt, Y); }
#define GEMM_PL_W4_ALL(name, T) GEMM_PL_W4(name, T, 1) GEMM_PL_W4(name, T, 3) GEMM_PL_W4(name, T, 11) GEMM_PL_W4_SW(name, T, 1)
#define XTX_FOR_PL_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K) \
    X(iq2_s, T_IQ2_S) X(q5_k, T_Q5_K)
// f16 output switch: the default (PL 1) GEMMs with an f16 output (Y f16 [rows][ldy]); same WMMA chains, the f32 result rounded once
#define GEMM_PL_H(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_fd_pl1_h(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 64, false, 0, 1, 2, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_fd_pl1_h(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 128, false, 0, 1, 2, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt); }
// ---------------------------------------------------------------- f32 GEMM for F32/BF16 weights (router, ssm_alpha/beta)
// Y[r][n] = sum_k X[r][k] W[n][k], X f32. Tile 64 rows x 64 n, 256 threads with 4x4 outputs each. K % 32 == 0.
template <class T>
static __device__ __forceinline__ void gemmf_impl(const uint8_t * __restrict__ W, int K, int N, const float * __restrict__ X,
        int ldx, float * __restrict__ Y, int ldy, int M) {
    // the next K step (32) is read from global memory into registers while the current one is computed; LDS rows padded to 68 floats so that
    // the 4 consecutive rows / outputs of a thread are one 16-byte read; every output still sums k = 0..K-1 in ascending order (same bits)
    __shared__ __attribute__((aligned(16))) float Xs[32][68];
    __shared__ __attribute__((aligned(16))) float Wsm[32][68];
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int r0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    const long long rowbytes = (long long)(K / T::QK) * T::BYTES;
    const int lr = tid & 63, kc = (tid >> 6) * 8;                 // X loader: row lr, 8 k values from kc
    const bool xok = r0 + lr < M, wok = tid < 64 && n0 + tid < N;
    float xr[8]; float wo[32] = {};
    auto fetch = [&](int k0) {
        const float * xp = X + (long long)(r0 + lr) * ldx + k0 + kc;
        const float4 a = xok ? *(const float4 *) xp : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 b = xok ? *(const float4 *)(xp + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        xr[0] = a.x; xr[1] = a.y; xr[2] = a.z; xr[3] = a.w; xr[4] = b.x; xr[5] = b.y; xr[6] = b.z; xr[7] = b.w;
        if (tid < 64) {
            if (wok) T::deq(W + (long long)(n0 + tid) * rowbytes + (k0 / 32) * T::BYTES, 0, wo);
#pragma unroll
            for (int i = 0; i < 32; ++i) wo[i] = wok ? wo[i] : 0.f;
        }
    };
    float acc[4][4] = {};
    fetch(0);
    for (int k0 = 0; k0 < K; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) Xs[kc + i][lr] = xr[i];
        if (tid < 64) {
#pragma unroll
            for (int i = 0; i < 32; ++i) Wsm[i][tid] = wo[i];
        }
        __syncthreads();
        if (k0 + 32 < K) fetch(k0 + 32);
#pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float4 a = *(const float4 *) &Xs[k][ty * 4];
            const float4 b = *(const float4 *) &Wsm[k][tx * 4];
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int n = n0 + tx * 4 + j; if (n < N) Y[(long long) r * ldy + n] = acc[i][j]; }
    }
}
// OPT-09: bf16 WMMA GEMM for the f32-activation projections (router and other small f32-activation projections). The weights are bf16 (or f32 holding
// exactly bf16 values: the high half is taken), so W enters v_wmma_f32_16x16x16_bf16 without rounding. The f32 activation is
// X = Xh + Xl (two bf16 terms, ~16 mantissa bits) with split = 2, or Xh alone with split = 1. Tile 64 tokens x 64 outputs,
// 4 waves of 16 tokens x 64 outputs, K step 64. K must be a multiple of 64.
typedef short s16x16 __attribute__((ext_vector_type(16)));
static __device__ __forceinline__ unsigned short f2bf(float f) { unsigned u = __float_as_uint(f); u += 0x7fffu + ((u >> 16) & 1u); return (unsigned short) (u >> 16); }
static __device__ __forceinline__ float bf2f(unsigned short b) { return __uint_as_float((unsigned) b << 16); }
#define WLDK 72
template <bool WF32>
static __device__ __forceinline__ void gemmw_impl(const uint8_t * __restrict__ W, int K, int N, const float * __restrict__ X, int ldx,
        float * __restrict__ Y, int ldy, int M, int split) {
    __shared__ __attribute__((aligned(16))) unsigned short Ws[64 * WLDK];
    __shared__ __attribute__((aligned(16))) unsigned short Xh[64 * WLDK];
    __shared__ __attribute__((aligned(16))) unsigned short Xl[64 * WLDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int r0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
    const int lr = tid >> 1, c0 = (tid & 1) * 32;                  // loader: tile row, first of 32 k values
    const bool xok = r0 + lr < M, wok = n0 + lr < N;
    const float * xp = X + (long long) (r0 + lr) * ldx + c0;
    const uint8_t * wp = W + (long long) (n0 + lr) * K * (WF32 ? 4 : 2) + c0 * (WF32 ? 4 : 2);
    f32x8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = f32x8{};
    for (int k0 = 0; k0 < K; k0 += 64) {
        uint2 xh[8], xl[8];
        uint4 wv[4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 v = xok ? *(const float4 *) (xp + k0 + 4 * j) : make_float4(0.f, 0.f, 0.f, 0.f);
            unsigned short h0 = f2bf(v.x), h1 = f2bf(v.y), h2 = f2bf(v.z), h3 = f2bf(v.w);
            xh[j] = make_uint2((unsigned) h0 | ((unsigned) h1 << 16), (unsigned) h2 | ((unsigned) h3 << 16));
            unsigned short l0 = f2bf(v.x - bf2f(h0)), l1 = f2bf(v.y - bf2f(h1)), l2 = f2bf(v.z - bf2f(h2)), l3 = f2bf(v.w - bf2f(h3));
            xl[j] = make_uint2((unsigned) l0 | ((unsigned) l1 << 16), (unsigned) l2 | ((unsigned) l3 << 16));
        }
        if constexpr (WF32) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
                if (wok) { a = *(const uint4 *) (wp + k0 * 4 + 32 * j); b = *(const uint4 *) (wp + k0 * 4 + 32 * j + 16); }
                wv[j] = make_uint4((a.x >> 16) | (a.y & 0xffff0000u), (a.z >> 16) | (a.w & 0xffff0000u),
                                   (b.x >> 16) | (b.y & 0xffff0000u), (b.z >> 16) | (b.w & 0xffff0000u));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = wok ? *(const uint4 *) (wp + k0 * 2 + 16 * j) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) { *(uint2 *) (Xh + lr * WLDK + c0 + 4 * j) = xh[j]; *(uint2 *) (Xl + lr * WLDK + c0 + 4 * j) = xl[j]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) *(uint4 *) (Ws + lr * WLDK + c0 + 8 * j) = wv[j];
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const s16x16 ah = *(const s16x16 *) (Xh + (wave * 16 + (lane & 15)) * WLDK + kk);
            s16x16 al = ah;
            if (split == 2) al = *(const s16x16 *) (Xl + (wave * 16 + (lane & 15)) * WLDK + kk);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const s16x16 b = *(const s16x16 *) (Ws + (j * 16 + (lane & 15)) * WLDK + kk);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, b, acc[j]);
                if (split == 2) acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, b, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = r0 + wave * 16 + 2 * v + (lane >> 4), n = n0 + j * 16 + (lane & 15);
            if (t < M && n < N) Y[(long long) t * ldy + n] = acc[j][v];
        }
}
// ==================================================================== int8 WMMA path for the Q8_0 GEMMs (int8 switch, opt-in, NOT bit-identical)
// Y[r][n] = sum_b (dw[n][b] * dx[r][b]) * sum_{k in block b} qw[n][k] * qx[r][k]: Q8_0 weights as stored (int8 q, f16 scale d per 32),
// activations quantised per (row, 32-block) by q8x_quant (Q8_1-like: dx = amax / 127, qx = round(x / dx) in [-127, 127], dx f32).
// The 32 multiplications of one block are summed exactly in i32 by two v_wmma_i32_16x16x16_iu8 (|sum| <= 32 * 127 * 128 < 2^20, so the
// conversion to f32 is exact); the block result is added to the f32 accumulator with one fma(f32(i), dw * dx, acc), blocks in K order.
// Numerics vs the f16 path: the f16 path rounds x to f16 (relative error <= 2^-11) and runs the f16 WMMA (f32 accumulation); this
// path replaces that by the int8 rounding of x (absolute error <= dx / 2 = amax_block / 254 per element). Tile, wave layout, K
// steps (GBK 64 = two blocks) and software pipelining (loads of step k + 64 issued before the WMMA of step k) as gemm_pl_impl PL 1.
typedef int i32x4v __attribute__((ext_vector_type(4)));
typedef int i32x2v __attribute__((ext_vector_type(2)));
typedef int i32x8v __attribute__((ext_vector_type(8)));
static __device__ __forceinline__ i32x8v wmma_i8(const i32x4v & a, const i32x4v & b, const i32x8v & c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#define I8LD 80      // LDS row stride (bytes) of the int8 tiles: 64 K bytes + 16
template <int BM, bool SW>
static __device__ __forceinline__ void gemm_i8_impl(const uint8_t * __restrict__ W, int K, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, float * __restrict__ Y, int ldy, int M, _Float16 * __restrict__ Y16) {
    constexpr int BN = 128, TM = BM / 32, TN = 2, XV = BM / 64;
    __shared__ __attribute__((aligned(16))) int8_t Wsq[BN * I8LD];
    __shared__ __attribute__((aligned(16))) int8_t Xsq[BM * I8LD];
    __shared__ __attribute__((aligned(16))) float Wsd[BN * 2];
    __shared__ __attribute__((aligned(16))) float Xsd[BM * 2];
    const int r0 = blockIdx.x * BM, nr = min(BM, M - r0);
    const int n0 = blockIdx.y * BN;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const long long rowbytes = (long long)(K / 32) * 34;
    const int wr = tid >> 1, wg = tid & 1;               // weight row of the tile, 32-block within GBK
    const uint8_t * wrow = SW
        ? W + (long long)(((wr >> 4) & 1) * (int)(gridDim.y * 64) + (int) blockIdx.y * 64 + (wr >> 5) * 16 + (wr & 15)) * rowbytes
        : W + (long long)(n0 + wr) * rowbytes;
    const int8_t * xp[XV];
    int xo[XV];
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int idx = tid * XV + v, r = idx >> 2, c = idx & 3;
        xo[v] = r * I8LD + c * 16;
        xp[v] = Xq + (long long)(r < nr ? r0 + r : r0) * K + c * 16;
    }
    const bool sdo = tid < BM;
    const float * xdp = Xd + (long long)(tid < nr ? r0 + tid : r0) * (K / 32);
    const int wm = wave >> 2, wn = wave & 3;
    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};
    u32x4e q0, q1, xv[XV]; uint32_t dw; float2 xs = make_float2(0.f, 0.f);
    auto load = [&](const int k0) __attribute__((always_inline)) {
        const uint8_t * b = wrow + (long long)(k0 / 32 + wg) * 34;
        q0 = WLD(u32x4e, b + 2); q1 = WLD(u32x4e, b + 18); dw = ld32(b);
#pragma unroll
        for (int v = 0; v < XV; ++v) xv[v] = *(const u32x4e *)(xp[v] + k0);
        if (sdo) xs = *(const float2 *)(xdp + k0 / 32);
    };
    auto store = [&]() __attribute__((always_inline)) {
        __syncthreads();
        *(u32x4e *)(Wsq + wr * I8LD + wg * 32) = q0;
        *(u32x4e *)(Wsq + wr * I8LD + wg * 32 + 16) = q1;
        Wsd[wg * BN + wr] = (float) __builtin_bit_cast(_Float16, (uint16_t)(dw & 0xFFFF));
#pragma unroll
        for (int v = 0; v < XV; ++v) *(u32x4e *)(Xsq + xo[v]) = xv[v];
        if (sdo) { Xsd[tid] = xs.x; Xsd[BM + tid] = xs.y; }
        __syncthreads();
    };
    // block b outer (both blocks of a K step use their own scales; per output the blocks are still added in K order)
    auto mma = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            i32x4v bf[TN][2];
            float sw[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int s = wn * 32 + j * 16 + (lane & 15);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) bf[j][hh] = *(const i32x4v *)(Wsq + s * I8LD + b * 32 + hh * 16);
                sw[j] = Wsd[b * BN + s];
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if ((wm * TM + i) * 16 >= nr) break;
                const int ra = wm * TM * 16 + i * 16;
                i32x4v af[2];
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) af[hh] = *(const i32x4v *)(Xsq + (ra + (lane & 15)) * I8LD + b * 32 + hh * 16);
                float sx[8];
#pragma unroll
                for (int v = 0; v < 8; ++v) sx[v] = Xsd[b * BM + ra + 2 * v + (lane >> 4)];
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    i32x8v t = wmma_i8(af[0], bf[j][0], i32x8v{});
                    t = wmma_i8(af[1], bf[j][1], t);
#pragma unroll
                    for (int v = 0; v < 8; ++v) acc[i][j][v] = __builtin_fmaf((float) t[v], sx[v] * sw[j], acc[i][j][v]);
                }
            }
        }
    };
    load(0);
    for (int k0 = 0; k0 < K; k0 += GBK) {
        store();
        if (k0 + GBK < K) load(k0 + GBK);
        mma();
    }
    if constexpr (SW) {
        (void) Y;
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                const int d = (int) blockIdx.y * 64 + wn * 16 + (lane & 15);
                if (t < nr) {
                    const float g = acc[i][0][v], u = acc[i][1][v];
                    Y16[(long long)(r0 + t) * ldy + d] = (_Float16)(silu(g) * u);
                }
            }
    } else {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int t = wm * TM * 16 + i * 16 + 2 * v + (lane >> 4);
                    const int n = n0 + wn * 32 + j * 16 + (lane & 15);
                    if (t < nr) Y[(long long)(r0 + t) * ldy + n] = acc[i][j][v];
                }
    }
}
