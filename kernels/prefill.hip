// Batched (prefill) kernels for Qwen3.6 (qwen35moe) on gfx1100, plus the flash-attention kernel shared by prefill and
// decode. Matrix products use RDNA3 WMMA (v_wmma_f32_16x16x16_f16, wave32): f16 inputs, f32 accumulation.
//
// WMMA fragment layout (wave32, verified by `xtx wmma-test`): for D = A(16x16) * B(16x16) + C
//   A: lane l holds row (l % 16), 16 consecutive K values; B: lane l holds column (l % 16), 16 consecutive K values;
//   lanes 16..31 hold the same data as lanes 0..15. D/C: element v (0..7) of lane l is D[2v + l/16][l % 16].
//
// Semantics follow llama.cpp src/models/qwen35moe.cpp + delta-net-base.cpp (MIT, (c) the ggml authors) like the
// decode kernels in model.hip; the Gated DeltaNet prefill is the exact sequential recurrence of the decode step
// (not llama.cpp's chunked form), parallel over heads and state rows.
#include "qtypes.h"

typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 h16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f32x8 wmma(const h16x16 & a, const h16x16 & b, const f32x8 & c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
// lane <-> lane ^ O exchange without LDS (Opt 2, as kernels/model.hip): DPP row_xmask for O < 16, v_permlanex16 for
// O = 16; exactly the values of __shfl_xor(v, O, 32) (ds_bpermute), so every result is bit-identical
template <int O> static __device__ __forceinline__ int xshf(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(v, v, 0x160 + O, 0xf, 0xf, false);
}
template <int O> static __device__ __forceinline__ float xshf(float v) { return __int_as_float(xshf<O>(__float_as_int(v))); }
static __device__ __forceinline__ float lane0(float v) { return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v))); }
static __device__ __forceinline__ float warp_sum(float v) {
    v += xshf<16>(v); v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
    return v;
}
template <int O> static __device__ __forceinline__ void amax_xor(float & v, int & idx) {
    const float v2 = xshf<O>(v); const int i2 = xshf<O>(idx);
    const bool take = (v2 > v) | ((v2 == v) & (i2 < idx));
    v = take ? v2 : v; idx = take ? i2 : idx;
}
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
static __device__ __forceinline__ void wave_quant(float v, int8_t * q, float * d, int i) {
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
}

// ---------------------------------------------------------------- WMMA layout self-test: D = A * B, A/B row-major 16x16
extern "C" __global__ void __launch_bounds__(32) wmma_test(const _Float16 * A, const _Float16 * B, float * D) {
    const int l = threadIdx.x;
    h16x16 a, b;
    for (int k = 0; k < 16; ++k) { a[k] = A[(l % 16) * 16 + k]; b[k] = B[k * 16 + (l % 16)]; }
    f32x8 c = {};
    c = wmma(a, b, c);
    for (int v = 0; v < 8; ++v) D[(2 * v + l / 16) * 16 + (l % 16)] = c[v];
}

// ---------------------------------------------------------------- fast weight dequantisation for the GEMM (FD kernels)
// FDQ<T>::deqh(b, c, o, tab) writes the 32 weights of T::deq(b, c, .) as 16 packed f16 pairs, bit-identical to the old
// path's (_Float16) of T::deq's f32 values for every block (argument per type below; `xtx deq-check` compares both on
// the GPU). Building blocks:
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
// exact in f16 (odd part <= 31 * 31 < 2048, value in [1, 480.5]), then one v_pk_mul_f16 by d = the same exact multiplication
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
// exactness check of FDQ against T::deq on the GPU (`xtx deq-check`): thread = one 32-weight group c of block g / GPB;
// res[0] += mismatching f16 values (bitwise); the first mismatch: res[1] = 1, res[2] = group, res[3] = pair, res[4] = old
// pair bits, res[5] = new pair bits.
template <class T>
static __device__ __forceinline__ void deq_check_impl(const uint8_t * __restrict__ B, int ngroups, unsigned * __restrict__ res) {
    __shared__ uint4 Tl[FDQ<T>::LT > 0 ? FDQ<T>::LT : 1];
    if constexpr (FDQ<T>::LT > 0) { FDQ<T>::init(Tl, threadIdx.x); __syncthreads(); }
    const int g = blockIdx.x * 256 + threadIdx.x;
    if (g >= ngroups) return;
    constexpr int GPB = T::QK / 32;
    const uint8_t * b = B + (long long)(g / GPB) * T::BYTES;
    float o[32]; uint32_t h[16];
    T::deq(b, g % GPB, o);
    FDQ<T>::deqh(b, g % GPB, h, Tl);
    int bad = 0, first = -1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t ov = hu(h2v{(_Float16) o[2 * i], (_Float16) o[2 * i + 1]});
        const int n = ((ov ^ h[i]) & 0xFFFF ? 1 : 0) + ((ov ^ h[i]) >> 16 ? 1 : 0);
        if (n && first < 0) first = i;
        bad += n;
    }
    if (bad) {
        atomicAdd(res, (unsigned) bad);
        if (atomicCAS(res + 1, 0u, 1u) == 0u) {
            const uint32_t ov = hu(h2v{(_Float16) o[2 * first], (_Float16) o[2 * first + 1]});
            res[2] = g; res[3] = first; res[4] = ov; res[5] = h[first];
        }
    }
}

// ---------------------------------------------------------------- quantised-weight GEMM: Y[r][n] = sum_k X[r][k] W[n][k]
// W: GGML blocks (rows of K), dequantised per 32-element group into LDS as f16 (T::deq, bit-exact vs gguf-py, then
// rounded to f16). X: f16 activations, row r of the tile = X[xrows ? xrows[r0+i] : r0+i]. Y: f32 rows r0+i.
// Tiles: dense (tiles == null): blockIdx.x * BM .. ; grouped MoE: tiles[3b..3b+2] = (expert, first row, rows), only
// blockIdx.x < ntiles[0] work. Weight rows n0 = blockIdx.y * 128. 256 threads = 8 waves as 2 (M) x 4 (N), each wave
// BM/2 x 32 outputs. N must be a multiple of 128, K of 64.
#define GBK 64
#define GLDK (GBK + 8)
// SW (XTX_Q4_SWIGLU_EPI): W = [gate rows 0..H-1 | up rows H..2H-1] (H = gridDim.y * 64); the tile of blockIdx.y holds gate rows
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
XTX_FOR_TYPES(GEMM_KERNELS)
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
XTX_FOR_TYPES(GEMM_SW_KERNELS)
// the same kernels with the fast dequantisation (FD, FDQ above): gemm_<type>_m{64,128}[p][_sw]_fd, chosen at run time by
// XTX_Q4_DEQ_FAST (src/prefill.rs); outputs bit-identical to the kernels without _fd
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
#define XTX_FOR_FD_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K)
XTX_FOR_FD_TYPES(GEMM_FD_KERNELS)
#define DEQ_CHECK_KERNEL(name, T) \
    extern "C" __global__ void __launch_bounds__(256) deq_check_##name(const uint8_t * B, int ngroups, unsigned * res) { \
        deq_check_impl<T>(B, ngroups, res); }
XTX_FOR_FD_TYPES(DEQ_CHECK_KERNEL)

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
// PL (bit mask, XTX_Q4_GEMM_PIPE):
//   1: software pipelining: the global loads of step k0 + GBK (FDS<T>::load, raw bytes, and the X tile) are issued after the
//      LDS store of step k0 and before its WMMA; their dequantisation and store follow the WMMA, so the load latency is
//      covered by the MMA phase (the wait for them comes after it)
//   4: fragment prefetch: the A / B fragments of sub-step kk + 16 are read from LDS before the WMMA of kk
// PR (timing probes, WRONG outputs, XTX_GEMM_PROBE; PL = 0): 1 (a) no global loads in the loop (the first step's bytes are
// dequantised again every step), 2 (b) no WMMA (fragments read and consumed by an empty asm), 3 (c) the fragments of kk = 0
// only, reused by all 32 WMMA, 4 (d) all fragments of two sub-steps read before their 16 WMMA, 5 (e) no barrier before
// the LDS store.
// YH (XTX_Q4_F16EPI): plain epilogue stores f16 (Y is a _Float16 array, row stride ldy halves; values saturated to +-65504)
template <class T, int BM, bool SW, int PR, int PL, int WMV = 2, bool YH = false>
static __device__ __forceinline__ void gemm_pl_impl(const uint8_t * __restrict__ W, long long estride, int K,
        const _Float16 * __restrict__ X, int ldx, const int * __restrict__ xrows, float * __restrict__ Y, int ldy, int M,
        const int * __restrict__ tiles, const int * __restrict__ ntiles, _Float16 * __restrict__ Y16 = nullptr) {
    static_assert(FDS<T>::ON, "gemm_pl_impl: no split dequantisation for this type");
    // WMV: waves along M (2: 2 x 4 waves of BM/2 x 32 outputs; 4: 4 x 2 waves of BM/4 x 64, with BM = 256 the 64 x 64 wave
    // tile: 16 WMMA per 8 fragments instead of 8 per 6). Each output's K accumulation order is the same.
    constexpr int BN = 128, WNV = 8 / WMV, TM = BM / (16 * WMV), TN = WMV;
    static_assert(WMV == 2 || (WMV == 4 && !SW && PR == 0 && !(PL & 4)), "gemm_pl_impl: WMV 4 only plain, no probes, no PL 4");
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
                    const int n = n0 + wn * 16 * TN + j * 16 + (lane & 15);
                    if constexpr (YH) { if (t < nr) ((_Float16 *) Y)[(long long)(r0 + t) * ldy + n] = (_Float16) __builtin_amdgcn_fmed3f(acc[i][j][v], -65504.f, 65504.f); }
                    else if (t < nr) Y[(long long)(r0 + t) * ldy + n] = acc[i][j][v];
                }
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
#define GEMM_PL_W4_ALL(name, T) GEMM_PL_W4(name, T, 1) GEMM_PL_W4(name, T, 3) GEMM_PL_W4(name, T, 11)
#define XTX_FOR_PL_TYPES(X) X(q8_0, T_Q8_0) X(q6_k, T_Q6_K) X(iq3_xxs, T_IQ3_XXS) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) X(q4_k, T_Q4_K)
XTX_FOR_PL_TYPES(GEMM_PL_ALL)
// XTX_Q4_F16EPI: the default (PL 1) GEMMs with an f16 output (Y f16 [rows][ldy]); same WMMA chains, the f32 result rounded once
#define GEMM_PL_H(name, T) \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m64_fd_pl1_h(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 64, false, 0, 1, 2, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt); } \
    extern "C" __global__ void __launch_bounds__(256) gemm_##name##_m128_fd_pl1_h(GEMM_PL_ARGS, _Float16 * Y, int ldy, int M, const int * tl, const int * nt) { \
        gemm_pl_impl<T, 128, false, 0, 1, 2, true>(W, es, K, X, ldx, xr, (float *) Y, ldy, M, tl, nt); }
XTX_FOR_PL_TYPES(GEMM_PL_H)
XTX_FOR_PL_TYPES(GEMM_PL_W4_ALL)
// Qwen4 prefill hc mixer, up GEMM + mix in one kernel (docs/QWEN4.md 21): the up GEMM of gemm_impl<T_Q8_0, 64> over the
// weight rows s * 2048 + d0 + j (stream s = N column group wn of the tile, d0 = blockIdx.y * 32, j < 32) instead of 128
// consecutive rows, so a tile holds the 4 streams' gates of 32 positions; same per-output WMMA chain over K = 256 (the
// row choice only selects B columns), i.e. the gates of q4b_mix bit for bit, kept in LDS instead of the f32 gate buffer.
// Epilogue = q4b_mix's expression per (token, d): mixed = (1/4) sum_s R_s[d] sc_s nw_s[d] sigmoid(gate_s[d]) -> mf / m16.
// W: Q8_0 [8192][256]; X = lo16 [M][256] f16; R [M][8192]; scs [M][4]; nw [8192]; mf [M][2048]; m16 [M][2048].
// grid (ceil(M / 64), 2048 / 32) x 256. Accesses: W rows < 8192, X rows < M (others zero), R / scs / mf / m16 rows
// r0 + t < M only, d < 2048; LDS Ws 128 x GLDK, Xs 64 x GLDK, G 64 x 129.
extern "C" __global__ void __launch_bounds__(256) q4b_up_mix(const uint8_t * __restrict__ W, const _Float16 * __restrict__ X,
        const float * __restrict__ R, const float * __restrict__ scs, const float * __restrict__ nw, float * __restrict__ mf,
        _Float16 * __restrict__ m16, int M) {
    typedef T_Q8_0 T;
    constexpr int BM = 64, BN = 128, TM = BM / 32, K = 256, DE = 2048, NS = 4, GLD = BN + 1;
    __shared__ __attribute__((aligned(16))) _Float16 Ws[BN * GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * GLDK];
    __shared__ float G[BM * GLD];
    const int r0 = blockIdx.x * BM, nr = min(BM, M - r0);
    const int d0 = blockIdx.y * 32;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    constexpr long long rowbytes = (long long)(K / T::QK) * T::BYTES;
    constexpr int GPB = T::QK / 32;
    const int wr = tid >> 1, wg = tid & 1;
    const uint8_t * wrow = W + (long long)((wr >> 5) * DE + d0 + (wr & 31)) * rowbytes;
    constexpr int XV = BM * 8 / 256;
    const _Float16 * xp[XV];
    int xo[XV];
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int idx = tid * XV + v, r = idx >> 3, c = idx & 7;
        xo[v] = r * GLDK + c * 8;
        xp[v] = r < nr ? X + (long long)(r0 + r) * K + c * 8 : nullptr;
    }
    const int wm = wave >> 2, wn = wave & 3;
    f32x8 acc[TM][2];
#pragma unroll
    for (int i = 0; i < TM; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }
    for (int k0 = 0; k0 < K; k0 += GBK) {
        float o[32];
        const int kg = k0 / 32 + wg;
        T::deq(wrow + (kg / GPB) * T::BYTES, kg % GPB, o);
        uint4 xv[XV];
#pragma unroll
        for (int v = 0; v < XV; ++v) xv[v] = xp[v] ? *(const uint4 *)(xp[v] + k0) : make_uint4(0, 0, 0, 0);
        __syncthreads();
        {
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
    }
    // gates -> LDS: G[t][s * 32 + j] = gate of token r0 + t, stream s, position d0 + j
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v)
                G[(wm * TM * 16 + i * 16 + 2 * v + (lane >> 4)) * GLD + wn * 32 + j * 16 + (lane & 15)] = acc[i][j][v];
    __syncthreads();
    for (int e = tid; e < BM * 32; e += 256) {
        const int tl = e >> 5, dl = e & 31;
        if (tl >= nr) break;
        const long long t = r0 + tl;
        const int d = d0 + dl;
        const float * Rt = R + t * (NS * DE);
        const float * gt = G + tl * GLD + dl;
        float m = Rt[d] * scs[t * NS] * nw[d] * sigm(gt[0]);
#pragma unroll
        for (int s = 1; s < NS; ++s) m += Rt[s * DE + d] * scs[t * NS + s] * nw[s * DE + d] * sigm(gt[s * 32]);
        m *= 1.f / NS;
        mf[t * DE + d] = m;
        m16[t * DE + d] = (_Float16) m;
    }
}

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
// OPT-09: bf16 WMMA GEMM for the f32-activation projections (router, ple_kv, idx_proj). The weights are bf16 (or f32 holding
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
extern "C" __global__ void __launch_bounds__(128) gemmw_bf16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M, int split) { gemmw_impl<false>(W, K, N, X, ldx, Y, ldy, M, split); }
extern "C" __global__ void __launch_bounds__(128) gemmw_f32(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M, int split) { gemmw_impl<true>(W, K, N, X, ldx, Y, ldy, M, split); }
extern "C" __global__ void __launch_bounds__(256) gemmf_f32(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_F32>(W, K, N, X, ldx, Y, ldy, M); }
extern "C" __global__ void __launch_bounds__(256) gemmf_bf16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_BF16>(W, K, N, X, ldx, Y, ldy, M); }
extern "C" __global__ void __launch_bounds__(256) gemmf_f16(const uint8_t * W, int K, int N, const float * X, int ldx, float * Y, int ldy, int M) { gemmf_impl<T_F16>(W, K, N, X, ldx, Y, ldy, M); }

// ---------------------------------------------------------------- flash attention (prefill and decode), GQA 8:1, D = 256
// KV cache formats (per layer, per kv head; K and V buffers are separate and each has its own format):
//  f16 : 16x16 tiles of f16, tile (key/16, dim/16) at ((key/16)*16 + dim/16) * 256 elements; K tiles row = key,
//        column = dim; V tiles transposed (row = dim, column = key). A WMMA fragment is 512 contiguous bytes.
//        Head stride ctx*512 bytes.
//  q8_0: llama.cpp q8_0 block semantics (32 consecutive dims of ONE key, f16 scale d = amax/127, q = roundf(x/d)), in an
//        xtx layout: int8 values in the same 16x16 tile geometry (256 bytes per tile), ctx*256 bytes, followed by the
//        f16 scales: K ks[key*8 + dim/32], V vs[(dim/32)*ctx + key]. Head stride ctx*272 bytes.
// Optional Hadamard rotation (llama.cpp >= 2026 default for quantised caches, llama-kv-cache.cpp attn_rot): K and Q are
// multiplied by the orthonormal Walsh-Hadamard matrix H_256 (whole head) when K is q8_0, V by H_64 per 64 dims when V is
// q8_0 and the attention output by H_64 again (H^2 = I) before the output gate.
#define QLD 264
// Pool-contiguous 4-key K / V cache layout: 1024 elements per 4-key pool (f16: 2048 B, q8: 1024 B),
// eliminating 4x V-tile and 16x V-scale HBM bandwidth amplification under QSA sparse pool selection.
static __device__ __forceinline__ long long k_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((j & 3) << 4) + (d & 15); }
static __device__ __forceinline__ long long v_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((d & 15) << 2) + (j & 3); }
static __device__ __forceinline__ long long v_sc_off(int j, int d) { return ((long long)(j >> 2) << 5) + ((d >> 5) << 2) + (j & 3); }
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
// 4 signed int8 (one dword) -> two half2 (exact): (q ^ 0x80) = q + 128 is placed in the mantissa of 1024.0 (0x6400),
// then 1152 is subtracted (all values are integers <= 2048: exact in f16)
static __device__ __forceinline__ void i8x4_to_h(uint32_t x, h2 & a, h2 & b) {
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, y, 0x04010400u);   // bytes [y0, 0x64, y1, 0x64]
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, y, 0x04030402u);   // bytes [y2, 0x64, y3, 0x64]
    const h2 off = {(_Float16) 1152.f, (_Float16) 1152.f};
    a = __builtin_bit_cast(h2, lo) - off;
    b = __builtin_bit_cast(h2, hi) - off;
}
// 8 int8 (uint2) * per-element f16 scales (uint4, 8 halves) or one scale -> 8 halves (uint4); each product is the
// correctly rounded f16 of q*d (as llama.cpp's f16 dequantisation)
static __device__ __forceinline__ uint4 deq8(uint2 q, uint4 sc) {
    h2 a, b, c, d;
    i8x4_to_h(q.x, a, b); i8x4_to_h(q.y, c, d);
    uint4 r;
    r.x = __builtin_bit_cast(uint32_t, a * __builtin_bit_cast(h2, sc.x));
    r.y = __builtin_bit_cast(uint32_t, b * __builtin_bit_cast(h2, sc.y));
    r.z = __builtin_bit_cast(uint32_t, c * __builtin_bit_cast(h2, sc.z));
    r.w = __builtin_bit_cast(uint32_t, d * __builtin_bit_cast(h2, sc.w));
    return r;
}
static __device__ __forceinline__ uint4 deq8s(uint2 q, _Float16 s) {
    const uint32_t s2 = __builtin_bit_cast(uint32_t, h2{s, s});
    return deq8(q, make_uint4(s2, s2, s2, s2));
}
// 8 q4 values (uint32, nibble i = key i, stored n = q + 8) * per-element f16 scales (uint4) -> 8 halves: (n - 8) * d, correctly rounded f16
static __device__ __forceinline__ uint4 deq4(uint32_t q, uint4 sc) {
    uint32_t r[4];
    const uint32_t s[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b = (q >> (8 * p)) & 0xffu;
        const h2 v = h2{(_Float16)((int)(b & 15u) - 8), (_Float16)((int)(b >> 4) - 8)};
        r[p] = __builtin_bit_cast(uint32_t, v * __builtin_bit_cast(h2, s[p]));
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}
// exchange of the two 8-half halves of a 16-half WMMA row across the two 16-lane halves (v_permlanex16)
static __device__ __forceinline__ h16x16 frag_mine(uint4 mine, int hi) {
    uint4 oth;
    oth.x = __builtin_amdgcn_permlanex16(0u, mine.x, 0x76543210u, 0xfedcba98u, false, false);
    oth.y = __builtin_amdgcn_permlanex16(0u, mine.y, 0x76543210u, 0xfedcba98u, false, false);
    oth.z = __builtin_amdgcn_permlanex16(0u, mine.z, 0x76543210u, 0xfedcba98u, false, false);
    oth.w = __builtin_amdgcn_permlanex16(0u, mine.w, 0x76543210u, 0xfedcba98u, false, false);
    const uint4 lo = hi ? oth : mine, hh = hi ? mine : oth;
    struct U8 { uint4 a, b; } u{lo, hh};
    return __builtin_bit_cast(h16x16, u);
}
// 16x16 f16 WMMA A/B fragment whose row (lane & 15) starts at p: each half-wave loads 8 of the 16 halves (one b128)
static __device__ __forceinline__ h16x16 frag_x16(const _Float16 * p, int hi) { return frag_mine(*(const uint4 *)(p + hi * 8), hi); }
// the same fragment with a full-row load (two b128 loads per lane, no permlane): lane (col, hi) holds row col = p[0..7], p[8..15]
static __device__ __forceinline__ h16x16 frag_x16f(const _Float16 * p) {
    struct U8 { uint4 a, b; } u{*(const uint4 *)p, *(const uint4 *)(p + 8)};
    return __builtin_bit_cast(h16x16, u);
}
// K fragment (rows = 16 keys of key tile kt, columns = dims of dim tile dt) of a q8_0 K cache (head base kc, ctx)
static __device__ __forceinline__ h16x16 frag_k8(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    const int pk = kt * 4 + (col >> 2), ki = col & 3;
    const uint2 q = *(const uint2 *)(kc + ((long long) pk << 10) + (dt << 6) + (ki << 4) + hi * 8);
    const _Float16 s = ((const _Float16 *)(kc + (long long) ctx * 256))[(kt * 16 + col) * 8 + (dt >> 1)];
    return frag_mine(deq8s(q, s), hi);
}
// V^T fragment (rows = 16 dims of dim tile dt, columns = 16 keys of key tile kt) of a q8_0 V cache
static __device__ __forceinline__ h16x16 frag_v8(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    const int pA = kt * 4 + 2 * hi, pB = pA + 1;
    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
    const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + ((dt >> 1) << 2));
    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + ((dt >> 1) << 2));
    return frag_mine(deq8(make_uint2(pa, pb), make_uint4(sa.x, sa.y, sbv.x, sbv.y)), hi);
}
template <bool Q8>
static __device__ __forceinline__ h16x16 frag_k(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (Q8) return frag_k8(kc, ctx, kt, dt, col, hi);
    else return frag_x16((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4), hi);
}
// OPT-14b q4 V cache: tile (16 keys x 16 dims) = 128 bytes, dim row (d & 15) = 8 bytes = 16 keys as nibbles (key j & 15 in byte
// (j & 15) / 2, low nibble first); scales as q8_0 (halves [dim group][ctx]) at vc + ctx * 128
static __device__ __forceinline__ h16x16 frag_v4(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    const uint32_t q = *(const uint32_t *)(vc + ((long long)(kt * 16 + dt) << 7) + col * 8 + hi * 4);
    const uint4 s = *(const uint4 *)((const _Float16 *)(vc + (long long) ctx * 128) + (long long)(dt >> 1) * ctx + kt * 16 + hi * 8);
    return frag_mine(deq4(q, s), hi);
}
template <int VT>
static __device__ __forceinline__ h16x16 frag_v(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (VT == 2) return frag_v4(vc, ctx, kt, dt, col, hi);
    else if constexpr (VT == 1) return frag_v8(vc, ctx, kt, dt, col, hi);
    else {
        const int pA = kt * 4 + 2 * hi, pB = pA + 1;
        const uint2 pa = *(const uint2 *)((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
        const uint2 pb = *(const uint2 *)((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
        return frag_mine(make_uint4(pa.x, pa.y, pb.x, pb.y), hi);
    }
}
// FR: f16 caches read with full-row loads (XTX_Q4_FATTN_PT bit 1)
template <bool Q8, bool FR>
static __device__ __forceinline__ h16x16 frag_k2(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (FR && !Q8) return frag_x16f((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4));
    else return frag_k<Q8>(kc, ctx, kt, dt, col, hi);
}
template <int VT, bool FR>
static __device__ __forceinline__ h16x16 frag_v2(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    return frag_v<VT>(vc, ctx, kt, dt, col, hi);
}
// V^T fragment with the keys (columns, 0..15) past r zeroed
static __device__ __forceinline__ h16x16 vmask(h16x16 a, int r) {
    struct U8 { uint4 x, y; } u = __builtin_bit_cast(U8, a);
    uint32_t * d = (uint32_t *) &u;
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = 2 * i > r ? 0u : (2 * i + 1 > r ? d[i] & 0xFFFFu : d[i]);
    return __builtin_bit_cast(h16x16, u);
}
// keys per split: a multiple of 64; splits past the last key are skipped (fattn) and not merged
static __device__ __forceinline__ int fa_span(int total, int nsplit) {
    int span = (total + nsplit - 1) / nsplit;
    span = (span + 63) & ~63;
    return span;
}
// q: f16 [T][16][256], already scaled by 1/sqrt(256) (and rotated when K is). kc / vc: K and V caches of the layer,
// head stride hsk / hsv bytes. Token t of the batch sits at position pos0 + t and sees keys 0..pos0+t.
// A wave owns 16 query columns = 2 tokens x the 8 q heads of kv head blockIdx.y, and a key range (split). It computes
// S^T = K Q^T (keys as WMMA rows, so each lane holds 8 keys of one column and the softmax statistics are per lane),
// then O^T += V^T P^T, with O^T (256 x 16, f32) in 128 VGPRs. q8_0 caches are dequantised to f16 per fragment.
// Work split: wave w of workgroup (bx, kv, bz): column tile bx*cw + w%cw, split bz*(4/cw) + w/cw.
// Outputs per split: po[((sp*T + t)*16 + h)*256 + d] (unnormalised), pml[..*2] = (max, sum).
// Keys are processed in blocks of 64; ctx must be a multiple of 64 (keys past the end are masked).
// one 64-key block of fattn_impl (QK^T, mask, online softmax, PV); MASKED: the Opt 10 per-token V masking (see there)
// QSA (Qwen4 prefill): qm = per-token pool bitmask row of the lane's token (null: none); keys of unselected complete pools
// (pool j / 4 < nvis = (pcol + 1) / 4 with its bit clear) are masked like keys past the position
static __device__ __forceinline__ bool qsa_keep(const unsigned * __restrict__ qm, int pcol, int j) {
    const int g = j >> 2;
    return g >= ((pcol + 1) >> 2) || ((qm[g >> 5] >> (g & 31)) & 1u);
}
template <bool KQ, int VQ, bool MASKED, bool QM = false>
static __device__ __forceinline__ void fa_block(const int jb, const _Float16 * __restrict__ qrow, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, const int ctx, const int col, const int hi, const int pcol, const int j1, const int lastA,
        const int lastB, f32x8 (&o)[16], float & m, float & l, const unsigned * __restrict__ qm = nullptr) {
            f32x8 s[4];
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
#pragma unroll 8
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    const h16x16 a = frag_k<KQ>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
            // mask + online softmax (column = lane's query; rows = keys jb + pt*16 + 2v + hi); QM: qsa_keep from the
            // block's 16 pool bits (jb % 64 == 0: one mask word; pool of key j = jb / 4 + 4 pt + v / 2)
            const int tailp = (pcol + 1) >> 2;
            const unsigned bits = QM ? (qm[(jb >> 2) >> 5] >> ((jb >> 2) & 31)) & 0xffffu : 0u;
            float mx = -INFINITY;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = jb + pt * 16 + 2 * v + hi;
                    if (j > pcol || j >= j1) s[pt][v] = -INFINITY;
                    if constexpr (QM) { if (j <= pcol && !((j >> 2) >= tailp || ((bits >> (4 * pt + v / 2)) & 1u))) s[pt][v] = -INFINITY; }
                    mx = fmaxf(mx, s[pt][v]);
                }
            mx = fmaxf(mx, xshf<16>(mx));
            const float mn = fmaxf(m, mx);
            const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
            float ls = 0.f;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                    s[pt][v] = pv;
                    ls += pv;
                }
            l = l * corr + ls;
            m = mn;
            // exact: o * 1.0 = o, so the rescale is skipped when no lane's running maximum moved (wave-uniform)
            if (!__all(corr == 1.f))
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] *= corr;
        if constexpr (!MASKED) {
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                h16x16 b;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float other = xshf<16>(s[pt][v]);
                    b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                    b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
                }
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const h16x16 a = frag_v<VQ>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                    o[dt] = wmma(a, b, o[dt]);
                }
            }
        } else {
            // per token: its own P columns (the other token's zeroed) times V with the rows past it zeroed (not unrolled:
            // this cold code must not raise the register pressure of the hot loop)
#pragma unroll 1
            for (int pt = 0; pt < 4; ++pt) {
                const int tb = jb + pt * 16;
#pragma unroll 1
                for (int tk = 0; tk < 2; ++tk) {
                    const int r = min((tk ? lastB : lastA) - tb, 15);
                    if (r < 0) continue;
                    const bool mine = (col >> 3) == tk;
                    h16x16 b;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const float other = xshf<16>(s[pt][v]);
                        b[2 * v] = mine ? (_Float16)(hi ? other : s[pt][v]) : (_Float16) 0.f;
                        b[2 * v + 1] = mine ? (_Float16)(hi ? s[pt][v] : other) : (_Float16) 0.f;
                    }
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const h16x16 a = frag_v<VQ>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                        o[dt] = wmma(vmask(a, r), b, o[dt]);
                    }
                }
            }
        }
    }
template <bool KQ, int VQ, bool CH, bool TAIL, bool QM = false, bool PT = false, bool FR = false>
static __device__ __forceinline__ void fattn_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int cw,
        int nsplit, float * __restrict__ po, float * __restrict__ pml, int jlo, int jhi, int cont, float * __restrict__ plh,
        const unsigned * __restrict__ qmask = nullptr, int qnw = 0) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // QM (QSA prefill): the workgroups are launched from the last token tile to the first (the tiles with the most keys first), so
    // the short tiles fill the tail; which workgroup computes which tile does not change any arithmetic
    const int bx = QM ? (int) gridDim.x - 1 - (int) blockIdx.x : (int) blockIdx.x;
    const int ct = bx * cw + w % cw, sp = blockIdx.z * (4 / cw) + w / cw, kv = blockIdx.y;
    const int nct = (T + 1) / 2;
    const int pos0 = posp[0];
    const int total = pos0 + T;
    const int span = fa_span(total, nsplit);
    const int nkeys = pos0 + min(T, ct * 2 + 2);           // keys needed by the last token of the tile
    // CH: [jlo, jhi) = key chunk of a chunked pass (q8_0 caches dequantised chunk by chunk into an f16 scratch)
    const int j0 = CH ? max(sp * span, jlo) : sp * span, j1 = CH ? min(min(nkeys, sp * span + span), jhi) : min(nkeys, j0 + span);
    if (ct >= nct || sp >= nsplit || (j0 >= total && sp > 0)) return;   // no block-wide synchronisation below
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int tcol = ct * 2 + (col >> 3);
    const int hcol = kv * 8 + (col & 7);
    const int pcol = tcol < T ? pos0 + tcol : -1;
    // Q fragment rows straight from global memory (row = column of S^T): token tcol (clamped), head hcol
    const _Float16 * qrow = q + ((long long) min(tcol, T - 1) * 16 + hcol) * 256;
    const unsigned * qm = QM ? qmask + (long long) min(tcol, T - 1) * qnw : nullptr;
    // Opt 10: exact per-token masking (see fa_block) in two passes. Hot pass (TAIL false): the unchanged code over the
    // key blocks entirely <= the pair's first token (lastA); it stores its exact running state (o, m and the per-lane-half
    // sums l: hi = 0 in pml, hi = 1 in plh). Tail pass: continues from that state over the 1-2 remaining blocks with the
    // masked code and stores the result. A block takes the same arithmetic in either pass (a plain tile and the masked
    // path agree bit for bit per column), so where the pass boundary falls (it depends on the pair mate) does not matter.
    const int lastA = __builtin_amdgcn_readfirstlane(min(pos0 + ct * 2, j1 - 1));
    const int lastB = __builtin_amdgcn_readfirstlane(ct * 2 + 1 < T ? min(pos0 + ct * 2 + 1, j1 - 1) : -1);
    const int jh = __builtin_amdgcn_readfirstlane(max(j0, min(j1, ((lastA + 1) >> 6) << 6)));   // end of the hot blocks
    f32x8 o[16];
    float m = -INFINITY, l = 0.f;
    if constexpr (TAIL) {
        float * pob = po + (((long long) sp * T + min(tcol, T - 1)) * 16 + hcol) * 256;
        float * pm = pml + (((long long) sp * T + min(tcol, T - 1)) * 16 + hcol) * 2;
        float * plp = plh + ((long long) sp * T + min(tcol, T - 1)) * 16 + hcol;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) o[dt][v] = tcol < T ? pob[dt * 16 + 2 * v + hi] : 0.f;
        if (tcol < T) { m = pm[0]; l = hi ? plp[0] : pm[1]; }
        for (int jb = jh; jb < j1; jb += 64) fa_block<KQ, VQ, true, QM>(jb, qrow, kc, vc, ctx, col, hi, pcol, j1, lastA, lastB, o, m, l, qm);
        l += xshf<16>(l);
        if (tcol >= T) return;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
        if (hi == 0) { pm[0] = m; pm[1] = l; }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = f32x8{};
    // one 64-key block: bits = the 16 pool bits of the block (QM)
    auto step = [&](const int jb, const unsigned bits) __attribute__((always_inline)) {
        // QM: kp bit pt = some token of the pair keeps a key of the 16-key tile pt (wave-uniform). A tile no token keeps
        // contributes exp(-inf) = 0 to the online softmax: its Q.K and P.V products are skipped (a block with none is
        // skipped whole). need = a superset of the kept tiles: causal and (the tail pool may be in the tile or one of its
        // 4 pools is selected; the pools of a 64-key block are 16 bits of one mask word).
        unsigned kp = 15u;
        const int g0 = jb >> 2, tailp = (pcol + 1) >> 2;
        if constexpr (QM) {
            kp = 0u;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                const int tb = jb + 16 * pt;
                const bool need = pcol >= tb && (((tb + 15) >> 2) >= tailp || ((bits >> (4 * pt)) & 15u) != 0u);
                if (__any(need)) kp |= 1u << pt;
            }
            if (kp == 0u) return;
        }
        f32x8 s[4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
        // PT: tile-outer QK (a tile skipped by kp costs no accumulator copies); each s[pt] still sums c = 0..15 in the same order
        if constexpr (PT) {
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (!((kp >> pt) & 1u)) continue;        // uniform
#pragma unroll 8
                for (int c = 0; c < 16; ++c) {
                    const h16x16 b = FR ? frag_x16f(qrow + c * 16) : frag_x16(qrow + c * 16, hi);
                    const h16x16 a = frag_k2<KQ, FR>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        } else {
#pragma unroll 8
        for (int c = 0; c < 16; ++c) {
            const h16x16 b = FR ? frag_x16f(qrow + c * 16) : frag_x16(qrow + c * 16, hi);
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (!((kp >> pt) & 1u)) continue;        // uniform
                const h16x16 a = frag_k2<KQ, FR>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                s[pt] = wmma(a, b, s[pt]);
            }
        }
        }
        // mask + online softmax (column = lane's query; rows = keys jb + pt*16 + 2v + hi)
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            // a tile no token of the pair keeps (kp bit clear, uniform) is masked whole: its exp terms are exactly 0 and its maximum -inf, so the
            // mask, maximum and exponentials are skipped (P of that tile is not used below either)
            if (QM && !((kp >> pt) & 1u)) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = jb + pt * 16 + 2 * v + hi;
                if (j > pcol || j >= j1) s[pt][v] = -INFINITY;
                // qsa_keep from the block's 16 pool bits (g - g0 = 4 pt + v / 2 < 16: the same mask word, no load per key)
                if constexpr (QM) { if (j <= pcol && !((j >> 2) >= tailp || ((bits >> (4 * pt + v / 2)) & 1u))) s[pt][v] = -INFINITY; }
                mx = fmaxf(mx, s[pt][v]);
            }
        }
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = (mn == -INFINITY || mn == m) ? 1.f : expf(m - mn);   // expf(0) = 1 exactly
        float ls = 0.f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (QM && !((kp >> pt) & 1u)) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                s[pt][v] = pv;
                ls += pv;
            }
        }
        l = l * corr + ls;
        m = mn;
        if (!__all(corr == 1.f))
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (!((kp >> pt) & 1u)) continue;            // uniform: P = 0 in the whole tile
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(s[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const h16x16 a = frag_v2<VQ, FR>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                o[dt] = wmma(a, b, o[dt]);
            }
        }
        };
    if constexpr (QM) {
        // OPT-11: the 4096-key chunk's 32 mask words of the pair's two tokens are loaded at once (one load per lane per 4 words, instead of one
        // dependent load per 64-key block), the words with no kept pool in either token are skipped (ctz over the union), blocks in the
        // always-kept tail region (the incomplete-pool tail, near the diagonal) take the original per-block path. The kept blocks are
        // visited in the same ascending order with the same bits, so the arithmetic is unchanged.
        const int jt = max(j0, (((lastA + 1) >> 2) * 4 - 64) & ~63);          // blocks from jt on are not skipped
        const int jskip_end = min(jh, jt);
        const int nwq = qnw;
        const unsigned * qrow_m = qmask + (long long) min(tcol, T - 1) * qnw;
        for (int jc = j0 & ~4095; jc < jskip_end; jc += 4096) {
            const int w0i = (jc >> 7) + 4 * (lane & 7);
            unsigned wk[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) wk[k] = (w0i + k < nwq) ? qrow_m[w0i + k] : 0u;
            // union over the two tokens of the words that hold a kept pool: bit i of M = word i of the chunk
            unsigned M = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned bl = (unsigned) __ballot(wk[k] != 0u);          // bit l: lane l's word k is non-zero
                const unsigned both = (bl | (bl >> 8)) & 0xffu;                // token A lanes 0..7 or token B lanes 8..15
                for (int l = 0; l < 8; ++l) M |= ((both >> l) & 1u) << (4 * l + k);
            }
            M = __builtin_amdgcn_readfirstlane(M);
            while (M) {
                const int i = __builtin_ctz(M); M &= M - 1;
                unsigned v = (i & 3) == 0 ? wk[0] : (i & 3) == 1 ? wk[1] : (i & 3) == 2 ? wk[2] : wk[3];
                const unsigned got = (unsigned) __shfl((int) v, (i >> 2) + (lane & 8), 32);
                for (int h = 0; h < 2; ++h) {
                    const int jb = jc + i * 128 + h * 64;
                    if (jb >= j0 && jb < jskip_end) step(jb, (got >> (16 * h)) & 0xffffu);
                }
            }
        }
        for (int jb = max(jt, j0); jb < jh; jb += 64) {
            const int g0 = jb >> 2;
            step(jb, (qm[g0 >> 5] >> (g0 & 31)) & 0xffffu);
        }
    } else {
        for (int jb = j0; jb < jh; jb += 64) step(jb, 0u);
    }
    if (tcol >= T) return;
    float * pob = po + (((long long) sp * T + tcol) * 16 + hcol) * 256;
    float * pm = pml + (((long long) sp * T + tcol) * 16 + hcol) * 2;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
    if (hi == 0) { pm[0] = m; pm[1] = l; } else plh[((long long) sp * T + tcol) * 16 + hcol] = l;
}
#define FATTN_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fattn_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
        int jlo, int jhi, int cont, float * plh) { \
        fattn_impl<KQ, VQ, false, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh); } \
    extern "C" __global__ void __launch_bounds__(128) fattn_##name##_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
        int jlo, int jhi, int cont, float * plh) { \
        fattn_impl<KQ, VQ, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh); }
FATTN_KERNEL(hh, false, false)
FATTN_KERNEL(qh, true, false)
FATTN_KERNEL(hq, false, true)
FATTN_KERNEL(qq, true, true)
FATTN_KERNEL(hp, false, 2)
FATTN_KERNEL(qp, true, 2)
// Qwen4 QSA prefill: f16 caches, the per-token pool bitmask (qmask rows of qnw words)
extern "C" __global__ void __launch_bounds__(128) fattn_qsa(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) {
    fattn_impl<false, false, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw);
}
// XTX_Q4_FATTN_PT variants of the hot pass (f16 caches): tile-outer QK loop, full-row fragment loads, both
#define FATTN_QSA_HOT(name, PTV, FRV) \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<false, false, false, false, true, PTV, FRV>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); }
FATTN_QSA_HOT(pt, true, false)
FATTN_QSA_HOT(fr, false, true)
FATTN_QSA_HOT(ptfr, true, true)
extern "C" __global__ void __launch_bounds__(128) fattn_qsa_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) {
    fattn_impl<false, false, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw);
}
// q8_0 K and / or V caches (OPT-14b): the same kernels over the q8_0 layout of the cache
#define FATTN_QSA_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<KQ, VQ, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); } \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_t_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<KQ, VQ, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); }
FATTN_QSA_KERNEL(qh, true, false)
FATTN_QSA_KERNEL(hq, false, true)
FATTN_QSA_KERNEL(qq, true, true)
FATTN_QSA_KERNEL(hp, false, 2)
FATTN_QSA_KERNEL(qp, true, 2)
// chunked pass over f16 tiles (q8_0 prefill through the f16 scratch): key range [jlo, jhi) only (cont unused); the
// partial results of chunks > 0 are folded into the running ones by attn_acc
extern "C" __global__ void __launch_bounds__(128) fattn_chunk(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh) {
    fattn_impl<false, false, true, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh);
}
extern "C" __global__ void __launch_bounds__(128) fattn_chunk_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh) {
    fattn_impl<false, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh);
}

// fold a chunk's partial attention (po2/pml2, nsplit 1 layout, T tokens) into the running one (po/pml): split-merge rule.
// grid (16 heads, T) x 256 (thread = dim)
extern "C" __global__ void __launch_bounds__(256) attn_acc(float * __restrict__ po, float * __restrict__ pml,
        const float * __restrict__ po2, const float * __restrict__ pml2) {
    const long long r = (long long) blockIdx.y * 16 + blockIdx.x;
    const float mp = pml[r * 2], lp = pml[r * 2 + 1], mc = pml2[r * 2], lc = pml2[r * 2 + 1];
    const float mm = fmaxf(mp, mc);
    const float fa = mp == -INFINITY ? 0.f : expf(mp - mm), fb = mc == -INFINITY ? 0.f : expf(mc - mm);
    po[r * 256 + threadIdx.x] = po[r * 256 + threadIdx.x] * fa + po2[r * 256 + threadIdx.x] * fb;
    __syncthreads();
    if (threadIdx.x == 0) { pml[r * 2] = mm; pml[r * 2 + 1] = lp * fa + lc * fb; }
}

// q8_0 -> f16 for keys [k0, k0 + n) of one layer's cache (both kv heads): f16 tiles of the same geometry in dst (head
// stride dhs bytes), key k at tile row/column k - k0 (k0 a multiple of 16). grid (n/16, 16 dim tiles, 2) x 256: one
// tile element per thread, f16(q*d) as everywhere. isv: V layout (tile row = dim, scales [dim/32][key]).
extern "C" __global__ void __launch_bounds__(256) kv_deq(const uint8_t * __restrict__ src, int ctx, long long shs,
        _Float16 * __restrict__ dst, long long dhs, int k0, int isv) {
    const int kt = blockIdx.x, dt = blockIdx.y, kv = blockIdx.z, e = threadIdx.x;
    const uint8_t * sh = src + kv * shs;
    const int key = k0 + kt * 16 + (isv ? (e & 15) : (e >> 4)), dim = dt * 16 + (isv ? (e >> 4) : (e & 15));
    const long long ti = ((long long)(((k0 >> 4) + kt) * 16 + dt) << 8) + e;
    const _Float16 * sc = (const _Float16 *)(sh + (long long) ctx * 256);
    const _Float16 d = isv ? sc[(long long)(dim >> 5) * ctx + key] : sc[(long long) key * 8 + (dim >> 5)];
    const _Float16 q = (_Float16)(float)(int8_t) sh[ti];
    ((_Float16 *)((uint8_t *) dst + kv * dhs))[((long long)(kt * 16 + dt) << 8) + e] = q * d;
}

// WMMA decode / verify attention (fdw): T (1..5) query tokens at positions pos0.., the fattn wave structure, but ONE token
// per wave: a wave owns the 8 q heads of one kv head for one token (WMMA columns 0..7; columns 8..15 unused) and one key
// split. Split semantics per token exactly as a 1-token call: span_t = fa_span(pos0+t+1, nsplit), split sp covers keys
// [sp*span_t, ..) up to the token's position; results in the per-token layout po + t*nsplit*16*256, pml + t*nsplit*16*2.
// With P = 0 the WMMA result still depended on the V values of masked keys (measured, as for v_dot2 in M4), so in the key
// tile holding the token's position the keys past it are zeroed in the V operand, and tiles entirely past it are skipped:
// a token's result never depends on cache contents past its position (stale entries in a 1-token call, the newer verify
// tokens in a batch), and every token's arithmetic is that of a 1-token call: batch-1 decode and the MTP verify batch are
// bit-identical (tools/check_kvq.py ident). Workgroup: 4 waves = cw tokens x (4/cw) splits; grid (ceil(T/cw), 2, nsplit*cw/4).
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdw_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int cw,
        int nsplit, float * __restrict__ po, float * __restrict__ pml) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x * cw + w % cw, sp = blockIdx.z * (4 / cw) + w / cw, kv = blockIdx.y;
    if (tok >= T || sp >= nsplit) return;                 // no block-wide synchronisation below
    const int pos = posp[0] + tok;                         // the token's position: keys 0..pos
    const int span = fa_span(pos + 1, nsplit);
    const int j0 = sp * span, jend = min(pos + 1, j0 + span);
    if (j0 >= jend) return;                                // a 1-token call writes nothing for such a split
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;
    const _Float16 * qrow = q + ((long long) tok * 16 + hcol) * 256;
    f32x8 o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    for (int jb = j0; jb < jend; jb += 64) {
        f32x8 s[4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
        for (int cq = 0; cq < 4; ++cq) {
            uint32_t ksw[4];   // q8_0 K: scales of dim blocks 2cq, 2cq+1 of this lane's key row, per key tile
            if constexpr (KQ) {
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) ksw[pt] = *(const uint32_t *)((const _Float16 *)(kc + (long long) ctx * 256) + (jb + pt * 16 + col) * 8 + 2 * cq);
            }
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int c = cq * 4 + ci;
                const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    h16x16 a;
                    if constexpr (KQ) {
                        const int pk = ((jb >> 4) + pt) * 4 + (col >> 2), ki = col & 3;
                        const uint2 qv = *(const uint2 *)(kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
                        a = frag_mine(deq8s(qv, __builtin_bit_cast(h2, ksw[pt])[ci >> 1]), hi);
                    } else a = frag_k<false>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        }
        // mask + online softmax (column = lane's head; rows = keys jb + pt*16 + 2v + hi)
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = jb + pt * 16 + 2 * v + hi;
                if (j > pos || !real) s[pt][v] = -INFINITY;
                mx = fmaxf(mx, s[pt][v]);
            }
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float ls = 0.f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                s[pt][v] = pv;
                ls += pv;
            }
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            const int r = min(pos - (jb + pt * 16), 15);  // last valid key of the tile (wave-uniform; < 0: none)
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(s[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
            }
#pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                const int pA = ((jb >> 4) + pt) * 4 + 2 * hi, pB = pA + 1;
                uint4 vsc = {};
                if constexpr (VQ) {
                    const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
                    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + (dt2 << 2));
                    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + (dt2 << 2));
                    vsc = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int dt = 2 * dt2 + e;
                    h16x16 a;
                    if constexpr (VQ) {
                        const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                        const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                        a = frag_mine(deq8(make_uint2(pa, pb), vsc), hi);
                    }
                    else a = frag_v<false>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                    o[dt] = wmma(vmask(a, r), b, o[dt]);   // r = 15: unchanged; r < 0: all zero (adds exactly 0)
                }
            }
        }
    }
    l += xshf<16>(l);
    if (!real) return;
    float * pob = po + (long long) tok * nsplit * 16 * 256 + ((long long) sp * 16 + hcol) * 256;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
    if (hi == 0) { float * pm = pml + (long long) tok * nsplit * 16 * 2 + ((long long) sp * 16 + hcol) * 2; pm[0] = m; pm[1] = l; }
}
#define FDW_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdw_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml) { \
        fdw_impl<KQ, VQ>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml); }
FDW_KERNEL(hh, false, false)
FDW_KERNEL(qh, true, false)
FDW_KERNEL(hq, false, true)
FDW_KERNEL(qq, true, true)

// Opt 9: decode / verify attention with the 4 waves of a workgroup on ONE (token, split) instead of 4 splits. fdw_impl's
// single wave walks its 64-key blocks serially (16 dependent K-load rounds + 64 QK and 64 PV WMMAs per block); at depths
// below 64*nsplit every split holds one block, so the whole kernel is the latency of one wave (measured 10-15 us at depth
// 12, and ~64 us at profiler clocks in the full model with the KV cold in DRAM). Here wave w computes the scores of key
// tile pt = w (all its K fragments loaded up front), the 4 tiles' scores are exchanged through LDS, every wave runs the
// same online-softmax arithmetic on all 64 keys (same operation order per lane as fdw_impl: identical m, l, P), and wave
// w accumulates O for the dim tiles 4w..4w+3 over pt = 0..3 in order (its V fragments loaded at block start). Tiles past
// the token's position are skipped (their scores are -inf in fdw_impl, their V operand all zero: o + 0 = o, and the merge
// cannot see a sign-of-zero difference since it sums onto +0). Same outputs (po, pml) bit for bit; grid (T, 2, nsplit).
// TS (MTP verify over per-token QSA scratch caches, docs/QWEN4.md 22): token tok reads the caches kc + tok kts / vc + tok vts
// (bytes) at position posp[tok * pst]; everything else as TS = false.
// SEL (MTP verify without the gather launch): token tok reads the ORIGINAL caches (kc / vc of the layer, head strides hsk / hsv)
// through its selection list sel + tok sels (sel[0] = group count, groups from sel[2]): compact key j lives in cell
// 4 sel[2 + j / 4] + j % 4, i.e. the cell q4v_kv_gather16 copies to scratch cell j (groups past the list read group 0: those
// keys lie past the token's position and are masked like the stale scratch cells; positions posp[tok pst] as TS).
// Workgroups with blockIdx.x >= T (XTX_Q4_ATTPF; launched only when pf is set): read the weights [pf, pf + 16 pf16) of
// the GEMV that follows the attention (attn_output) once, so that it finds them in the Infinity Cache; they write nothing.
static __device__ __forceinline__ void fdx_pf(const uint4 * __restrict__ pf, long long pf16, int T, float * __restrict__ sink) {
    const long long wg = ((long long) (blockIdx.x - T) * gridDim.y + blockIdx.y) * gridDim.z + blockIdx.z;
    const long long nt = (long long) (gridDim.x - T) * gridDim.y * gridDim.z * blockDim.x;
    unsigned x = 0;
    for (long long i = wg * blockDim.x + threadIdx.x; i < pf16; i += nt) { const uint4 v = pf[i]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0x9e3779b9u && pf16 < 0) sink[0] = 0.f;   // never true (pf16 >= 0): keeps the loads
}
template <bool KQ, int VQ, bool TS = false, bool SEL = false>
static __device__ __forceinline__ void fdx_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp,
        int nsplit, float * __restrict__ po, float * __restrict__ pml, int pst = 0, long long kts = 0, long long vts = 0,
        const int * __restrict__ sel = nullptr, int sels = 0, const uint4 * __restrict__ pf = nullptr, long long pf16 = 0) {
    __shared__ uint4 psh[2][4][16][2];
    __shared__ float msh[2][4][32];
    __shared__ float lsh[2][4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x, sp = blockIdx.z, kv = blockIdx.y;
    if (tok >= T) { if (pf) fdx_pf(pf, pf16, T, pml); return; }   // workgroup-uniform
    if (sp >= nsplit) return;                             // workgroup-uniform
    int pos;
    const int * selt = nullptr; int ng = 0;
    if constexpr (TS) { pos = posp[(long long) tok * pst]; kc += tok * kts; vc += tok * vts; }
    else if constexpr (SEL) { pos = posp[(long long) tok * pst]; selt = sel + (long long) tok * sels; ng = selt[0]; }
    else pos = posp[0] + tok;
    const int span = fa_span(pos + 1, nsplit);
    const int j0 = sp * span, jend = min(pos + 1, j0 + span);
    if (j0 >= jend) return;                                // workgroup-uniform
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;
    // Anomaly 3: the 8 q heads of this kv head (f16, 256 dims) staged in LDS once (the same fragments serve every wave and
    // key block); read by the score loop below instead of global loads that the scheduler had interleaved with the
    // dependent WMMA chain (~8 serial memory round trips at short depth). Same values, same arithmetic.
    __shared__ uint4 qsh[8][16][2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = threadIdx.x * 2 + k, hd = u >> 5, c = (u >> 1) & 15, h = u & 1;
        qsh[hd][c][h] = *(const uint4 *)(q + ((long long) tok * 16 + kv * 8 + hd) * 256 + c * 16 + h * 8);
    }
    f32x8 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    bool qready = false;
    for (int jb = j0; jb < jend; jb += 64) {
        const int kt0 = jb >> 4;
        // V fragments of this wave's dim tiles for the 4 key tiles (raw), issued first
        uint4 vr[4][4]; uint2 vq[4][4]; uint4 vs[4][2];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (jb + pt * 16 > pos) continue;
            int pA, pB, vcA = 0, vcB = 0;
            if constexpr (SEL) {
                const int gA = 4 * (kt0 + pt) + 2 * hi;
                pA = gA < ng ? selt[2 + gA] : 0;
                pB = gA + 1 < ng ? selt[3 + gA] : 0;
                vcA = 4 * pA; vcB = 4 * pB;
            } else {
                pA = 4 * (kt0 + pt) + 2 * hi;
                pB = pA + 1;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dt = 4 * w + e;
                if constexpr (VQ == 2) {
                    if constexpr (SEL) {
                        // q4 V: two groups of 4 keys (cells vcA, vcB): 2 bytes (4 nibbles) from each
                        const uint32_t pa = *(const uint16_t *)(vc + ((long long)((vcA >> 4) * 16 + dt) << 7) + col * 8 + ((vcA & 15) >> 1));
                        const uint32_t pb = *(const uint16_t *)(vc + ((long long)((vcB >> 4) * 16 + dt) << 7) + col * 8 + ((vcB & 15) >> 1));
                        vq[pt][e] = make_uint2(pa | (pb << 16), 0u);
                    } else vq[pt][e] = make_uint2(*(const uint32_t *)(vc + ((long long)((kt0 + pt) * 16 + dt) << 7) + col * 8 + hi * 4), 0u);
                }
                else if constexpr (VQ == 1) {
                    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vq[pt][e] = make_uint2(pa, pb);
                }
                else {
                    const uint2 pa = KLD2((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint2 pb = KLD2((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vr[pt][e] = make_uint4(pa.x, pa.y, pb.x, pb.y);
                }
            }
            if constexpr (VQ == 2) {
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    if constexpr (SEL) {
                        const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 128) + (long long)(2 * w + e2) * ctx;
                        const uint2 sa = *(const uint2 *)(sb + vcA), sbv = *(const uint2 *)(sb + vcB);
                        vs[pt][e2] = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                    } else vs[pt][e2] = KLD4((const _Float16 *)(vc + (long long) ctx * 128) + (long long)(2 * w + e2) * ctx + jb + pt * 16 + hi * 8);
                }
            } else if constexpr (VQ == 1) {
                const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    const int dg = 2 * w + e2;
                    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + (dg << 2));
                    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + (dg << 2));
                    vs[pt][e2] = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                }
            }
        }
        if (!qready) { __syncthreads(); qready = true; }   // qsh written (first block; the loop is workgroup-uniform)
        // scores of key tile w
        f32x8 s = f32x8{};
        const int jt = jb + w * 16;
        if (jt <= pos) {
            uint4 kr[16]; uint2 kq[16]; uint4 ks;
            const int gk = 4 * (kt0 + w) + (col >> 2);
            const int pk = SEL ? (gk < ng ? selt[2 + gk] : 0) : gk;
            const int ki = col & 3;
            const int cellk = 4 * pk + ki;
            if constexpr (KQ) {
                ks = KLD4((const _Float16 *)(kc + (long long) ctx * 256) + (long long) cellk * 8);
#pragma unroll
                for (int c = 0; c < 16; ++c) kq[c] = KLD2(kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            } else {
#pragma unroll
                for (int c = 0; c < 16; ++c) kr[c] = KLD4((const _Float16 *) kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = frag_mine(qsh[col & 7][c][hi], hi);
                h16x16 a;
                if constexpr (KQ) {
                    const uint32_t kw = (&ks.x)[c >> 2];
                    a = frag_mine(deq8s(kq[c], __builtin_bit_cast(h2, kw)[(c >> 1) & 1]), hi);
                } else a = frag_mine(kr[c], hi);
                s = wmma(a, b, s);
            }
        }
        const int bi = ((jb - j0) >> 6) & 1;
        float mxw = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int j = jt + 2 * v + hi;
            if (j > pos || !real) s[v] = -INFINITY;
            mxw = fmaxf(mxw, s[v]);
        }
        mxw = fmaxf(mxw, xshf<16>(mxw));
        msh[bi][w][lane] = mxw;
        __syncthreads();
        const float mx = fmaxf(fmaxf(msh[bi][0][lane], msh[bi][1][lane]), fmaxf(msh[bi][2][lane], msh[bi][3][lane]));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float lsw = 0.f;
        h16x16 bw;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float pv = mn == -INFINITY ? 0.f : expf(s[v] - mn);
            lsw += pv;
            const float oth = xshf<16>(pv);
            bw[2 * v] = (_Float16)(hi ? oth : pv);
            bw[2 * v + 1] = (_Float16)(hi ? pv : oth);
        }
        lsh[bi][w][lane] = lsw;
        psh[bi][w][col][hi] = ((const uint4 *) &bw)[hi];
        __syncthreads();
        const float ls = ((lsh[bi][0][lane] + lsh[bi][1][lane]) + lsh[bi][2][lane]) + lsh[bi][3][lane];
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            const int r = min(pos - (jb + pt * 16), 15);
            if (r < 0) continue;                           // wave-uniform: all keys of the tile past the position
            struct U8 { uint4 a, b; } bu{psh[bi][pt][col][0], psh[bi][pt][col][1]};
            const h16x16 b = __builtin_bit_cast(h16x16, bu);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                h16x16 a;
                if constexpr (VQ == 2) a = frag_mine(deq4(vq[pt][e].x, vs[pt][e >> 1]), hi);
                else if constexpr (VQ == 1) a = frag_mine(deq8(vq[pt][e], vs[pt][e >> 1]), hi);
                else a = frag_mine(vr[pt][e], hi);
                o[e] = wmma(vmask(a, r), b, o[e]);
            }
        }
    }
    l += xshf<16>(l);
    if (!real) return;
    float * pob = po + (long long) tok * nsplit * 16 * 256 + ((long long) sp * 16 + hcol) * 256;
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[(4 * w + e) * 16 + 2 * v + hi] = o[e][v];
    if (hi == 0 && w == 0) { float * pm = pml + (long long) tok * nsplit * 16 * 2 + ((long long) sp * 16 + hcol) * 2; pm[0] = m; pm[1] = l; }
}
#define FDX_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdx_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int nsplit, float * po, float * pml, \
        const uint4 * pf, long long pf16) { \
        fdx_impl<KQ, VQ>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, 0, 0, 0, nullptr, 0, pf, pf16); }
FDX_KERNEL(hh, false, false)
// MTP verify, f16 caches: token t over its own scratch (kc + t kts, vc + t vts bytes) at position posp[t pst]. grid (T, 2, nsplit)
extern "C" __global__ void __launch_bounds__(128) fdxs_hh(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, long long kts, long long vts, int nsplit, float * po,
        float * pml, const uint4 * pf, long long pf16) {
    fdx_impl<false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, kts, vts, nullptr, 0, pf, pf16); }
// MTP verify straight over the layer's caches through the selection lists (no gather launch): grid (T, 2, nsplit)
extern "C" __global__ void __launch_bounds__(128) fdxs_sel_hh(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, const int * sel, int sels, int nsplit, float * po,
        float * pml, const uint4 * pf, long long pf16) {
    fdx_impl<false, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, 0, 0, sel, sels, pf, pf16); }
#define FDXS_SEL_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdxs_sel_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, const int * sel, int sels, int nsplit, float * po, \
            float * pml, const uint4 * pf, long long pf16) { \
        fdx_impl<KQ, VQ, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, 0, 0, sel, sels, pf, pf16); }
FDXS_SEL_KERNEL(qh, true, false)
FDXS_SEL_KERNEL(hq, false, true)
FDXS_SEL_KERNEL(qq, true, true)
FDXS_SEL_KERNEL(hp, false, 2)
FDXS_SEL_KERNEL(qp, true, 2)
FDX_KERNEL(qh, true, false)
FDX_KERNEL(hq, false, true)
FDX_KERNEL(qq, true, true)
FDX_KERNEL(hp, false, 2)
FDX_KERNEL(qp, true, 2)

// decode attention (1..NT query tokens at positions pos0..pos0+NT-1), memory-streaming version: workgroup = (split, kv
// head), 256 threads, keys in blocks of 64, the next block's K and V loaded into registers while the current one is
// computed (two register sets, loop unrolled by 2). Every block is loaded ONCE for all NT tokens (MTP verify batch);
// each token's arithmetic is exactly the 1-token computation (fdec_block per token, its own split range and masking),
// so batch-1 decode and the verify batch are bit-identical by construction.
// Scores: thread (key tid/4, dim quarter tid%4) for the 8 q heads with v_dot2_f32_f16 (Q and K f16, f32 accumulation);
// softmax: wave h = q head kv*8+h; PV: thread = dim, P rounded to f16 (as fattn / llama.cpp). q8_0 K/V are dequantised
// to f16 (q*d, correctly rounded) once per block. Split/output layout per token t: po + t*nsplit*16*256,
// pml + t*nsplit*16*2, each the layout of a 1-token call (fattn with T = 1).
static __device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}
struct KV8 { uint4 k[8], v[8]; };                 // f16: K 64 dims of key kj, V 64 keys of dim tid
struct KQ8 { uint4 k[4]; uint32_t ks; uint4 v[4]; uint4 vs[8]; };   // q8_0 raw: int8 + scales
template <bool KQ, bool VQ> struct KVRaw { uint4 kh[KQ ? 1 : 8]; uint4 kq[KQ ? 4 : 1]; uint32_t ks; uint4 vh[VQ ? 1 : 8]; uint4 vq[VQ ? 4 : 1]; uint4 vs[VQ ? 8 : 1]; };
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_load(KVRaw<KQ, VQ> & r, const uint8_t * kc, const uint8_t * vc, int ctx, int jb, int kj, int qd, int tid) {
    if constexpr (KQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.kq[i] = *(const uint4 *)(kc + k_off(jb + kj, qd * 64 + i * 16));
        r.ks = *(const uint32_t *)((const _Float16 *)(kc + (long long) ctx * 256) + (jb + kj) * 8 + qd * 2);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r.kh[i] = *(const uint4 *)((const _Float16 *) kc + k_off(jb + kj, qd * 64 + i * 8));
    }
    if constexpr (VQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.vq[i] = *(const uint4 *)(vc + v_off(jb + i * 16, tid));
        const uint4 * sp = (const uint4 *)((const _Float16 *)(vc + (long long) ctx * 256) + (long long)(tid >> 5) * ctx + jb);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.vs[i] = sp[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r.vh[i] = *(const uint4 *)((const _Float16 *) vc + v_off(jb + i * 8, tid));
    }
}
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_conv(const KVRaw<KQ, VQ> & r, KV8 & o) {
    if constexpr (KQ) {
        const h2 s2 = __builtin_bit_cast(h2, r.ks);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const _Float16 s = i < 2 ? s2[0] : s2[1];
            o.k[2 * i] = deq8s(make_uint2(r.kq[i].x, r.kq[i].y), s);
            o.k[2 * i + 1] = deq8s(make_uint2(r.kq[i].z, r.kq[i].w), s);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) o.k[i] = r.kh[i];
    }
    if constexpr (VQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o.v[2 * i] = deq8(make_uint2(r.vq[i].x, r.vq[i].y), r.vs[2 * i]);
            o.v[2 * i + 1] = deq8(make_uint2(r.vq[i].z, r.vq[i].w), r.vs[2 * i + 1]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = r.vh[i];
    }
}
static __device__ __forceinline__ void fdec_block(const KV8 & r, int jb, int j1, const uint4 (*qs)[32], uint4 (*ps)[8],
        float (*ss)[65], float * cs, float & m, float & l, float * o, int tid) {
    const int lane = tid & 31, w = tid >> 5, kj = tid >> 2, qd = tid & 3;
    float sc[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint4 qv = qs[h][qd * 8 + i];
            sc[h] = dot2(qv.x, r.k[i].x, sc[h]); sc[h] = dot2(qv.y, r.k[i].y, sc[h]);
            sc[h] = dot2(qv.z, r.k[i].z, sc[h]); sc[h] = dot2(qv.w, r.k[i].w, sc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) { sc[h] += xshf<1>(sc[h]); sc[h] += xshf<2>(sc[h]); }
    ss[2 * qd][kj] = sc[2 * qd];
    ss[2 * qd + 1][kj] = sc[2 * qd + 1];
    __syncthreads();
    {   // online softmax of head w over the 64 keys; lane holds keys 2*lane, 2*lane+1
        float s0 = ss[w][2 * lane], s1 = ss[w][2 * lane + 1];
        if (jb + 2 * lane >= j1) s0 = -INFINITY;
        if (jb + 2 * lane + 1 >= j1) s1 = -INFINITY;
        const float mx = warp_max(fmaxf(s0, s1));
        const float mn = fmaxf(m, mx);
        const float corr = expf(m - mn);   // m = -inf at the start: corr = 0 while o and l are still 0
        const float p0 = expf(s0 - mn), p1 = expf(s1 - mn);
        l = l * corr + warp_sum(p0 + p1);
        m = mn;
        h2 pp; pp[0] = (_Float16) p0; pp[1] = (_Float16) p1;
        ((uint32_t *) ps[w])[lane] = __builtin_bit_cast(uint32_t, pp);
        if (lane == 0) cs[w] = corr;
    }
    __syncthreads();
    // V of keys past the end (j1) is zeroed: with P = 0 their stale values still changed the v_dot2 result (measured),
    // which made decode depend on cache contents beyond the current position
    uint4 vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) vv[i] = r.v[i];
    if (jb + 64 > j1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t * w4 = (uint32_t *) &vv[i];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = jb + i * 8 + 2 * e;
                if (key >= j1) w4[e] = 0u; else if (key + 1 >= j1) w4[e] &= 0xFFFFu;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float acc = o[h] * cs[h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 pv = ps[h][i];
            acc = dot2(pv.x, vv[i].x, acc); acc = dot2(pv.y, vv[i].y, acc);
            acc = dot2(pv.z, vv[i].z, acc); acc = dot2(pv.w, vv[i].w, acc);
        }
        o[h] = acc;
    }
}
// all NT tokens of a span group [ta, tb) that see keys of block jb (their range [j0, j1[t]))
template <int NT>
static __device__ __forceinline__ void fdq_tokens(const KV8 & r, int jb, int ta, int tb, const int * j1, uint4 (*qs)[8][32],
        uint4 (*ps)[8], float (*ss)[65], float * cs, float * m, float * l, float (*o)[8], int tid) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t >= ta && t < tb && jb < j1[t]) fdec_block(r, jb, j1[t], qs[t], ps, ss, cs, m[t], l[t], o[t], tid);
}
template <int NT, bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, const int * __restrict__ posp, int nsplit,
        float * __restrict__ po, float * __restrict__ pml) {
    __shared__ uint4 qs[NT][8][32];  // q of the 8 heads of every token, f16
    __shared__ uint4 ps[8][8];       // P of the block, f16
    __shared__ float ss[8][65];      // scores
    __shared__ float cs[8];
    const int sp = blockIdx.x, kv = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int pos0 = posp[0];
    kc += kv * hsk; vc += kv * hsv;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ((uint32_t *) qs[t])[tid + 256 * i] = ((const uint32_t *)(q + ((long long) t * 16 + kv * 8) * 256))[tid + 256 * i];
    const int kj = tid >> 2, qd = tid & 3;
    float m[NT], l[NT], o[NT][8];
    int j1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { m[t] = -INFINITY; l[t] = 0.f; for (int h = 0; h < 8; ++h) o[t][h] = 0.f; }
    __syncthreads();
    // tokens are grouped by split span (fa_span of their key count); a group shares the block range of split sp
    int ta = 0;
    while (ta < NT) {
        const int span = fa_span(pos0 + ta + 1, nsplit);
        int tb = ta + 1;
        while (tb < NT && fa_span(pos0 + tb + 1, nsplit) == span) ++tb;
        const int j0 = sp * span;
#pragma unroll
        for (int t = 0; t < NT; ++t) j1[t] = min(pos0 + t + 1, j0 + span);
        const int jend = min(pos0 + tb, j0 + span);
        if (j0 < jend) {
            KVRaw<KQ, VQ> ra, rb;
            KV8 cv;
            fdq_load<KQ, VQ>(ra, kc, vc, ctx, j0, kj, qd, tid);
            for (int jb = j0; jb < jend; jb += 128) {
                if (jb + 64 < jend) fdq_load<KQ, VQ>(rb, kc, vc, ctx, jb + 64, kj, qd, tid);
                fdq_conv<KQ, VQ>(ra, cv);
                fdq_tokens<NT>(cv, jb, ta, tb, j1, qs, ps, ss, cs, m, l, o, tid);
                if (jb + 64 >= jend) break;
                if (jb + 128 < jend) fdq_load<KQ, VQ>(ra, kc, vc, ctx, jb + 128, kj, qd, tid);
                fdq_conv<KQ, VQ>(rb, cv);
                fdq_tokens<NT>(cv, jb + 64, ta, tb, j1, qs, ps, ss, cs, m, l, o, tid);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < ta || t >= tb || j0 >= pos0 + t + 1) continue;   // as a 1-token call: splits past the keys write nothing
            float * pot = po + (long long) t * nsplit * 16 * 256;
            float * pmt = pml + (long long) t * nsplit * 16 * 2;
#pragma unroll
            for (int h = 0; h < 8; ++h) pot[((long long) sp * 16 + kv * 8 + h) * 256 + tid] = o[t][h];
            if (lane == 0) { float * pm = pmt + ((long long) sp * 16 + kv * 8 + w) * 2; pm[0] = m[t]; pm[1] = l[t]; }
        }
        ta = tb;
    }
}
#define FDQ_KERNEL(name, NT, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(256) fdq_##name##_##NT(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, const int * posp, int nsplit, float * po, float * pml) { \
        fdq_impl<NT, KQ, VQ>(q, kc, vc, hsk, hsv, ctx, posp, nsplit, po, pml); }
#define FDQ_ALL(NT) FDQ_KERNEL(hh, NT, false, false) FDQ_KERNEL(qh, NT, true, false) FDQ_KERNEL(hq, NT, false, true) FDQ_KERNEL(qq, NT, true, true)
FDQ_ALL(1) FDQ_ALL(2) FDQ_ALL(3) FDQ_ALL(4) FDQ_ALL(5)

// in-place orthonormal Walsh-Hadamard transform over groups of N consecutive threads of a 256-thread block (value v of
// thread t): y = H_N x with H[i][j] = (-1)^popcount(i&j) / sqrt(N) (llama.cpp ggml_gen_hadamard). Block-uniform call.
template <int N>
static __device__ __forceinline__ float fwht(float v, float * sh) {
    const int t = threadIdx.x;
    { float o;   // lane steps s = 1..16 (s < N), same order as before
      if constexpr (N > 1) { o = xshf<1>(v); v = (t & 1) ? o - v : v + o; }
      if constexpr (N > 2) { o = xshf<2>(v); v = (t & 2) ? o - v : v + o; }
      if constexpr (N > 4) { o = xshf<4>(v); v = (t & 4) ? o - v : v + o; }
      if constexpr (N > 8) { o = xshf<8>(v); v = (t & 8) ? o - v : v + o; }
      if constexpr (N > 16) { o = xshf<16>(v); v = (t & 16) ? o - v : v + o; } }
#pragma unroll
    for (int s = 32; s < N; s <<= 1) {
        __syncthreads(); sh[t] = v; __syncthreads();
        const float o = sh[t ^ s];
        v = (t & s) ? o - v : v + o;
    }
    return v * (N == 256 ? 0.0625f : N == 64 ? 0.125f : 1.f / sqrtf((float) N));
}

// merge the splits of fattn/fdq, apply the inverse V rotation (vrot) and the sigmoid output gate (second half of each
// Qfull head of the qkv projection row, row stride ldg floats), write f32 (outf), f16 (out16) and/or q8 (outq/outd), each
// optional. grid (16 heads, T) x 256: split weights exp(m_s - M) computed in parallel (one split per thread, up to 1024
// splits), then each thread (= dim) sums its column with independent loads.
static __device__ __forceinline__ void merge_impl(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, int T, int t, int total, const float * __restrict__ gate, int ldg, int vrot, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, long long oi) {
    __shared__ float fw[1024];
    __shared__ float red[32];
    __shared__ float shr[256];
    const int h = blockIdx.x, d = threadIdx.x;
    const int span = fa_span(total, nsplit);
    const int ns = min(min(nsplit, (total + span - 1) / span), 1024);
    float mloc = -INFINITY;
    for (int s = d; s < ns; s += 256) mloc = fmaxf(mloc, pml[(((long long) s * T + t) * 16 + h) * 2]);
    mloc = warp_max(mloc);
    if ((d & 31) == 0) red[d >> 5] = mloc;
    __syncthreads();
    float M = red[0];
    for (int i = 1; i < 8; ++i) M = fmaxf(M, red[i]);
    float lloc = 0.f;
    for (int s = d; s < ns; s += 256) {
        const long long i = ((long long) s * T + t) * 16 + h;
        const float ms = pml[i * 2];
        const float f = ms == -INFINITY ? 0.f : expf(ms - M);
        fw[s] = f;
        lloc += f * pml[i * 2 + 1];
    }
    const float L = block_sum<256>(lloc, red);   // includes a __syncthreads after fw is written
    float O = 0.f;
#pragma unroll 8
    for (int s = 0; s < ns; ++s) O += fw[s] * po[(((long long) s * T + t) * 16 + h) * 256 + d];
    float a = O / L;
    if (vrot) a = fwht<64>(a, shr);
    const float y = a * sigm(gate[(long long) t * ldg + h * 512 + 256 + d]);
    if (outf) outf[oi] = y;
    if (out16) out16[oi] = (_Float16) y;
    if (outq) wave_quant(y, outq, outd, (int) oi);
}

extern "C" __global__ void __launch_bounds__(256) attn_merge2(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, int T, const int * __restrict__ posp, const float * __restrict__ gate, int ldg, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, int vrot) {
    const int t = blockIdx.y;
    merge_impl(po, pml, nsplit, T, t, posp[0] + T, gate, ldg, vrot, outf, out16, outq, outd, (long long) t * 4096 + blockIdx.x * 256 + threadIdx.x);
}
// verify batch over per-token QSA scratch (fdxs layout = fdq layout): token t = blockIdx.y, key count posp[t pst] + 1
// (pst = 0: posp[0] + t + 1, as attn_merge_b), gate row t (stride ldg), output row t
extern "C" __global__ void __launch_bounds__(256) attn_merge_bs(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, const int * __restrict__ posp, int pst, const float * __restrict__ gate, int ldg, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, int vrot) {
    const int t = blockIdx.y;
    const int total = pst ? posp[(long long) t * pst] + 1 : posp[0] + t + 1;
    merge_impl(po + (long long) t * nsplit * 16 * 256, pml + (long long) t * nsplit * 16 * 2, nsplit, 1, 0, total,
               gate + (long long) t * ldg, ldg, vrot, outf, out16, outq, outd, (long long) t * 4096 + blockIdx.x * 256 + threadIdx.x);
}
// verify batch (fdq layout): token t = blockIdx.y at position posp[0] + t, gate row t (stride ldg), output row t
extern "C" __global__ void __launch_bounds__(256) attn_merge_b(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, const int * __restrict__ posp, const float * __restrict__ gate, int ldg, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, int vrot) {
    const int t = blockIdx.y;
    merge_impl(po + (long long) t * nsplit * 16 * 256, pml + (long long) t * nsplit * 16 * 2, nsplit, 1, 0, posp[0] + t + 1,
               gate + (long long) t * ldg, ldg, vrot, outf, out16, outq, outd, (long long) t * 4096 + blockIdx.x * 256 + threadIdx.x);
}

// ---------------------------------------------------------------- batched attention prep (Q/K RMSNorm, RoPE, KV store)
// qkv rows (stride ld): [Qfull 16 x (q 256 | gate 256) | K 2 x 256 | V 2 x 256]. grid (18, T) x 256: blocks 0..15 q heads
// -> q16 [t][h][256] scaled by qscale; 16..17 kv heads -> K / V caches at position pos0 + t (format flags kq8 / vq8,
// head strides hsk / hsv bytes). krot: K and q rotated by H_256 (only with kq8); vrot: V rotated by H_64 per 64 dims.
// q8_0 store: one wave = 32 consecutive dims = one block, quantised exactly as llama.cpp quantize_f32_q8_0_block.
static __device__ __forceinline__ void q8_store(float x, int8_t * dst, _Float16 * sdst) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    *dst = (int8_t) roundf(x * id);
    if ((threadIdx.x & 31) == 0) *sdst = (_Float16) d;
}
static __device__ __forceinline__ long long v4_off(int j, int d) { return ((long long)((j >> 4) * 16 + (d >> 4)) << 7) + (d & 15) * 8 + ((j & 15) >> 1); }
// q4 V store (OPT-14b): scale d = amax / 7 per 32 dims of the key, n = round(x / d) + 8 in 1..15; the two keys that share a byte are
// written by different tokens, so the nibble is set with atomics on its 32-bit word
static __device__ __forceinline__ void q4_store_v(float x, uint8_t * vh, int pos, int t, int ctx) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 7.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const unsigned n = (unsigned)((int) fminf(fmaxf(roundf(x * id), -7.f), 7.f) + 8);
    const long long off = v4_off(pos, t);
    unsigned * w = (unsigned *)(vh + (off & ~3ll));
    const int sh = 8 * (int)(off & 3) + 4 * (pos & 1);
    atomicAnd(w, ~(0xfu << sh));
    atomicOr(w, n << sh);
    if ((threadIdx.x & 31) == 0) ((_Float16 *)(vh + (long long) ctx * 128))[(long long)(t >> 5) * ctx + pos] = (_Float16) d;
}
extern "C" __global__ void __launch_bounds__(256) attn_prep_b(const float * __restrict__ qkv, int ld, const float * __restrict__ qnw,
        const float * __restrict__ knw, uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ posp,
        int ctx, _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot, long long hsk, long long hsv,
        int kq8, int vq8, int krot, int vrot) {
    constexpr int D = 256, NH = 16;
    __shared__ float sx[D];
    __shared__ float red[32];
    __shared__ float shr[D];
    const int hb = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int pos = posp[0] + tk;
    const float * row = qkv + (long long) tk * ld;
    const bool isq = hb < NH;
    const float x = isq ? row[hb * 2 * D + t] : row[NH * 2 * D + (hb - NH) * D + t];
    const float ss = block_sum<256>(x * x, red);
    const float y = x / sqrtf(ss / D + eps) * (isq ? qnw[t] : knw[t]);
    sx[t] = y;
    __syncthreads();
    float r = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t % half;
        float theta = (float) pos;
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
    }
    if (krot) r = fwht<256>(r, shr);
    if (isq) {
        q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
    } else {
        const int kv = hb - NH;
        uint8_t * kh = kc + kv * hsk;
        if (kq8) q8_store(r, (int8_t *) kh + k_off(pos, t), (_Float16 *)(kh + (long long) ctx * 256) + pos * 8 + (t >> 5));
        else ((_Float16 *) kh)[k_off(pos, t)] = (_Float16) r;
        float v = row[NH * 2 * D + 2 * D + kv * D + t];
        if (vrot) v = fwht<64>(v, shr);
        uint8_t * vh = vc + kv * hsv;
        if (vq8 == 2) q4_store_v(v, vh, pos, t, ctx);
        else if (vq8) q8_store(v, (int8_t *) vh + v_off(pos, t), (_Float16 *)(vh + (long long) ctx * 256) + v_sc_off(pos, t));
        else ((_Float16 *) vh)[v_off(pos, t)] = (_Float16) v;
    }
}

// ---------------------------------------------------------------- batched elementwise
// token embedding rows: x[t] = dequant(W row tok[t]). grid T x 64
template <class T>
static __device__ __forceinline__ void embed_b_impl(const uint8_t * W, const int * tok, float * x) {
    const int g = threadIdx.x, t = blockIdx.x;
    const uint8_t * row = W + (long long) tok[t] * (2048 / T::QK) * T::BYTES;
    float o[32];
    T::deq(row + (g * 32 / T::QK) * T::BYTES, (g * 32 % T::QK) / 32, o);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[(long long) t * 2048 + g * 32 + i] = o[i];
}
extern "C" __global__ void __launch_bounds__(64) embed_b_q6_k(const uint8_t * W, const int * tok, float * x) { embed_b_impl<T_Q6_K>(W, tok, x); }
extern "C" __global__ void __launch_bounds__(64) embed_b_q8_0(const uint8_t * W, const int * tok, float * x) { embed_b_impl<T_Q8_0>(W, tok, x); }

// residual + RMSNorm per token row (2048): x += ya[t] (if ya), or the MoE combine (if yd): x += sum_k wts[t][k] *
// yd[pos_of[t*8+k]] + wts[t][8] * ysh[t]; then hf = norm(x) * nw (f32, optional) and h16 (f16). grid T x 256.
extern "C" __global__ void __launch_bounds__(256) rn_b(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh,
        const float * __restrict__ nw, float * __restrict__ hf, _Float16 * __restrict__ h16, float eps) {
    __shared__ float red[32];
    const int t = threadIdx.x, tk = blockIdx.x;
    float * xr = x + (long long) tk * 2048;
    float v[8];
    float ss = 0.f;
    int po[8]; float wk[9];
    if (yd) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { po[k] = pos_of[tk * 8 + k]; wk[k] = wts[tk * 9 + k]; }
        wk[8] = wts[tk * 9 + 8];
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float a = xr[i];
        if (ya) a += ya[(long long) tk * 2048 + i];
        if (yd) {
#pragma unroll
            for (int k = 0; k < 8; ++k) a += wk[k] * yd[(long long) po[k] * 2048 + i];
            a += wk[8] * ysh[(long long) tk * 2048 + i];
        }
        v[r] = a;
        ss += a * a;
    }
    if (ya || yd) {
#pragma unroll
        for (int r = 0; r < 8; ++r) xr[t + 256 * r] = v[r];
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / 2048 + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        const float y = v[r] * sc * nw[i];
        if (hf) hf[(long long) tk * 2048 + i] = y;
        h16[(long long) tk * 2048 + i] = (_Float16) y;
    }
}

// swiglu: rows of [gate 512 | up 512] (f32) -> f16 [512]. grid (R, 2) x 256; nrows from *nrp if given (MoE: T*8)
extern "C" __global__ void __launch_bounds__(256) swiglu_b(const float * __restrict__ gu, _Float16 * __restrict__ out) {
    const int r = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const float * src = gu + (long long) r * 1024;
    out[(long long) r * 512 + i] = (_Float16)(silu(src[i]) * src[512 + i]);
}

// ---------------------------------------------------------------- MoE routing and token grouping
// per token: softmax over 256 router logits, top-8 (ties: lower index), weights / sum (clamped like llama.cpp);
// wts[t][8] = sigmoid(shared gate logit). Router rows have 257 logits (stride ld). grid T x 256.

// MoE routing of one token by ONE wave, bit-identical to the former 256-thread version (softmax over the 256 router
// logits, top-8 with ties to the lower index, weights / sum clamped like llama.cpp, wts[8] = sigmoid(shared gate)):
// lane l holds the logits of former threads 32w + l (w = 0..7); the sum reproduces block_sum (lane 0's butterfly sum
// of each former wave, added in wave order); max and the (value, index) argmax are order-independent. No barriers.
static __device__ __forceinline__ void route_wave(const float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts) {
    const int lane = threadIdx.x & 31;
    float x[8], p[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) x[w] = logits[32 * w + lane];
    float mx = warp_max(x[0]);
#pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, warp_max(x[w]));
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { p[w] = expf(x[w] - mx); s += lane0(warp_sum(p[w])); }
#pragma unroll
    for (int w = 0; w < 8; ++w) p[w] = p[w] / s;
    float sv = 0.f, ssum = 0.f; int si = 0;
    float svk[8]; int sik[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = p[0]; int idx = lane;
#pragma unroll
        for (int w = 1; w < 8; ++w) if (p[w] > v) { v = p[w]; idx = 32 * w + lane; }   // ties: lower index (w ascending)
        amax_xor<16>(v, idx); amax_xor<8>(v, idx); amax_xor<4>(v, idx); amax_xor<2>(v, idx); amax_xor<1>(v, idx);
        svk[k] = v; sik[k] = idx;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (32 * w + lane == idx) p[w] = -INFINITY;
    }
    (void) sv; (void) si;
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) ssum += svk[k];
        ssum = fmaxf(ssum, 6.103515625e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) { ids[k] = sik[k]; wts[k] = svk[k] / ssum; }
        wts[8] = sigm(logits[256]);
    }
}
// T tokens (router rows stride ld), one wave per token, 8 per workgroup: grid ceil(T/8) x 256
extern "C" __global__ void __launch_bounds__(256) moe_route_b(const float * __restrict__ logits, int ld, int * __restrict__ ids,
        float * __restrict__ wts, int T) {
    const int tk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tk >= T) return;
    route_wave(logits + (long long) tk * ld, ids + tk * 8, wts + tk * 9);
}

// grouping: counts[256] (zeroed by the host) <- number of (token, slot) pairs per expert
extern "C" __global__ void __launch_bounds__(256) moe_count(const int * __restrict__ ids, int n, int * __restrict__ counts) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&counts[ids[i]], 1);
}
// one workgroup: exclusive scan of counts -> cursor (start row of each expert), and the GEMM tile list:
// tiles[3i..] = (expert, first row, rows) for row tiles of bm rows, ntiles[0] = number of tiles
// (counts are reset to 0 for the next use, so the host zeroes them only once)
extern "C" __global__ void __launch_bounds__(256) moe_scan(int * __restrict__ counts, int * __restrict__ cursor,
        int * __restrict__ tiles, int * __restrict__ ntiles, int bm) {
    __shared__ int sc[256], st[256];
    const int e = threadIdx.x;
    const int c = counts[e];
    counts[e] = 0;
    sc[e] = c; st[e] = (c + bm - 1) / bm;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {   // inclusive Hillis-Steele scans
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a; st[e] += b;
        __syncthreads();
    }
    const int row0 = sc[e] - c, nt = (c + bm - 1) / bm, t0 = st[e] - nt;
    cursor[e] = row0;
    for (int i = 0; i < nt; ++i) {
        tiles[3 * (t0 + i)] = e; tiles[3 * (t0 + i) + 1] = row0 + i * bm; tiles[3 * (t0 + i) + 2] = min(bm, c - i * bm);
    }
    if (e == 255) ntiles[0] = st[255];
}
// scatter: pair i = (token i/8, slot i%8) gets a row of its expert's group; sorted_tok[row] = token, pos_of[i] = row
extern "C" __global__ void __launch_bounds__(256) moe_scatter(const int * __restrict__ ids, int n, int * __restrict__ cursor,
        int * __restrict__ sorted_tok, int * __restrict__ pos_of) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int r = atomicAdd(&cursor[ids[i]], 1);
    sorted_tok[r] = i >> 3;
    pos_of[i] = r;
}

// ---------------------------------------------------------------- Gated DeltaNet prefill
// conv over the batch: out[t][c] = silu(sum_{d=0..3} w[c][d] * in(t-3+d)), in(t) = qkvz[t][c] for t >= 0, else the conv
// ring slot of position pos0+t. Channels 0..8191 = q 2048 | k 2048 | v 4096. grid (32, T) x 256.
extern "C" __global__ void __launch_bounds__(256) gdn_conv_b(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, float * __restrict__ out) {
    constexpr int CH = 8192;
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const int pos0 = posp[0];
    const float * w = convw + c * 4;
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 3 + d;
        const float xin = tt >= 0 ? qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * CH + c];
        acc += xin * w[d];
    }
    out[(long long) t * CH + c] = silu(acc);
}
// store the last (up to 3) inputs of the batch into the conv ring (after gdn_conv_b). grid 32 x 256
extern "C" __global__ void __launch_bounds__(256) gdn_ring_b(const float * __restrict__ qkvz, int ld, float * __restrict__ ring,
        const int * __restrict__ posp, int T) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int pos0 = posp[0];
    for (int d = 1; d <= 3 && d <= T; ++d) ring[((pos0 + T - d) & 15) * 8192 + c] = qkvz[(long long)(T - d) * ld + c];
}
// gdn_ring_b over an f16 qkvz (XTX_Q4_F16EPI bit 1): the ring keeps f32 (the f16 values, exactly)
extern "C" __global__ void __launch_bounds__(256) gdn_ring_b_h(const _Float16 * __restrict__ qkvz, int ld, float * __restrict__ ring,
        const int * __restrict__ posp, int T) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int pos0 = posp[0];
    for (int d = 1; d <= 3 && d <= T; ++d) ring[((pos0 + T - d) & 15) * 8192 + c] = (float) qkvz[(long long)(T - d) * ld + c];
}
// L2-normalise q and k per (token, k head), k.q, and the per-(token, v head) decay and beta. grid (T, 16) x 128.
// qn/kn: [T][16][128]; kq [T][16]; eg/beta [T][32] (v heads kh and kh+16 handled by the block of k head kh).
extern "C" __global__ void __launch_bounds__(128) gdn_prep_b(const float * __restrict__ conv, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ eg, float * __restrict__ beta, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, kh = blockIdx.y, i = threadIdx.x;
    const float qv = conv[(long long) t * 8192 + kh * 128 + i];
    const float kv = conv[(long long) t * 8192 + 2048 + kh * 128 + i];
    const float qss = block_sum<128>(qv * qv, red);
    const float kss = block_sum<128>(kv * kv, red);
    const float qq = qv / sqrtf(qss + eps), kk = kv / sqrtf(kss + eps);
    const float d = block_sum<128>(qq * kk, red);
    qn[((long long) t * 16 + kh) * 128 + i] = qq;
    kn[((long long) t * 16 + kh) * 128 + i] = kk;
    if (i == 0) kq[t * 16 + kh] = d;
    if (i < 2) {
        const int h = kh + 16 * i;
        const float al = ab[(long long) t * ldab + h] + dt_bias[h];
        const float sp = al > 20.f ? al : log1pf(expf(al));
        eg[t * 32 + h] = expf(sp * ssm_a[h]);
        beta[t * 32 + h] = sigm(ab[(long long) t * ldab + 32 + h]);
    }
}
// fused conv + silu + L2 norm + gates, one wave per task. Per token 20 waves (block of 640 threads): waves 0..15 =
// k head kh (q and k channels, 4 each per lane: conv, silu, L2-normalise, k.q; lanes 0/1 also compute decay and beta of
// v heads kh and kh+16); waves 16..19 = 1024 v channels each (conv + silu). Outputs qn/kn [T][16][128], kq [T][16],
// v [T][4096], eg/beta [T][32]. Conv inputs before the batch come from the ring (slot = position & 7).
static __device__ __forceinline__ float conv4(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, int pos0, int t, int c) {
    const float4 w = *(const float4 *)(convw + c * 4);
    const float wv[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 3 + d;
        acc += (tt >= 0 ? qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c]) * wv[d];
    }
    return silu(acc);
}
extern "C" __global__ void __launch_bounds__(640) gdn_pre_b(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta, float eps) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = posp[0];
    if (w < 16) {
        const int kh = w;
        float qv[4], kv[4];
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            qv[i] = conv4(qkvz, ld, ring, convw, pos0, t, kh * 128 + d);
            kv[i] = conv4(qkvz, ld, ring, convw, pos0, t, 2048 + kh * 128 + d);
            qs += qv[i] * qv[i]; ks += kv[i] * kv[i];
        }
        qs = warp_sum(qs); ks = warp_sum(ks);
        const float qr = 1.f / sqrtf(qs + eps), kr = 1.f / sqrtf(ks + eps);
        float dqk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            const float a = qv[i] * qr, b = kv[i] * kr;
            qn[((long long) t * 16 + kh) * 128 + d] = a;
            kn[((long long) t * 16 + kh) * 128 + d] = b;
            dqk += a * b;
        }
        dqk = warp_sum(dqk);
        if (lane == 0) kq[t * 16 + kh] = dqk;
        if (lane < 2) {
            const int h = kh + 16 * lane;
            const float al = ab[(long long) t * ldab + h] + dt_bias[h];
            const float sp = al > 20.f ? al : log1pf(expf(al));
            eg[t * 32 + h] = expf(sp * ssm_a[h]);
            beta[t * 32 + h] = sigm(ab[(long long) t * ldab + 32 + h]);
        }
    } else {
        const int c0 = (w - 16) * 1024;
        for (int i = lane; i < 1024; i += 32) vout[(long long) t * 4096 + c0 + i] = conv4(qkvz, ld, ring, convw, pos0, t, 4096 + c0 + i);
    }
}
// gdn_pre_b over an f16 qkvz (XTX_Q4_F16EPI bit 1): a copy with the f16 values widened to f32 (same arithmetic)
static __device__ __forceinline__ float conv4h(const _Float16 * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, int pos0, int t, int c) {
    const float4 w = *(const float4 *)(convw + c * 4);
    const float wv[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 3 + d;
        acc += (tt >= 0 ? (float) qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c]) * wv[d];
    }
    return silu(acc);
}
extern "C" __global__ void __launch_bounds__(640) gdn_pre_b_h(const _Float16 * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta, float eps) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = posp[0];
    if (w < 16) {
        const int kh = w;
        float qv[4], kv[4];
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            qv[i] = conv4h(qkvz, ld, ring, convw, pos0, t, kh * 128 + d);
            kv[i] = conv4h(qkvz, ld, ring, convw, pos0, t, 2048 + kh * 128 + d);
            qs += qv[i] * qv[i]; ks += kv[i] * kv[i];
        }
        qs = warp_sum(qs); ks = warp_sum(ks);
        const float qr = 1.f / sqrtf(qs + eps), kr = 1.f / sqrtf(ks + eps);
        float dqk = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            const float a = qv[i] * qr, b = kv[i] * kr;
            qn[((long long) t * 16 + kh) * 128 + d] = a;
            kn[((long long) t * 16 + kh) * 128 + d] = b;
            dqk += a * b;
        }
        dqk = warp_sum(dqk);
        if (lane == 0) kq[t * 16 + kh] = dqk;
        if (lane < 2) {
            const int h = kh + 16 * lane;
            const float al = ab[(long long) t * ldab + h] + dt_bias[h];
            const float sp = al > 20.f ? al : log1pf(expf(al));
            eg[t * 32 + h] = expf(sp * ssm_a[h]);
            beta[t * 32 + h] = sigm(ab[(long long) t * ldab + 32 + h]);
        }
    } else {
        const int c0 = (w - 16) * 1024;
        for (int i = lane; i < 1024; i += 32) vout[(long long) t * 4096 + c0 + i] = conv4h(qkvz, ld, ring, convw, pos0, t, 4096 + c0 + i);
    }
}
// sequential delta rule over the batch. grid (32 v heads, 4 row blocks) x 256: thread -> state row j = 32*blockIdx.y +
// tid/8 (column j of S), 16 consecutive i values (tid%8). state[h][j][i] f32 as in the decode kernel.
// o[t][h][j] = (eg*S_j.q + delta*(k.q)) / sqrt(128) with delta = (v_j - eg*S_j.k) * beta, S_j <- eg*S_j + delta*k.
// Software pipelined: the operands of token t+1 are loaded (second register set, loop unrolled by 2) while token t
// is computed, so the per-token latency is the arithmetic, not the L2 round trip.
struct GOps { float4 k[4], q[4]; float v, g, b, kq; };
static __device__ __forceinline__ void gdn_ld(GOps & r, const float * qn, const float * kn, const float * kq, const float * v,
        const float * eg, const float * beta, int t, int h, int kh, int j, int sub) {
    const float4 * kp = (const float4 *)(kn + ((long long) t * 16 + kh) * 128 + sub * 16);
    const float4 * qp = (const float4 *)(qn + ((long long) t * 16 + kh) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) { r.k[i] = kp[i]; r.q[i] = qp[i]; }
    r.v = v[(long long) t * 4096 + h * 128 + j];
    r.g = eg[t * 32 + h]; r.b = beta[t * 32 + h]; r.kq = kq[t * 16 + kh];
}
static __device__ __forceinline__ float gdn_tok(const GOps & r, float * s) {
    const float * k = (const float *) r.k; const float * q = (const float *) r.q;
    float pk[4] = {}, pq[4] = {};   // 4 independent partial sums: shorter dependency chain
#pragma unroll
    for (int i = 0; i < 16; ++i) { pk[i & 3] += s[i] * k[i]; pq[i & 3] += s[i] * q[i]; }
    float dk = (pk[0] + pk[1]) + (pk[2] + pk[3]), dq = (pq[0] + pq[1]) + (pq[2] + pq[3]);
    dk += xshf<1>(dk); dq += xshf<1>(dq); dk += xshf<2>(dk); dq += xshf<2>(dq); dk += xshf<4>(dk); dq += xshf<4>(dq);
    const float delta = (r.v - r.g * dk) * r.b;
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = r.g * s[i] + k[i] * delta;
    return (r.g * dq + delta * r.kq) * 0.08838834764831845f; // 1/sqrt(128)
}
extern "C" __global__ void __launch_bounds__(256) gdn_scan_b(const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ kq, const float * __restrict__ v, const float * __restrict__ eg, const float * __restrict__ beta,
        float * __restrict__ state, const int * __restrict__ par, long long slot_stride, int T, float * __restrict__ o) {
    const int h = blockIdx.x, kh = h % 16, tid = threadIdx.x;
    state += par[0] * slot_stride;
    const int j = blockIdx.y * 32 + (tid >> 3), sub = tid & 7;
    float * st = state + ((long long) h * 128 + j) * 128 + sub * 16;
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float4 x = ((const float4 *) st)[i]; s[4*i] = x.x; s[4*i+1] = x.y; s[4*i+2] = x.z; s[4*i+3] = x.w; }
    GOps ra, rb;
    gdn_ld(ra, qn, kn, kq, v, eg, beta, 0, h, kh, j, sub);
    for (int t = 0; t < T; t += 2) {
        if (t + 1 < T) gdn_ld(rb, qn, kn, kq, v, eg, beta, t + 1, h, kh, j, sub);
        const float oa = gdn_tok(ra, s);
        if (sub == 0) o[((long long) t * 32 + h) * 128 + j] = oa;
        if (t + 1 >= T) break;
        if (t + 2 < T) gdn_ld(ra, qn, kn, kq, v, eg, beta, t + 2, h, kh, j, sub);
        const float ob = gdn_tok(rb, s);
        if (sub == 0) o[((long long)(t + 1) * 32 + h) * 128 + j] = ob;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ((float4 *) st)[i] = make_float4(s[4*i], s[4*i+1], s[4*i+2], s[4*i+3]);
}
// ---------------------------------------------------------------------------------------------------------------
// Chunked ("WY") gated delta rule on WMMA f16 (default for batches of >= 64 tokens, XTX_GDN_CHUNK=0 selects gdn_scan_b; NOT bit-identical to gdn_scan_b: f16 operands,
// another summation order). Same arguments and launch as gdn_scan_b (grid 32 x 4, 256 threads).
// Chunk of C = 32 tokens, g_t decay, gam_t = prod_{s<=t} g_s (cum = log gam), beta_t, S0 = state at the chunk start:
//   (I + L) D = diag(beta) (V - diag(gam) K S0^T),  L[s][r] = beta_s (gam_s/gam_r) (k_s.k_r)  (r < s)   [d'_s = D row s]
//   O = diag(gam) Q S0^T + M D,                      M[t][s] = (gam_t/gam_s) (q_t.k_s)          (s <= t)
//   S_new = gam_C S0 + sum_s (gam_C/gam_s) d'_s k_s^T
// All ratios are <= 1 (computed as exp(cum_t - cum_s)), so nothing under- or overflows. The block (head h, 32 state rows
// j) keeps its f32 state as WMMA accumulators (wave w owns the 16 columns i of tile w) and a f16 copy in LDS for the two
// state products K S^T and Q S^T. The triangular solve is done in 16 x 16 blocks (f32 inverses of the two diagonal blocks, then WMMA). Tokens beyond T are
// padded with k = q = v = 0, g = 1, beta = 0 (no effect on the state).
#define GC 32
#define GKP 136   // halves per LDS row of K / Q / S (128 + 8: no bank conflicts for the b128 fragment loads)
#define GSP 40    // halves per LDS row of K^T / M / D (32 + 8)
#define GFP 36    // floats per LDS row of the 32 x 32 f32 tiles
extern "C" __global__ void __launch_bounds__(256) gdn_scan_c(const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ kq, const float * __restrict__ v, const float * __restrict__ eg, const float * __restrict__ beta,
        float * __restrict__ state, const int * __restrict__ par, long long slot_stride, int T, float * __restrict__ o) {
    __shared__ _Float16 Ks[GC * GKP], Qs[GC * GKP], S16[32 * GKP], M16[GC * GSP], D16[32 * GSP], Dc16[32 * GSP];
    __shared__ float Gk[GC * GFP], Pm[16 * GFP];
    __shared__ float cum[GC], gam[GC], bet[GC], kqs[GC];
    const int h = blockIdx.x, kh = h & 15, jb = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int lc = lane & 15, hf = lane >> 4;
    state += par[0] * slot_stride;
    float * sg = state + ((long long) h * 128 + jb * 32) * 128;      // [32 j][128 i]
    f32x8 as[2];
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            as[jt][e] = sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc];
            S16[(jt * 16 + 2 * e + hf) * GKP + w * 16 + lc] = (_Float16) as[jt][e];
        }
    // global loads of a chunk into registers (a version that issued them one chunk ahead spilled registers and was slower)
    float4 kv[4], qv[4];
    float sg_g = 1.f, sg_b = 0.f, sg_kq = 0.f;
    auto gload = [&](const int c0) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
            kv[r] = qv[r] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) { kv[r] = *(const float4 *)(kn + ((long long) t * 16 + kh) * 128 + c); qv[r] = *(const float4 *)(qn + ((long long) t * 16 + kh) * 128 + c); }
        }
        const int t = c0 + (tid & 31);
        sg_g = 1.f; sg_b = 0.f; sg_kq = 0.f;
        if (t < T) { sg_g = eg[t * 32 + h]; sg_b = beta[t * 32 + h]; sg_kq = kq[t * 16 + kh]; }
    };
    for (int c0 = 0; c0 < T; c0 += GC) {
        __syncthreads();   // S16 of the last chunk written; every reader of the last chunk's LDS tiles is done
        gload(c0);
        // ---- store the chunk (K, Q as f16, K also transposed, V, scalars, decay prefix sum)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4;
            Ks[s * GKP + c] = (_Float16) kv[r].x; Ks[s * GKP + c + 1] = (_Float16) kv[r].y; Ks[s * GKP + c + 2] = (_Float16) kv[r].z; Ks[s * GKP + c + 3] = (_Float16) kv[r].w;
            Qs[s * GKP + c] = (_Float16) qv[r].x; Qs[s * GKP + c + 1] = (_Float16) qv[r].y; Qs[s * GKP + c + 2] = (_Float16) qv[r].z; Qs[s * GKP + c + 3] = (_Float16) qv[r].w;
        }
        if (tid < 32) {
            float l = logf(fmaxf(sg_g, 1e-30f));
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) { const float x = __shfl_up(l, off, 32); if (lane >= off) l += x; }
            cum[tid] = l; gam[tid] = expf(l); bet[tid] = sg_b; kqs[tid] = sg_kq;
        }
        __syncthreads();
        // ---- products with WMMA: jobs 0-3 K K^T (-> L, f32), 4-7 Q K^T (-> M, f16), 8-11 K S^T (-> rhs), 12-15 Q S^T (R, kept in
        // registers by waves 4-7). rhs[s][j] = beta_s (v_sj - gam_s (K S^T)[s][j]); the rows s < 16 also go to D16[j][s] (f16).
        f32x8 R = {};
        for (int job = w; job < 16; job += 8) {
            const int kind = job >> 2, tl = job & 3, tt = tl >> 1, tj = tl & 1;
            const _Float16 * Ap = ((kind & 1) ? Qs : Ks) + (tt * 16 + lc) * GKP;
            const _Float16 * Bp = (kind < 2 ? Ks : S16) + (tj * 16 + lc) * GKP;
            f32x8 acc = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) acc = wmma(frag_x16f(Ap + ks * 16), frag_x16f(Bp + ks * 16), acc);
            if (kind == 3) { R = acc; continue; }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = tt * 16 + 2 * e + hf, c = tj * 16 + lc;
                if (kind == 0) Gk[t * GFP + c] = c < t ? bet[t] * expf(cum[t] - cum[c]) * acc[e] : 0.f;
                else if (kind == 1) M16[t * GSP + c] = (_Float16)(c < t ? expf(cum[t] - cum[c]) * acc[e] : c == t ? kqs[t] : 0.f);
                else {
                    const float vx = c0 + t < T ? v[(long long)(c0 + t) * 4096 + h * 128 + jb * 32 + c] : 0.f;
                    const float rhs = bet[t] * (vx - gam[t] * acc[e]);
                    if (t >= 16) Pm[(t - 16) * GFP + c] = rhs;
                    if (t < 16) D16[c * GSP + t] = (_Float16) rhs;
                }
            }
        }
        __syncthreads();
        // ---- (I + L) D = rhs in 16 x 16 blocks: D1 = T11 rhs1, D2 = T22 (rhs2 - L21 D1), T = the inverses of the two diagonal
        // blocks (f32 forward substitution, wave 0: lane = (block, column)); Ln = -L21 as f16 (in the dead Ks tile), T in the dead Qs tile
        _Float16 * const Tm = Qs, * const Ln = Qs + GC * GSP;
        if (w == 0) {
            const int b0 = (lane >> 4) * 16, cc = lane & 15;
            float t[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float a0 = r == cc ? 1.f : 0.f, a1 = 0.f;
#pragma unroll
                for (int q = 0; q < r; q += 2) { a0 -= Gk[(b0 + r) * GFP + b0 + q] * t[q]; if (q + 1 < r) a1 -= Gk[(b0 + r) * GFP + b0 + q + 1] * t[q + 1]; }
                t[r] = a0 + a1;
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) Tm[(b0 + r) * GSP + b0 + cc] = (_Float16) t[r];
        } else {
            for (int idx = tid - 32; idx < 256; idx += 224) Ln[(16 + (idx >> 4)) * GSP + (idx & 15)] = (_Float16)(-Gk[(16 + (idx >> 4)) * GFP + (idx & 15)]);
        }
        __syncthreads();
        const float gC = cum[GC - 1];
        if (w < 2) {                                  // D1 = T11 rhs1
            f32x8 d = {};
            d = wmma(frag_x16f(Tm + lc * GSP), frag_x16f(D16 + (w * 16 + lc) * GSP), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int sr = 2 * e + hf, j = w * 16 + lc;
                D16[j * GSP + sr] = (_Float16) d[e];
                Dc16[j * GSP + sr] = (_Float16)(expf(gC - cum[sr]) * d[e]);
            }
        }
        __syncthreads();
        if (w >= 2 && w < 4) {                        // rhs2 - L21 D1
            const int jt = w - 2;
            f32x8 d;
#pragma unroll
            for (int e = 0; e < 8; ++e) d[e] = Pm[(2 * e + hf) * GFP + jt * 16 + lc];
            d = wmma(frag_x16f(Ln + (16 + lc) * GSP), frag_x16f(D16 + (jt * 16 + lc) * GSP), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) D16[(jt * 16 + lc) * GSP + 16 + 2 * e + hf] = (_Float16) d[e];
        }
        __syncthreads();
        if (w >= 2 && w < 4) {                        // D2 = T22 (rhs2 - L21 D1)
            const int jt = w - 2;
            f32x8 d = {};
            d = wmma(frag_x16f(Tm + (16 + lc) * GSP + 16), frag_x16f(D16 + (jt * 16 + lc) * GSP + 16), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int sr = 16 + 2 * e + hf, j = jt * 16 + lc;
                D16[j * GSP + sr] = (_Float16) d[e];
                Dc16[j * GSP + sr] = (_Float16)(expf(gC - cum[sr]) * d[e]);
            }
        }
        __syncthreads();
        // ---- outputs (waves 4-7: tile tl = w - 4) and the state update (every wave: columns i of tile w, both j tiles)
        if (w >= 4) {
            const int tl = w - 4, tt = tl >> 1, tj = tl & 1;
            f32x8 oo = R;
#pragma unroll
            for (int e = 0; e < 8; ++e) oo[e] = R[e] * gam[tt * 16 + 2 * e + hf];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                oo = wmma(frag_x16f(M16 + (tt * 16 + lc) * GSP + ks * 16), frag_x16f(D16 + (tj * 16 + lc) * GSP + ks * 16), oo);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = c0 + tt * 16 + 2 * e + hf;
                if (t < T) o[((long long) t * 32 + h) * 128 + jb * 32 + tj * 16 + lc] = oo[e] * 0.08838834764831845f;
            }
        }
        {
            const float gCm = gam[GC - 1];
            h16x16 kt[2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int k = 0; k < 16; ++k) kt[ks][k] = Ks[(ks * 16 + k) * GKP + w * 16 + lc];
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                f32x8 a = as[jt];
#pragma unroll
                for (int e = 0; e < 8; ++e) a[e] *= gCm;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    a = wmma(frag_x16f(Dc16 + (jt * 16 + lc) * GSP + ks * 16), kt[ks], a);
                as[jt] = a;
#pragma unroll
                for (int e = 0; e < 8; ++e) S16[(jt * 16 + 2 * e + hf) * GKP + w * 16 + lc] = (_Float16) a[e];
            }
        }
    }
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc] = as[jt][e];
}
// gated RMSNorm per (token, v head), one wave each (8 per block): y = o / rms(o) * normw * silu(z) -> f16 [T][4096].
// z = qkvz[t][8192 + h*128 + i]. grid ceil(T*32/8) x 256
extern "C" __global__ void __launch_bounds__(256) gdn_out_b(const float * __restrict__ o, const float * __restrict__ qkvz, int ld,
        const float * __restrict__ normw, _Float16 * __restrict__ out, float eps, int T) {
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= T * 32) return;
    const int t = u >> 5, h = u & 31;
    const float4 ov = *(const float4 *)(o + (long long) u * 128 + lane * 4);
    const float ss = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float r = 1.f / sqrtf(ss / 128 + eps);
    const float4 z = *(const float4 *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4);
    const float4 nw = *(const float4 *)(normw + lane * 4);
    h16x8 dummy; (void) dummy;
    _Float16 * dst = out + (long long) t * 4096 + h * 128 + lane * 4;
    dst[0] = (_Float16)(ov.x * r * nw.x * silu(z.x)); dst[1] = (_Float16)(ov.y * r * nw.y * silu(z.y));
    dst[2] = (_Float16)(ov.z * r * nw.z * silu(z.z)); dst[3] = (_Float16)(ov.w * r * nw.w * silu(z.w));
}

// copy one f32 row (n values) and set pos/tok scalars for the decode tail after a prefill. grid 1 x 256
extern "C" __global__ void __launch_bounds__(256) copy_row(const float * __restrict__ src, float * __restrict__ dst, int n,
        int * __restrict__ pos, int newpos) {
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = src[i];
    if (threadIdx.x == 0 && pos) pos[0] = newpos;
}

// ==================================================================== int8 WMMA path for the Q8_0 GEMMs (XTX_Q4_Q8I8, opt-in, NOT bit-identical)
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
#define GEMM_I8_ARGS const uint8_t * W, int K, const int8_t * Xq, const float * Xd
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m64_i8(GEMM_I8_ARGS, float * Y, int ldy, int M) { gemm_i8_impl<64, false>(W, K, Xq, Xd, Y, ldy, M, nullptr); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m128_i8(GEMM_I8_ARGS, float * Y, int ldy, int M) { gemm_i8_impl<128, false>(W, K, Xq, Xd, Y, ldy, M, nullptr); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m64_sw_i8(GEMM_I8_ARGS, _Float16 * Y, int ldy, int M) { gemm_i8_impl<64, true>(W, K, Xq, Xd, nullptr, ldy, M, Y); }
extern "C" __global__ void __launch_bounds__(256) gemm_q8_0_m128_sw_i8(GEMM_I8_ARGS, _Float16 * Y, int ldy, int M) { gemm_i8_impl<128, true>(W, K, Xq, Xd, nullptr, ldy, M, Y); }
// WMMA issue-rate probe (`xtx wmma-rate`): every wave runs `iters` rounds of 8 independent WMMA chains on register operands.
// mode 0 f16 (v_wmma_f32_16x16x16_f16), 1 iu8 (v_wmma_i32_16x16x16_iu8), 2 iu4 (v_wmma_i32_16x16x16_iu4); 16 x 16 x 16 per instruction.
template <int MODE>
static __device__ __forceinline__ void wmma_rate_impl(const uint32_t * __restrict__ in, int iters, uint32_t * __restrict__ out) {
    const int lane = threadIdx.x & 31;
    uint32_t s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = in[(lane + i) & 31];
    if constexpr (MODE == 0) {
        h16x16 a, b;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const h2v x = uh(s[i]); a[2 * i] = x[0]; a[2 * i + 1] = x[1]; b[2 * i] = x[1]; b[2 * i + 1] = x[0]; }
        f32x8 c[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) c[q] = f32x8{};
        for (int it = 0; it < iters; ++it)
#pragma unroll
            for (int q = 0; q < 8; ++q) c[q] = wmma(a, b, c[q]);
        float t = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int v = 0; v < 8; ++v) t += c[q][v];
        if (t == 1.2345f) out[threadIdx.x] = 1;
    } else {
        i32x8v c[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) c[q] = i32x8v{};
        if constexpr (MODE == 1) {
            const i32x4v a = {(int) s[0], (int) s[1], (int) s[2], (int) s[3]}, b = {(int) s[4], (int) s[5], (int) s[6], (int) s[7]};
            for (int it = 0; it < iters; ++it)
#pragma unroll
                for (int q = 0; q < 8; ++q) c[q] = wmma_i8(a, b, c[q]);
        } else {
            const i32x2v a = {(int) s[0], (int) s[1]}, b = {(int) s[2], (int) s[3]};
            for (int it = 0; it < iters; ++it)
#pragma unroll
                for (int q = 0; q < 8; ++q) c[q] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c[q], false);
        }
        int t = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int v = 0; v < 8; ++v) t += c[q][v];
        if (t == 12345) out[threadIdx.x] = 1;
    }
}
extern "C" __global__ void __launch_bounds__(256) wmma_rate_f16(const uint32_t * in, int iters, uint32_t * out) { wmma_rate_impl<0>(in, iters, out); }
extern "C" __global__ void __launch_bounds__(256) wmma_rate_iu8(const uint32_t * in, int iters, uint32_t * out) { wmma_rate_impl<1>(in, iters, out); }
extern "C" __global__ void __launch_bounds__(256) wmma_rate_iu4(const uint32_t * in, int iters, uint32_t * out) { wmma_rate_impl<2>(in, iters, out); }

// ==================================================================== f16 GEMM outputs for DRAM-bound consumers (XTX_Q4_F16EPI, opt-in, NOT bit-identical)
// Copies of the q4.hip prefill kernels (same expressions, same order) that read the GEMM output as f16 instead of f32:
//   bit 1: GDN qkvz projection [T][12288] -> gdn_pre_b_h / gdn_ring_b_h (above) + q4b_gdn_out_h (z)
//   bit 2: hc gate [T][8192] (hc up GEMM) -> q4b_mix4_h
//   bit 4: MoE routed down rows yd [T*8][2048] + shared down ysh [T][2048] -> q4b_hc_pre4w_h
// The only numerical change: each stored value is the f32 GEMM result rounded once to f16 (relative error <= 2^-11).
#define Q4P_D 2048
#define Q4P_HC 4
#define Q4P_LI 384
// = q4b_gdn_out with z from an f16 qkvz. grid ceil(T*32/8) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_gdn_out_h(const float * __restrict__ o, const _Float16 * __restrict__ qkvz, int ld,
        const float * __restrict__ normw, _Float16 * __restrict__ out, float eps, int T) {
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= T * 32) return;
    const int t = u >> 5, h = u & 31;
    const float4 ov = *(const float4 *)(o + (long long) u * 128 + lane * 4);
    const float ss = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float r = 1.f / sqrtf(ss / 128 + eps);
    const h2v z01 = *(const h2v *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4);
    const h2v z23 = *(const h2v *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4 + 2);
    const float4 z = make_float4((float) z01[0], (float) z01[1], (float) z23[0], (float) z23[1]);
    const float4 nw = *(const float4 *)(normw + lane * 4);
    _Float16 * dst = out + (long long) t * 4096 + h * 128 + lane * 4;
    dst[0] = (_Float16)(ov.x * r * nw.x * sigm(z.x)); dst[1] = (_Float16)(ov.y * r * nw.y * sigm(z.y));
    dst[2] = (_Float16)(ov.z * r * nw.z * sigm(z.z)); dst[3] = (_Float16)(ov.w * r * nw.w * sigm(z.w));
}
// = q4b_mix4 with an f16 gate. grid T x 256
extern "C" __global__ void __launch_bounds__(256) q4b_mix4_h(const float * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const _Float16 * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    const int t = blockIdx.x;
    const float * Rt = R + (long long) t * Q4P_HC * Q4P_D;
    const _Float16 * gt = gate + (long long) t * Q4P_HC * Q4P_D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 256 + threadIdx.x;
        float m = Rt[d] * scs[t * Q4P_HC] * nw[d] * sigm((float) gt[d]);
#pragma unroll
        for (int s = 1; s < Q4P_HC; ++s) m += Rt[s * Q4P_D + d] * scs[t * Q4P_HC + s] * nw[s * Q4P_D + d] * sigm((float) gt[s * Q4P_D + d]);
        m *= 1.f / Q4P_HC;
        mf[(long long) t * Q4P_D + d] = m;
        m16[(long long) t * Q4P_D + d] = (_Float16) m;
    }
}
// = q4b_hc_pre4w with f16 yd / ysh (mode 9 reads them; modes 0 / 1 as q4b_hc_pre4w). grid T x 1024
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4w_h(float * __restrict__ R, int mode, const float * __restrict__ ya,
        const _Float16 * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const _Float16 * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    float * Rs = R + (long long) t * Q4P_HC * Q4P_D + s * Q4P_D;
    int po[8]; float wk[9];
    if (mode == 9) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { po[k] = pos_of[t * 8 + k]; wk[k] = wts[t * 9 + k]; }
        wk[8] = wts[t * 9 + 8];
    }
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * Q4P_LI + 256 + s] * (1.f / Q4P_HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (mode == 1) a += ya[(long long) t * Q4P_D + i] * ws;
        else if (mode == 9) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) o += wk[k] * (float) yd[(long long) po[k] * Q4P_D + i];
            o += wk[8] * (float) ysh[(long long) t * Q4P_D + i];
            a += o * ws;
        }
        v[r] = a;
        ss += a * a;
    }
    if (mode != 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) Rs[tid + 256 * r] = v[r];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[8 * s + i];
    const float sc = 1.f / sqrtf(sum / Q4P_D + eps);
    if (tid == 0) scs[t * Q4P_HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * Q4P_D + tid + 256 * r;
        xn16[(long long) t * Q4P_HC * Q4P_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}
