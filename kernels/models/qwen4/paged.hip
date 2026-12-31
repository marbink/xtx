// Paged KV + QSA Indexer kernels for xtx (`XTX_Q4_PAGED_KV=1`).
// Page geometry: PAGE_TOKENS = 64 (= 16 QSA 4-key pools = 4 x 16-key KV tiles).
// Bit-for-bit identical arithmetic to kernels/prefill.hip, kernels/q4.hip, and kernels/big4.hip.
#include "lib/qtypes.h"

#define IDX_D 128
#define IDX_H 4
#define IDXR_RING 16
#define IDXR_MASK (IDXR_RING - 1)
#define Q4_SEL_R 64
#define Q4_SEL_W (Q4_SEL_R * 1024 / 32)
#define SCSEL_NP 8
#define SCSEL_SPINS (1u << 22)

typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 h16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2v __attribute__((ext_vector_type(2)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ int pg_pos(const int * __restrict__ bt, int pos) {
    return (bt[pos >> 6] << 6) | (pos & 63);
}
static __device__ __forceinline__ int pg_pool(const int * __restrict__ bt, int p) {
    return (bt[p >> 4] << 4) | (p & 15);
}

// rotary position of pair i of the token at `pos`: the words below the page table (kvpool.rs, `rope_word`): t | dy << 18 | dx << 25.
// Text has dy = dx = 0 and t = its text position; the pairs take t, y, x in turn (interleaved M-RoPE, sections 11 / 11 / 10).
static __device__ __forceinline__ int pg_rope(const int * __restrict__ bt, int pos, int i) {
    const unsigned w = (unsigned) bt[-1 - pos];
    const int a = i % 3;
    return (int)(w & 0x3ffffu) + (a == 1 ? (int)((w >> 18) & 127u) : a == 2 ? (int)(w >> 25) : 0);
}

static __device__ __forceinline__ long long k_off(int j, int d) {
    return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((j & 3) << 4) + (d & 15);
}
static __device__ __forceinline__ long long v_off(int j, int d) {
    return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((d & 15) << 2) + (j & 3);
}
static __device__ __forceinline__ long long v_sc_off(int j, int d) {
    return ((long long)(j >> 2) << 5) + ((d >> 5) << 2) + (j & 3);
}

static __device__ __forceinline__ f32x8 wmma(const h16x16 & a, const h16x16 & b, const f32x8 & c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
template <int O> static __device__ __forceinline__ int xshf(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(v, v, 0x160 + O, 0xf, 0xf, false);
}
template <int O> static __device__ __forceinline__ float xshf(float v) { return __int_as_float(xshf<O>(__float_as_int(v))); }
static __device__ __forceinline__ float warp_sum(float v) {
    v += xshf<16>(v); v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
    return v;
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
static __device__ __forceinline__ uint32_t hu(h2v v) { return __builtin_bit_cast(uint32_t, v); }

static __device__ __forceinline__ float group128_sum(float v, float * red) {
    v = warp_sum(v);
    const int w = (threadIdx.x >> 5) & 3, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}
static __device__ __forceinline__ float idx_rope(float y, float * sx, int d, int pos, float theta_scale, int n_rot, const int * __restrict__ bt) {
    sx[d] = y;
    __syncthreads();
    float r = y;
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d % half;
        float theta = (float) pg_rope(bt, pos, i);
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = d < half ? sx[d] * c - sx[d + half] * s : sx[d - half] * s + sx[d] * c;
    }
    return r;
}

template <int N>
static __device__ __forceinline__ float fwht(float v, float * sh) {
    const int t = threadIdx.x;
    { float o;
      if constexpr (N > 1)  { o = xshf<1>(v);  v = (t & 1)  ? o - v : v + o; }
      if constexpr (N > 2)  { o = xshf<2>(v);  v = (t & 2)  ? o - v : v + o; }
      if constexpr (N > 4)  { o = xshf<4>(v);  v = (t & 4)  ? o - v : v + o; }
      if constexpr (N > 8)  { o = xshf<8>(v);  v = (t & 8)  ? o - v : v + o; }
      if constexpr (N > 16) { o = xshf<16>(v); v = (t & 16) ? o - v : v + o; } }
#pragma unroll
    for (int s = 32; s < N; s <<= 1) {
        __syncthreads(); sh[t] = v; __syncthreads();
        const float o = sh[t ^ s];
        v = (t & s) ? o - v : v + o;
    }
    return v * (N == 256 ? 0.0625f : N == 64 ? 0.125f : 1.f / sqrtf((float) N));
}

static __device__ __forceinline__ void q8_store(float x, int8_t * dst, _Float16 * sdst) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    *dst = (int8_t) roundf(x * id);
    if ((threadIdx.x & 31) == 0) *sdst = (_Float16) d;
}

static __device__ __forceinline__ void i8x4_to_h(uint32_t x, h2 & a, h2 & b) {
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, y, 0x04010400u);
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, y, 0x04030402u);
    const h2 off = {(_Float16) 1152.f, (_Float16) 1152.f};
    a = __builtin_bit_cast(h2, lo) - off;
    b = __builtin_bit_cast(h2, hi) - off;
}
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
static __device__ __forceinline__ h16x16 frag_x16(const _Float16 * p, int hi) { return frag_mine(*(const uint4 *)(p + hi * 8), hi); }
static __device__ __forceinline__ h16x16 frag_x16f(const _Float16 * p) {
    struct U8 { uint4 a, b; } u{*(const uint4 *)p, *(const uint4 *)(p + 8)};
    return __builtin_bit_cast(h16x16, u);
}
static __device__ __forceinline__ h16x16 frag_k8(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    const int pk = kt * 4 + (col >> 2), ki = col & 3;
    const uint2 q = *(const uint2 *)(kc + ((long long) pk << 10) + (dt << 6) + (ki << 4) + hi * 8);
    const _Float16 s = ((const _Float16 *)(kc + (long long) ctx * 256))[(kt * 16 + col) * 8 + (dt >> 1)];
    return frag_mine(deq8s(q, s), hi);
}
static __device__ __forceinline__ h16x16 frag_v8(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    const int pA = kt * 4 + 2 * hi, pB = pA + 1;
    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
    const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + ((dt >> 1) << 2));
    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + ((dt >> 1) << 2));
    return frag_mine(deq8(make_uint2(pa, pb), make_uint4(sa.x, sa.y, sbv.x, sbv.y)), hi);
}
template <bool Q8, bool FR = false>
static __device__ __forceinline__ h16x16 frag_k2(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (Q8) return frag_k8(kc, ctx, kt, dt, col, hi);
    else if constexpr (FR) return frag_x16f((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4));
    else return frag_x16((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4), hi);
}
template <bool VQ>
static __device__ __forceinline__ h16x16 frag_v2(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (VQ) return frag_v8(vc, ctx, kt, dt, col, hi);
    else {
        const int pA = kt * 4 + 2 * hi, pB = pA + 1;
        const uint2 pa = *(const uint2 *)((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
        const uint2 pb = *(const uint2 *)((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
        return frag_mine(make_uint4(pa.x, pa.y, pb.x, pb.y), hi);
    }
}
static __device__ __forceinline__ h16x16 vmask(h16x16 a, int r) {
    struct U8 { uint4 x, y; } u = __builtin_bit_cast(U8, a);
    uint32_t * d = (uint32_t *) &u;
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = 2 * i > r ? 0u : (2 * i + 1 > r ? d[i] & 0xFFFFu : d[i]);
    return __builtin_bit_cast(h16x16, u);
}
static __device__ __forceinline__ int fa_span(int total, int nsplit) {
    int span = (total + nsplit - 1) / nsplit;
    span = (span + 63) & ~63;
    return span;
}

// ============================================================================
// 1. Batched Attention Prep & Indexer Pool Write (Paged)
// ============================================================================

extern "C" __global__ void __launch_bounds__(256) attn_prep_b_paged(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ posp,
        int ctx, _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot,
        long long hsk, long long hsv, int kq8, int vq8, int krot, int vrot, const int * __restrict__ bt) {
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
        float theta = (float) pg_rope(bt, pos, i);
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
    }
    if (krot) r = fwht<256>(r, shr);
    if (isq) {
        q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
    } else {
        const int ppos = pg_pos(bt, pos);
        const int kv = hb - NH;
        uint8_t * kh = kc + kv * hsk;
        if (kq8) q8_store(r, (int8_t *) kh + k_off(ppos, t), (_Float16 *)(kh + (long long) ctx * 256) + (long long) ppos * 8 + (t >> 5));
        else ((_Float16 *) kh)[k_off(ppos, t)] = (_Float16) r;
        float v = row[NH * 2 * D + 2 * D + kv * D + t];
        if (vrot) v = fwht<64>(v, shr);
        uint8_t * vh = vc + kv * hsv;
        if (vq8) q8_store(v, (int8_t *) vh + v_off(ppos, t), (_Float16 *)(vh + (long long) ctx * 256) + v_sc_off(ppos, t));
        else ((_Float16 *) vh)[v_off(ppos, t)] = (_Float16) v;
    }
}

extern "C" __global__ void __launch_bounds__(128) q4b_idx_pool_paged(
        const float * __restrict__ proj, int ld, const float * __restrict__ kn,
        const _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp,
        float eps, float theta_scale, int n_rot, const int * __restrict__ bt) {
    __shared__ float red[4];
    __shared__ float sx[IDX_D];
    const int pos0 = posp[0], pos = pos0 + blockIdx.x, d = threadIdx.x;
    if ((pos & 3) != 3) return;
    auto cell = [&](int i) -> float {
        const int c = pos - 3 + i;
        if (c >= pos0) return (float)(_Float16) proj[(long long)(c - pos0) * ld + d];
        return (float) raw[(long long)(c & IDXR_MASK) * IDX_D + d];
    };
    float m = cell(0);
    m += cell(1);
    m += cell(2);
    m += cell(3);
    m *= 0.25f;
    const float ps = group128_sum(m * m, red);
    const float py = m / sqrtf(ps / IDX_D + eps) * kn[d];
    const float pr = idx_rope(py, sx, d, pos - 3, theta_scale, n_rot, bt);
    pool[(long long) pg_pool(bt, pos >> 2) * IDX_D + d] = (_Float16) pr;
}

// q4b_idx_raw with the rotary positions of the page table (indexer queries of the batched prefill)
extern "C" __global__ void __launch_bounds__(512) q4b_idx_raw_paged(const float * __restrict__ proj, int ld, const float * __restrict__ qn,
        _Float16 * __restrict__ raw, const int * __restrict__ posp, float * __restrict__ qout, float eps, float theta_scale, int n_rot, const int * __restrict__ bt) {
    __shared__ float red[IDX_H][4];
    __shared__ float sx[IDX_H][IDX_D];
    const int t = blockIdx.x, tid = threadIdx.x, h = tid >> 7, d = tid & 127;
    const int pos0 = posp[0], pos = pos0 + t, tail0 = (pos0 + (int) gridDim.x) & ~3;
    const float * pr = proj + (long long) t * ld;
    if (h == 0 && pos >= tail0) raw[(long long)(pos & IDXR_MASK) * IDX_D + d] = (_Float16) pr[d];
    const float x = pr[IDX_D + tid];
    const float ss = group128_sum(x * x, red[h]);
    const float y = x / sqrtf(ss / IDX_D + eps) * qn[d];
    qout[(long long) t * 512 + tid] = idx_rope(y, sx[h], d, pos, theta_scale, n_rot, bt);
}

template <bool V>
static __device__ __forceinline__ void idx_prep_paged_impl(
        const float * __restrict__ proj, const float * __restrict__ kn,
        const float * __restrict__ qn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int pos,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot, const float * __restrict__ proj0,
        int pos0, const int * __restrict__ bt) {
    __shared__ float red[IDX_H][4];
    __shared__ float sx[IDX_H][IDX_D];
    const int t = threadIdx.x, h = t >> 7, d = t & 127;
    const _Float16 kr = (_Float16) proj[d];
    if (h == 0) raw[(long long)(pos & IDXR_MASK) * IDX_D + d] = kr;
    const float x = proj[IDX_D + t];
    const float ss = group128_sum(x * x, red[h]);
    const float y = x / sqrtf(ss / IDX_D + eps) * qn[d];
    qout[t] = idx_rope(y, sx[h], d, pos, theta_scale, n_rot, bt);
    if ((pos & 3) != 3) return;
    __syncthreads();
    auto cell = [&](int i) -> float {
        const int c = pos - 3 + i;
        if constexpr (V) { if (c >= pos0) return (float)(_Float16) proj0[(long long)(c - pos0) * 640 + d]; }
        return (float) raw[(long long)(c & IDXR_MASK) * IDX_D + d];
    };
    float m = cell(0);
    m += cell(1);
    m += cell(2);
    m += (float) kr;
    m *= 0.25f;
    const float ps = group128_sum(m * m, red[h]);
    const float py = m / sqrtf(ps / IDX_D + eps) * kn[d];
    __syncthreads();
    const float pr = idx_rope(py, sx[h], d, pos - 3, theta_scale, n_rot, bt);
    if (h == 0) pool[(long long) pg_pool(bt, pos >> 2) * IDX_D + d] = (_Float16) pr;
}

extern "C" __global__ void __launch_bounds__(512) q4_idx_prep_paged(
        const float * __restrict__ proj, const float * __restrict__ kn, const float * __restrict__ qn,
        _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot, const int * __restrict__ bt) {
    idx_prep_paged_impl<false>(proj, kn, qn, raw, pool, posp[0], qout, eps, theta_scale, n_rot, nullptr, 0, bt);
}

extern "C" __global__ void __launch_bounds__(512) q4v_idx_prep_paged(
        const float * __restrict__ proj, const float * __restrict__ kn, const float * __restrict__ qn,
        _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot, const int * __restrict__ bt) {
    const int tk = blockIdx.x, pos0 = posp[0];
    idx_prep_paged_impl<true>(proj + (long long) tk * 640, kn, qn, raw, pool, pos0 + tk,
                              qout + (long long) tk * 512, eps, theta_scale, n_rot, proj, pos0, bt);
}

template <bool V, bool KV = false>
static __device__ __forceinline__ void attn_idx_prep_paged_impl(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw,
        const float * __restrict__ knw, uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pposp,
        _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot, long long hsk, long long hsv,
        const float * __restrict__ iproj, const float * __restrict__ ikn, const float * __restrict__ iqn, _Float16 * __restrict__ raw,
        _Float16 * __restrict__ pool, const int * __restrict__ iposp, float * __restrict__ qidx,
        int ctx, int kq8, int vq8, int krot, int vrot, const int * __restrict__ bt) {
    const int tk = blockIdx.y;
    if (blockIdx.x < (KV ? 2 : 18)) {
        if (threadIdx.x >= 256) return;
        constexpr int D = 256, NH = 16;
        __shared__ float sx[D];
        __shared__ float red[32];
        const int hb = KV ? NH + (int) blockIdx.x : (int) blockIdx.x, t = threadIdx.x;
        const int pos = pposp[0] + tk;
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
            float theta = (float) pg_rope(bt, pos, i);
            for (int j = 0; j < i; ++j) theta *= theta_scale;
            const float c = cosf(theta), s = sinf(theta);
            r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
        }
        if (krot) r = fwht<256>(r, sx);
        if (isq) {
            q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
        } else {
            const int ppos = pg_pos(bt, pos);
            const int kv = hb - NH;
            uint8_t * kh = kc + kv * hsk;
            if (kq8) q8_store(r, (int8_t *) kh + k_off(ppos, t), (_Float16 *)(kh + (long long) ctx * 256) + (long long) ppos * 8 + (t >> 5));
            else ((_Float16 *) kh)[k_off(ppos, t)] = (_Float16) r;
            float v = row[NH * 2 * D + 2 * D + kv * D + t];
            if (vrot) v = fwht<64>(v, sx);
            uint8_t * vh = vc + kv * hsv;
            if (vq8) q8_store(v, (int8_t *) vh + v_off(ppos, t), (_Float16 *)(vh + (long long) ctx * 256) + v_sc_off(ppos, t));
            else ((_Float16 *) vh)[v_off(ppos, t)] = (_Float16) v;
        }
        return;
    }
    if constexpr (V) {
        const int pos0 = iposp[0];
        idx_prep_paged_impl<true>(iproj + (long long) tk * 640, ikn, iqn, raw, pool, pos0 + tk,
                                  qidx + (long long) tk * 512, eps, theta_scale, n_rot, iproj, pos0, bt);
    } else {
        idx_prep_paged_impl<false>(iproj, ikn, iqn, raw, pool, iposp[0], qidx, eps, theta_scale, n_rot, nullptr, 0, bt);
    }
}

#define ATTN_IDX_PREP_PAGED_ARGS const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw, \
    uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pposp, _Float16 * __restrict__ q16, float qscale, \
    float eps, float theta_scale, int n_rot, long long hsk, long long hsv, const float * __restrict__ iproj, const float * __restrict__ ikn, \
    const float * __restrict__ iqn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ iposp, float * __restrict__ qidx, \
    int ctx, int kq8, int vq8, int krot, int vrot, const int * __restrict__ bt

extern "C" __global__ void __launch_bounds__(512) q4_attn_idx_prep_paged(ATTN_IDX_PREP_PAGED_ARGS) {
    attn_idx_prep_paged_impl<false>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot, bt);
}
extern "C" __global__ void __launch_bounds__(512) q4v_attn_idx_prep_paged(ATTN_IDX_PREP_PAGED_ARGS) {
    attn_idx_prep_paged_impl<true>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot, bt);
}
extern "C" __global__ void __launch_bounds__(512) q4v_ingest_kv_idx_prep_paged(ATTN_IDX_PREP_PAGED_ARGS) {
    attn_idx_prep_paged_impl<true, true>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot, bt);
}

// ============================================================================
// 2. Indexer Score, Scsel, and Selection-List Remap (Paged)
// ============================================================================

static __device__ __forceinline__ h16x16 ld_swz16_128(const _Float16 * base, int r, int kk) {
    const int c8 = kk >> 3, r7 = r & 7;
    const uint4 lo = *(const uint4 *)(base + r * 128 + ((c8 ^ r7) << 3));
    const uint4 hi = *(const uint4 *)(base + r * 128 + (((c8 + 1) ^ r7) << 3));
    uint4 pair[2] = {lo, hi};
    return __builtin_bit_cast(h16x16, pair);
}
template <int SPLIT> struct PgIdxLds {
    __attribute__((aligned(16))) _Float16 ks[128 * 128];
    __attribute__((aligned(16))) _Float16 qs_hi[32 * 128];
    __attribute__((aligned(16))) _Float16 qs_lo[32 * 128];
};
template <> struct PgIdxLds<1> {
    __attribute__((aligned(16))) _Float16 ks[128 * 128];
    __attribute__((aligned(16))) _Float16 qs_hi[32 * 128];
};
template <int SPLIT>
static __device__ __forceinline__ void q4b_idx_score_wmma_paged_impl(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores, const int * __restrict__ bt) {
    if (nt <= 0 || npool <= 0) return;
    __shared__ PgIdxLds<SPLIT> sh;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int j0 = blockIdx.x * 128, tb = blockIdx.y * 32;
    const int wm = wave >> 2, wn = wave & 3;
    const int t_base = wm * 16, p_base = wn * 32;
    const float w = 1.f / sqrtf(128.f);

#pragma unroll
    for (int e = tid; e < 128 * 16; e += 256) {
        const int r = e >> 4, c8 = e & 15;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (j0 + r < npool) v = *(const uint4 *)(pool + (long long) pg_pool(bt, j0 + r) * 128 + (c8 << 3));
        *(uint4 *)(sh.ks + r * 128 + ((c8 ^ (r & 7)) << 3)) = v;
    }

    f32x8 sc[2] = {f32x8{}, f32x8{}};
    for (int hh = 0; hh < 4; ++hh) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int e = tid + 256 * it;
            const int r = e >> 4, c8 = e & 15;
            const int tr = min(tb + r, nt - 1);
            const float * qp = q + (long long)(t0 + tr) * 512 + hh * 128 + (c8 << 3);
            const float4 f0 = *(const float4 *) qp;
            const float4 f1 = *(const float4 *)(qp + 4);
            const _Float16 h0 = (_Float16) f0.x, h1 = (_Float16) f0.y, h2 = (_Float16) f0.z, h3 = (_Float16) f0.w;
            const _Float16 h4 = (_Float16) f1.x, h5 = (_Float16) f1.y, h6 = (_Float16) f1.z, h7 = (_Float16) f1.w;
            const int off = r * 128 + ((c8 ^ (r & 7)) << 3);
            *(uint4 *)(sh.qs_hi + off) = make_uint4(hu(h2v{h0, h1}), hu(h2v{h2, h3}), hu(h2v{h4, h5}), hu(h2v{h6, h7}));
            if constexpr (SPLIT == 2) {
                const _Float16 l0 = (_Float16)(f0.x - (float) h0), l1 = (_Float16)(f0.y - (float) h1);
                const _Float16 l2 = (_Float16)(f0.z - (float) h2), l3 = (_Float16)(f0.w - (float) h3);
                const _Float16 l4 = (_Float16)(f1.x - (float) h4), l5 = (_Float16)(f1.y - (float) h5);
                const _Float16 l6 = (_Float16)(f1.z - (float) h6), l7 = (_Float16)(f1.w - (float) h7);
                *(uint4 *)(sh.qs_lo + off) = make_uint4(hu(h2v{l0, l1}), hu(h2v{l2, l3}), hu(h2v{l4, l5}), hu(h2v{l6, l7}));
            }
        }
        __syncthreads();

        f32x8 acc[2] = {f32x8{}, f32x8{}};
        f32x8 acc_lo[2] = {f32x8{}, f32x8{}};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            const h16x16 a = ld_swz16_128(sh.qs_hi, t_base + (lane & 15), kk);
            const h16x16 b0 = ld_swz16_128(sh.ks, p_base + (lane & 15), kk);
            const h16x16 b1 = ld_swz16_128(sh.ks, p_base + 16 + (lane & 15), kk);
            acc[0] = wmma(a, b0, acc[0]);
            acc[1] = wmma(a, b1, acc[1]);
            if constexpr (SPLIT == 2) {
                const h16x16 alo = ld_swz16_128(sh.qs_lo, t_base + (lane & 15), kk);
                acc_lo[0] = wmma(alo, b0, acc_lo[0]);
                acc_lo[1] = wmma(alo, b1, acc_lo[1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float dot = (SPLIT == 2) ? (acc[j][v] + acc_lo[j][v]) : acc[j][v];
                sc[j][v] += fmaxf(dot, 0.f) * w;
            }
        if (hh + 1 < 4) __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int pj = j0 + p_base + j * 16 + (lane & 15);
        if (pj < npool) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int tr = tb + t_base + 2 * v + (lane >> 4);
                if (tr < nt) scores[(long long) tr * lds + pj] = sc[j][v];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) q4b_idx_score_wmma1_paged(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores, const int * __restrict__ bt) {
    q4b_idx_score_wmma_paged_impl<1>(pool, q, t0, nt, npool, lds, scores, bt);
}
extern "C" __global__ void __launch_bounds__(256, 1) q4b_idx_score_wmma2_paged(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores, const int * __restrict__ bt) {
    q4b_idx_score_wmma_paged_impl<2>(pool, q, t0, nt, npool, lds, scores, bt);
}


template <int B>
static __device__ __forceinline__ void idx_score_b_paged_impl(
        const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos0,
        float * __restrict__ scores, const int lds, const int * __restrict__ bt) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int nvis_max = (pos0 + B) >> 2;
    const float w = 1.f / sqrtf((float) IDX_D);
    float4 qv[B][IDX_H];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int hh = 0; hh < IDX_H; ++hh) qv[t][hh] = *(const float4 *)(q + (long long) t * 512 + hh * IDX_D + lane * 4);
    const int stride = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + wv; j < nvis_max; j += stride) {
        const uint2 kw = *(const uint2 *)(pool + (long long) pg_pool(bt, j) * IDX_D + lane * 4);
        const _Float16 * kh = (const _Float16 *) &kw;
        const float k0 = (float) kh[0], k1 = (float) kh[1], k2 = (float) kh[2], k3 = (float) kh[3];
#pragma unroll
        for (int t = 0; t < B; ++t) {
            float sc = 0.f;
#pragma unroll
            for (int hh = 0; hh < IDX_H; ++hh) {
                const float qk = warp_sum(qv[t][hh].x * k0 + qv[t][hh].y * k1 + qv[t][hh].z * k2 + qv[t][hh].w * k3);
                sc += fmaxf(qk, 0.f) * w;
            }
            if (lane == 0 && j < ((pos0 + t + 1) >> 2)) scores[(long long) t * lds + j] = sc;
        }
    }
}

#define SCORE_B_PAGED(B) \
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b##B##_paged( \
        const _Float16 * __restrict__ pool, const float * __restrict__ q, const int * __restrict__ posp, \
        float * __restrict__ scores, int lds, int ntok, const int * __restrict__ bt) { \
    (void) ntok; idx_score_b_paged_impl<B>(pool, q, posp[0], scores, lds, bt); }

SCORE_B_PAGED(1) SCORE_B_PAGED(2) SCORE_B_PAGED(3) SCORE_B_PAGED(4)
SCORE_B_PAGED(5) SCORE_B_PAGED(6) SCORE_B_PAGED(7) SCORE_B_PAGED(8)

// ---------------------------------------------------------------- q4v_idx_score_p<B>_paged (XTX_Q4_SCOREP, default on)
// The scores of q4v_idx_score_b<B>_paged with about a third less arithmetic. A wave-wide butterfly sum leaves the same partial sum in
// lanes i and i ^ O after step O, so half of every register is redundant. pk_sum packs two values into one register before each step
// (lanes with bit O clear continue value a, the others value b) and does one exchange + add for both: 4 B sums end in one register, one
// value per lane group. Every addition has the operands of warp_sum (IEEE addition commutes), so the scores are bit-identical.
// Value n = 4 t + hh ends in the lanes with bit (4 - s) = (n >> s) & 1. The keys of the next two pools are loaded before the
// current two are scored (the wave no longer waits for the page table and the pool memory in every step).
template <int O> static __device__ __forceinline__ float pk_step(float a, float b) {
    const bool hi = (threadIdx.x & O) != 0;
    const float own = hi ? b : a, snd = hi ? a : b;
    return own + xshf<O>(snd);
}
template <int N, int O> static __device__ __forceinline__ float pk_sum(const float (&v)[N]) {
    constexpr int M = (N + 1) / 2;
    float r[M];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) r[i] = pk_step<O>(v[2 * i], v[2 * i + 1]);
    if constexpr (N & 1) r[M - 1] = v[N - 1] + xshf<O>(v[N - 1]);
    if constexpr (O == 1) return r[0];
    else return pk_sum<M, O / 2>(r);
}
// The contraction the compiler chose for the four-term dot product of q4v_idx_score_b<B>_paged / q4_idx_score_ms: the product that
// is rounded on its own is x k0 for even heads and y k1 for odd ones. Written out, so the scores keep their bits.
static __device__ __forceinline__ float idx_dot4(const int odd, const float4 q, float k0, float k1, float k2, float k3) {
#pragma clang fp contract(off)
    const float a = odd ? __builtin_fmaf(q.x, k0, q.y * k1) : __builtin_fmaf(q.y, k1, q.x * k0);
    return __builtin_fmaf(q.w, k3, __builtin_fmaf(q.z, k2, a));
}
template <int B>
static __device__ __forceinline__ void idx_score_p_paged_impl(
        const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos0,
        float * __restrict__ scores, const int lds, const int * __restrict__ bt) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int nvis_max = (pos0 + B) >> 2;
    const float w = 1.f / sqrtf((float) IDX_D);
    float4 qv[B][IDX_H];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int hh = 0; hh < IDX_H; ++hh) qv[t][hh] = *(const float4 *)(q + (long long) t * 512 + hh * IDX_D + lane * 4);
    const int stride = gridDim.x * 8;
    // lanes 0..7 write: lane l holds token (l >> 2 & 1) | (l & 2) | (l & 1) << 2
    const int tl = ((lane >> 2) & 1) | (lane & 2) | ((lane & 1) << 2);
    const bool wr = lane < 8 && tl < B;
    const int vis = (pos0 + tl + 1) >> 2;
    auto key = [&](int j) -> uint2 {   // j past the end: pool 0 is read and the result not used
        return *(const uint2 *)(pool + (long long) pg_pool(bt, j < nvis_max ? j : 0) * IDX_D + lane * 4);
    };
    int j = blockIdx.x * 8 + wv;
    if (j >= nvis_max) return;
    uint2 ka = key(j), kb = key(j + stride);
    while (j < nvis_max) {
        const int jn = j + 2 * stride;
        const uint2 na = key(jn), nb = key(jn + stride);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint2 kw = u ? kb : ka;
            const int jj = j + u * stride;
            const _Float16 * kh = (const _Float16 *) &kw;
            const float k0 = (float) kh[0], k1 = (float) kh[1], k2 = (float) kh[2], k3 = (float) kh[3];
            float v[4 * B];
#pragma unroll
            for (int t = 0; t < B; ++t)
#pragma unroll
                for (int hh = 0; hh < IDX_H; ++hh)
                    v[4 * t + hh] = idx_dot4(hh & 1, qv[t][hh], k0, k1, k2, k3);
            const float m0 = fmaxf(pk_sum<4 * B, 16>(v), 0.f);
            const float m1 = xshf<16>(m0), m2 = xshf<8>(m0), m3 = xshf<8>(m1);
            float sc = 0.f;
            sc += m0 * w; sc += m1 * w; sc += m2 * w; sc += m3 * w;
            if (wr && jj < vis) scores[(long long) tl * lds + jj] = sc;
        }
        ka = na; kb = nb; j = jn;
    }
}
#define SCORE_P_PAGED(B) \
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_p##B##_paged( \
        const _Float16 * __restrict__ pool, const float * __restrict__ q, const int * __restrict__ posp, \
        float * __restrict__ scores, int lds, int ntok, const int * __restrict__ bt) { \
    (void) ntok; idx_score_p_paged_impl<B>(pool, q, posp[0], scores, lds, bt); }

SCORE_P_PAGED(1) SCORE_P_PAGED(2) SCORE_P_PAGED(3) SCORE_P_PAGED(4)
SCORE_P_PAGED(5) SCORE_P_PAGED(6) SCORE_P_PAGED(7) SCORE_P_PAGED(8)

static __device__ __forceinline__ int blk_excl_scan(int v, int * wt, int * total) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(x, o, 32); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) wt[wv] = x;
    __syncthreads();
    if (wv == 0) {
        int s = wt[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up(s, o, 32); if (lane >= o) s += y; }
        wt[lane] = s;
    }
    __syncthreads();
    const int base = wv > 0 ? wt[wv - 1] : 0;
    *total = wt[31];
    return base + x - v;
}

template <int RB>
static __device__ __forceinline__ void sel_tail_pg(const unsigned (&u)[RB], int nvis, unsigned prefix, unsigned k,
        int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x, lane = t & 31;
    const int R = (nvis + 1023) >> 10;
#pragma unroll
    for (int i = 0; i < RB; ++i) {
        if (i >= R) continue;
        const int j = t + 1024 * i;
        const unsigned g = (unsigned) __ballot(j < nvis && u[i] > prefix);
        const unsigned e = (unsigned) __ballot(j < nvis && u[i] == prefix);
        if (lane == 0) { gtb[j >> 5] = g; eqb[j >> 5] = e; }
    }
    __syncthreads();
    const int nw = (nvis + 31) >> 5;
    const unsigned e0 = 2 * t < nw ? eqb[2 * t] : 0u, e1 = 2 * t + 1 < nw ? eqb[2 * t + 1] : 0u;
    int tot;
    const int r0 = blk_excl_scan(__popc(e0) + __popc(e1), wt, &tot);
    auto take = [&](unsigned e, int r) -> unsigned {
        unsigned o = 0;
        for (int m = (int) k - r; m > 0 && e; --m) { const unsigned b = e & (0u - e); o |= b; e ^= b; }
        return o;
    };
    if (2 * t < nw) gtb[2 * t] |= take(e0, r0);
    if (2 * t + 1 < nw) gtb[2 * t + 1] |= take(e1, r0 + __popc(e0));
    __syncthreads();
}

#define Q4_SEL2_CAP 4096

template <int RB>
static __device__ __forceinline__ void sel_radix_pg(const unsigned (&u)[RB], int nvis, int topk,
        unsigned * hist, unsigned * sh, int * wt, unsigned * prefix_o, unsigned * k_o) {
    const int t = threadIdx.x, lane = t & 31;
    const int R = (nvis + 1023) >> 10;
    unsigned prefix = 0, mask = 0, k = topk;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hist[t] = 0;
        __syncthreads();
        unsigned cb = 0, cc = 0;
#pragma unroll
        for (int i = 0; i < RB; ++i) {
            const int j = t + 1024 * i;
            if (i < R && j < nvis && (u[i] & mask) == prefix) {
                const unsigned b = (u[i] >> shift) & 255;
                if (b != cb) { if (cc) atomicAdd(&hist[cb], cc); cb = b; cc = 0; }
                ++cc;
            }
        }
        const unsigned cb0 = __builtin_amdgcn_readfirstlane(cc ? cb : 0xffffffffu);
        const bool same = (unsigned) __ballot(cc != 0 && cb != cb0) == 0u && cb0 != 0xffffffffu;
        if (same) {
            unsigned s = cc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
            if (lane == 0 && s) atomicAdd(&hist[cb0], s);
        } else if (cc) atomicAdd(&hist[cb], cc);
        __syncthreads();
        const int v = t < 256 ? (int) hist[255 - t] : 0;
        int tot;
        const int above = blk_excl_scan(v, wt, &tot);
        if (t < 256 && (unsigned) above < k && (unsigned) (above + v) >= k) {
            sh[0] = prefix | ((unsigned) (255 - t) << shift);
            sh[1] = k - above;
        }
        __syncthreads();
        prefix = sh[0]; k = sh[1]; mask |= 255u << shift;
    }
    *prefix_o = prefix; *k_o = k;
}

template <int RB>
static __device__ __forceinline__ void sel_bits_pg(const float * __restrict__ src, int nvis, int topk,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(src[j]) : 0u; }
    unsigned prefix, k;
    sel_radix_pg<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
    sel_tail_pg<RB>(u, nvis, prefix, k, wt, gtb, eqb);
}

template <int RB>
static __device__ __forceinline__ void sel_bits2_pg(const float * __restrict__ src, int nvis, int topk,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x, lane = t & 31;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(src[j]) : 0u; }
    for (int b = t; b < 4096; b += 1024) hist[b] = 0;
    if (t == 0) sh[3] = 0;
    __syncthreads();
    {
        unsigned cb = 0xffffffffu, cc = 0;
#pragma unroll
        for (int i = 0; i < RB; ++i) {
            const int j = t + 1024 * i;
            if (i < R && j < nvis) {
                const unsigned b = u[i] >> 20;
                if (b != cb) { if (cc) atomicAdd(&hist[cb], cc); cb = b; cc = 0; }
                ++cc;
            }
        }
        if (cc) atomicAdd(&hist[cb], cc);
    }
    __syncthreads();
    {
        const unsigned h0 = hist[4095 - 4 * t], h1 = hist[4094 - 4 * t], h2 = hist[4093 - 4 * t], h3 = hist[4092 - 4 * t];
        int tot;
        const int above = blk_excl_scan((int) (h0 + h1 + h2 + h3), wt, &tot);
        const unsigned hh[4] = {h0, h1, h2, h3};
        if ((unsigned) above < (unsigned) topk && (unsigned) above + h0 + h1 + h2 + h3 >= (unsigned) topk) {
            unsigned run = (unsigned) above;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (run + hh[q] >= (unsigned) topk) { sh[0] = 4095 - 4 * t - q; sh[1] = run; sh[2] = hh[q]; break; }
                run += hh[q];
            }
        }
    }
    __syncthreads();
    const unsigned t12 = sh[0], nabove = sh[1], ncand = sh[1] + sh[2];
    unsigned prefix, k;
    if (ncand > Q4_SEL2_CAP) {
        __syncthreads();
        sel_radix_pg<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
        sel_tail_pg<RB>(u, nvis, prefix, k, wt, gtb, eqb);
        return;
    }
    unsigned * cand = gtb;
#pragma unroll
    for (int i = 0; i < RB; ++i) {
        if (i >= R) continue;
        const int j = t + 1024 * i;
        const unsigned long long m = __ballot(j < nvis && (u[i] >> 20) >= t12);
        const unsigned mm = (unsigned) m;
        if (mm) {
            unsigned base = 0;
            if (lane == 0) base = atomicAdd(&sh[3], (unsigned) __popc(mm));
            base = __shfl(base, 0, 32);
            if (j < nvis && (u[i] >> 20) >= t12) cand[base + __popc(mm & ((1u << lane) - 1u))] = u[i];
        }
    }
    __syncthreads();
    unsigned want = (unsigned) topk - nabove;
    unsigned pre = t12;
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = pass == 0 ? 10 : 0;
        hist[t] = 0;
        __syncthreads();
        for (unsigned c = t; c < ncand; c += 1024) {
            const unsigned x = cand[c];
            if ((x >> (shift + 10)) == pre) atomicAdd(&hist[(x >> shift) & 1023], 1u);
        }
        __syncthreads();
        const int v = (int) hist[1023 - t];
        int tot;
        const int above = blk_excl_scan(v, wt, &tot);
        if ((unsigned) above < want && (unsigned) (above + v) >= want) { sh[0] = (pre << 10) | (unsigned) (1023 - t); sh[1] = want - (unsigned) above; }
        __syncthreads();
        pre = sh[0]; want = sh[1];
        __syncthreads();
    }
    sel_tail_pg<RB>(u, nvis, pre, want, wt, gtb, eqb);
}

template <int RB>
static __device__ __forceinline__ void sel_radix3_pg(const unsigned (&u)[RB], int nvis, int topk,
        unsigned * hist, unsigned * sh, int * wt, unsigned * prefix_o, unsigned * k_o) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned prefix = 0, mask = 0, k = topk;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int nb = pass == 2 ? 10 : 11, nbins = 1 << nb;
        hist[t] = 0; if (nb == 11) hist[t + 1024] = 0;
        __syncthreads();
        unsigned cb = 0, cc = 0;
#pragma unroll
        for (int i = 0; i < RB; ++i) {
            const int j = t + 1024 * i;
            if (i < R && j < nvis && (u[i] & mask) == prefix) {
                const unsigned b = (u[i] >> shift) & (nbins - 1);
                if (b != cb) { if (cc) atomicAdd(&hist[cb], cc); cb = b; cc = 0; }
                ++cc;
            }
        }
        if (cc) atomicAdd(&hist[cb], cc);
        __syncthreads();
        const int pb = nbins >> 10;
        const unsigned h0 = hist[nbins - 1 - pb * t], h1 = pb == 2 ? hist[nbins - 2 - pb * t] : 0u;
        int tot;
        const int above = blk_excl_scan((int) (h0 + h1), wt, &tot);
        if ((unsigned) above < k && (unsigned) above + h0 + h1 >= k) {
            if ((unsigned) above + h0 >= k) { sh[0] = prefix | ((unsigned) (nbins - 1 - pb * t) << shift); sh[1] = k - above; }
            else { sh[0] = prefix | ((unsigned) (nbins - 2 - pb * t) << shift); sh[1] = k - above - h0; }
        }
        __syncthreads();
        prefix = sh[0]; k = sh[1]; mask |= (unsigned) (nbins - 1) << shift;
    }
    *prefix_o = prefix; *k_o = k;
}

static __device__ __forceinline__ void emit_pg(int nvis, int * __restrict__ sel, int * wt, const unsigned * gtb,
        const int * __restrict__ bt) {
    const int t = threadIdx.x, nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = pg_pool(bt, 64 * t + __ffs(w) - 1);
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = pg_pool(bt, 64 * t + 32 + __ffs(w) - 1);
}

template <int RB>
static __device__ __forceinline__ void sel_list_pg(const float * __restrict__ scores, int nvis, int topk,
        int * __restrict__ sel, unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb,
        const int * __restrict__ bt) {
    sel_bits_pg<RB>(scores, nvis, topk, hist, sh, wt, gtb, eqb);
    emit_pg(nvis, sel, wt, gtb, bt);
}

template <int RB>
static __device__ __forceinline__ void sel_list2_pg(const float * __restrict__ scores, int nvis, int topk,
        int * __restrict__ sel, unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb,
        const int * __restrict__ bt) {
    sel_bits2_pg<RB>(scores, nvis, topk, hist, sh, wt, gtb, eqb);
    emit_pg(nvis, sel, wt, gtb, bt);
}

template <int RB>
static __device__ __forceinline__ void sel_list3_pg(const float * __restrict__ scores, int nvis, int topk,
        int * __restrict__ sel, unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb,
        const int * __restrict__ bt) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(scores[j]) : 0u; }
    unsigned prefix, k;
    sel_radix3_pg<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
    sel_tail_pg<RB>(u, nvis, prefix, k, wt, gtb, eqb);
    emit_pg(nvis, sel, wt, gtb, bt);
}

static __device__ __forceinline__ void idx_select_paged_impl3(const float * __restrict__ scores, const int pos, int topk,
        int * __restrict__ sel, const int * __restrict__ bt) {
    __shared__ unsigned hist[4096];
    __shared__ unsigned sh[4];
    __shared__ int wt[32];
    __shared__ unsigned bm[2 * Q4_SEL_W];
    unsigned * gtb = bm, * eqb = bm + Q4_SEL_W;
    const int t = threadIdx.x;
    const int nvis = (pos + 1) >> 2, ntail = (pos + 1) & 3;
    const int ntop = min(nvis, topk);
    if (t == 0) { sel[0] = ntop + (ntail > 0); sel[1] = 4 * ntop + ntail - 1; if (ntail) sel[2 + ntop] = pg_pool(bt, nvis); }
    if (nvis <= topk) {
        for (int g = t; g < nvis; g += 1024) sel[2 + g] = pg_pool(bt, g);
        return;
    }
    const int R = (nvis + 1023) >> 10;
    if (R <= 2) sel_list_pg<2>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
    else if (R <= 4) sel_list2_pg<4>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
    else if (R <= 8) sel_list2_pg<8>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
    else if (R <= 16) sel_list3_pg<16>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
    else if (R <= 32) sel_list3_pg<32>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
    else sel_list3_pg<64>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb, bt);
}

extern "C" __global__ void __launch_bounds__(1024) q4_idx_select3_paged(
        const float * __restrict__ scores, const int * __restrict__ posp, int topk, int * __restrict__ sel,
        const int * __restrict__ bt) {
    idx_select_paged_impl3(scores, posp[0], topk, sel, bt);
}

extern "C" __global__ void __launch_bounds__(1024) q4v_idx_select3_paged(
        const float * __restrict__ scores, int lds, const int * __restrict__ posp, int topk, int * __restrict__ sel,
        int sels, const int * __restrict__ bt) {
    const int tk = blockIdx.x;
    idx_select_paged_impl3(scores + (long long) tk * lds, posp[0] + tk, topk, sel + (long long) tk * sels, bt);
}

extern "C" __global__ void __launch_bounds__(1024) q4b_idx_sel_list_paged(
        const float * __restrict__ scores, int lds, const int * __restrict__ posp, int t0, int topk, int * __restrict__ sel,
        int sels, const int * __restrict__ bt) {
    const int tk = blockIdx.x;
    idx_select_paged_impl3(scores + (long long) tk * lds, posp[0] + t0 + tk, topk, sel + (long long) tk * sels, bt);
}

template <int RB>
static __device__ __forceinline__ void scsel_list_pg(const float * __restrict__ scores, int nvis, int topk,
        int * __restrict__ sel, unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb,
        const int * __restrict__ bt) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(scores[j]) : 0u; }
    unsigned prefix = 0, mask = 0, k = topk;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int nb = pass == 2 ? 10 : 11, nbins = 1 << nb;
        if (pass > 0) {
            hist[t] = 0; if (nb == 11) hist[t + 1024] = 0;
            __syncthreads();
            unsigned cb = 0, cc = 0;
#pragma unroll
            for (int i = 0; i < RB; ++i) {
                const int j = t + 1024 * i;
                if (i < R && j < nvis && (u[i] & mask) == prefix) {
                    const unsigned b = (u[i] >> shift) & (nbins - 1);
                    if (b != cb) { if (cc) atomicAdd(&hist[cb], cc); cb = b; cc = 0; }
                    ++cc;
                }
            }
            if (cc) atomicAdd(&hist[cb], cc);
        }
        __syncthreads();
        const int pb = nbins >> 10;
        const unsigned h0 = hist[nbins - 1 - pb * t], h1 = pb == 2 ? hist[nbins - 2 - pb * t] : 0u;
        int tot;
        const int above = blk_excl_scan((int) (h0 + h1), wt, &tot);
        if ((unsigned) above < k && (unsigned) above + h0 + h1 >= k) {
            if ((unsigned) above + h0 >= k) { sh[0] = prefix | ((unsigned) (nbins - 1 - pb * t) << shift); sh[1] = k - above; }
            else { sh[0] = prefix | ((unsigned) (nbins - 2 - pb * t) << shift); sh[1] = k - above - h0; }
        }
        __syncthreads();
        prefix = sh[0]; k = sh[1]; mask |= (unsigned) (nbins - 1) << shift;
    }
    sel_tail_pg<RB>(u, nvis, prefix, k, wt, gtb, eqb);
    const int nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = pg_pool(bt, 64 * t + __ffs(w) - 1);
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = pg_pool(bt, 64 * t + 32 + __ffs(w) - 1);
}

template <int B>
static __device__ __forceinline__ void idx_scsel_paged_impl(
        const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos0,
        float * __restrict__ scores, const int lds, const int topk, int * __restrict__ sel, const int sels,
        unsigned * __restrict__ gh, unsigned * __restrict__ cnt, unsigned * __restrict__ err,
        const int * __restrict__ bt) {
    constexpr int SM = B * 2048 > 6144 ? B * 2048 : 6144;
    __shared__ unsigned sm[SM];
    __shared__ unsigned sh[4];
    __shared__ int wt[32];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    for (int i = tid; i < B * 2048; i += 1024) sm[i] = 0;
    __syncthreads();
    {
        const int nvis_max = (pos0 + B) >> 2;
        const float w = 1.f / sqrtf((float) IDX_D);
        float4 qv[B][IDX_H];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (int hh = 0; hh < IDX_H; ++hh) qv[t][hh] = *(const float4 *)(q + (long long) t * 512 + hh * IDX_D + lane * 4);
        const int nwv = gridDim.x * 32, gw = blockIdx.x * 32 + wv;
        for (int j0 = gw; j0 < nvis_max; j0 += nwv * SCSEL_NP) {
            uint2 kw[SCSEL_NP];
#pragma unroll
            for (int p = 0; p < SCSEL_NP; ++p) {
                const int j = j0 + p * nwv;
                kw[p] = j < nvis_max ? *(const uint2 *)(pool + (long long) pg_pool(bt, j) * IDX_D + lane * 4) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int p = 0; p < SCSEL_NP; ++p) {
                const int j = j0 + p * nwv;
                if (j >= nvis_max) break;
                const _Float16 * kh = (const _Float16 *) &kw[p];
                const float k0 = (float) kh[0], k1 = (float) kh[1], k2 = (float) kh[2], k3 = (float) kh[3];
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    float sc = 0.f;
#pragma unroll
                    for (int hh = 0; hh < IDX_H; ++hh) {
                        const float qk = warp_sum(qv[t][hh].x * k0 + qv[t][hh].y * k1 + qv[t][hh].z * k2 + qv[t][hh].w * k3);
                        sc += fmaxf(qk, 0.f) * w;
                    }
                    if (lane == 0 && j < ((pos0 + t + 1) >> 2)) {
                        scores[(long long) t * lds + j] = sc;
                        atomicAdd(&sm[t * 2048 + (__float_as_uint(sc) >> 21)], 1u);
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < B * 2048; i += 1024) { const unsigned v = sm[i]; if (v) atomicAdd(&gh[i], v); }
    __threadfence();
    __syncthreads();
    if (tid == 0) sh[0] = atomicAdd(cnt, 1u);
    __syncthreads();
    const int tk = (int) sh[0] - ((int) gridDim.x - B);
    if (tk < 0) return;
    if (tid == 0) {
        unsigned spins = 0;
        while (__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {
            if (++spins > SCSEL_SPINS) { if (err) atomicOr(err, 0x100u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    unsigned * hist = sm, * gtb = sm + 2048, * eqb = sm + 4096;
    unsigned * ght = gh + tk * 2048;
    const int pos = pos0 + tk;
    int * selt = sel + (long long) tk * sels;
    const float * sct = scores + (long long) tk * lds;
    hist[tid] = __hip_atomic_load(ght + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    hist[tid + 1024] = __hip_atomic_load(ght + tid + 1024, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    ght[tid] = 0; ght[tid + 1024] = 0;
    __syncthreads();
    const int nvis = (pos + 1) >> 2, ntail = (pos + 1) & 3;
    const int ntop = min(nvis, topk);
    if (tid == 0) {
        selt[0] = ntop + (ntail > 0);
        selt[1] = 4 * ntop + ntail - 1;
        if (ntail) selt[2 + ntop] = pg_pool(bt, nvis);
    }
    if (nvis <= topk) {
        for (int g = tid; g < nvis; g += 1024) selt[2 + g] = pg_pool(bt, g);
    } else {
        const int R = (nvis + 1023) >> 10;
        if (R <= 2) scsel_list_pg<2>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
        else if (R <= 4) scsel_list_pg<4>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
        else if (R <= 8) scsel_list_pg<8>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
        else if (R <= 16) scsel_list_pg<16>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
        else if (R <= 32) scsel_list_pg<32>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
        else scsel_list_pg<64>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb, bt);
    }
    if (tid == 0 && atomicAdd(cnt + 1, 1u) == B - 1) { cnt[0] = 0; cnt[1] = 0; }
}

#define SCSEL_PAGED_ARGS const _Float16 * __restrict__ pool, const float * __restrict__ q, const int * __restrict__ posp, \
        float * __restrict__ scores, int lds, int topk, int * __restrict__ sel, int sels, unsigned * __restrict__ gh, \
        unsigned * __restrict__ cnt, unsigned * __restrict__ err, const int * __restrict__ bt
#define SCSEL_PAGED_PASS pool, q, posp[0], scores, lds, topk, sel, sels, gh, cnt, err, bt
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b1_paged(SCSEL_PAGED_ARGS) { idx_scsel_paged_impl<1>(SCSEL_PAGED_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b2_paged(SCSEL_PAGED_ARGS) { idx_scsel_paged_impl<2>(SCSEL_PAGED_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b3_paged(SCSEL_PAGED_ARGS) { idx_scsel_paged_impl<3>(SCSEL_PAGED_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b4_paged(SCSEL_PAGED_ARGS) { idx_scsel_paged_impl<4>(SCSEL_PAGED_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b5_paged(SCSEL_PAGED_ARGS) { idx_scsel_paged_impl<5>(SCSEL_PAGED_PASS); }

// ============================================================================
// 3. Paged Flash Prefill Attention (`fattn_paged`, `fattn_qsa_paged`)
// ============================================================================

template <bool KQ, bool VQ, bool MASKED, bool QM = false>
static __device__ __forceinline__ void fa_block_paged(
        const int jb, const _Float16 * __restrict__ qrow, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, const int ctx, const int col, const int hi, const int pcol, const int j1,
        const int lastA, const int lastB, f32x8 (&o)[16], float & m, float & l,
        const int * __restrict__ bt, const unsigned * __restrict__ qm = nullptr) {
    const int kt0_phys = bt[jb >> 6] << 2;
    f32x8 s[4];
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
#pragma unroll 8
    for (int c = 0; c < 16; ++c) {
        const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            const h16x16 a = frag_k2<KQ>(kc, ctx, kt0_phys + pt, c, col, hi);
            s[pt] = wmma(a, b, s[pt]);
        }
    }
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
                const h16x16 a = frag_v2<VQ>(vc, ctx, kt0_phys + pt, dt, col, hi);
                o[dt] = wmma(a, b, o[dt]);
            }
        }
    } else {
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
                    const h16x16 a = frag_v2<VQ>(vc, ctx, kt0_phys + pt, dt, col, hi);
                    o[dt] = wmma(vmask(a, r), b, o[dt]);
                }
            }
        }
    }
}

template <bool KQ, bool VQ, bool TAIL, bool QM = false, bool PT = false>
static __device__ __forceinline__ void fattn_paged_impl(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int cw, int nsplit,
        float * __restrict__ po, float * __restrict__ pml, int jlo, int jhi, int cont, float * __restrict__ plh,
        const int * __restrict__ bt, const unsigned * __restrict__ qmask = nullptr, int qnw = 0) {
    (void) jlo; (void) jhi; (void) cont;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bx = QM ? (int) gridDim.x - 1 - (int) blockIdx.x : (int) blockIdx.x;
    const int ct = bx * cw + w % cw, sp = blockIdx.z * (4 / cw) + w / cw, kv = blockIdx.y;
    const int nct = (T + 1) / 2;
    const int pos0 = posp[0];
    const int total = pos0 + T;
    const int span = fa_span(total, nsplit);
    const int nkeys = pos0 + min(T, ct * 2 + 2);
    const int j0 = sp * span, j1 = min(nkeys, j0 + span);
    if (ct >= nct || sp >= nsplit || (j0 >= total && sp > 0)) return;
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int tcol = ct * 2 + (col >> 3);
    const int hcol = kv * 8 + (col & 7);
    const int pcol = tcol < T ? pos0 + tcol : -1;
    const _Float16 * qrow = q + ((long long) min(tcol, T - 1) * 16 + hcol) * 256;
    const unsigned * qm = QM ? qmask + (long long) min(tcol, T - 1) * qnw : nullptr;
    const int lastA = __builtin_amdgcn_readfirstlane(min(pos0 + ct * 2, j1 - 1));
    const int lastB = __builtin_amdgcn_readfirstlane(ct * 2 + 1 < T ? min(pos0 + ct * 2 + 1, j1 - 1) : -1);
    const int jh = __builtin_amdgcn_readfirstlane(max(j0, min(j1, ((lastA + 1) >> 6) << 6)));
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
        for (int jb = jh; jb < j1; jb += 64) fa_block_paged<KQ, VQ, true, QM>(jb, qrow, kc, vc, ctx, col, hi, pcol, j1, lastA, lastB, o, m, l, bt, qm);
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
    auto step = [&](const int jb, const unsigned bits) __attribute__((always_inline)) {
        unsigned kp = 15u;
        const int tailp = (pcol + 1) >> 2;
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
        const int kt0_phys = bt[jb >> 6] << 2;
        f32x8 s[4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
        if constexpr (PT) {
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (!((kp >> pt) & 1u)) continue;
#pragma unroll 8
                for (int c = 0; c < 16; ++c) {
                    const h16x16 b = frag_x16(qrow + c * 16, hi);
                    const h16x16 a = frag_k2<KQ, false>(kc, ctx, kt0_phys + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        } else {
#pragma unroll 8
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    if (!((kp >> pt) & 1u)) continue;
                    const h16x16 a = frag_k2<KQ, false>(kc, ctx, kt0_phys + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        }
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (QM && !((kp >> pt) & 1u)) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = jb + pt * 16 + 2 * v + hi;
                if (j > pcol || j >= j1) s[pt][v] = -INFINITY;
                if constexpr (QM) { if (j <= pcol && !((j >> 2) >= tailp || ((bits >> (4 * pt + v / 2)) & 1u))) s[pt][v] = -INFINITY; }
                mx = fmaxf(mx, s[pt][v]);
            }
        }
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = (mn == -INFINITY || mn == m) ? 1.f : expf(m - mn);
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
            if (!((kp >> pt) & 1u)) continue;
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(s[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const h16x16 a = frag_v2<VQ>(vc, ctx, kt0_phys + pt, dt, col, hi);
                o[dt] = wmma(a, b, o[dt]);
            }
        }
    };
    if constexpr (QM) {
        const int jt = max(j0, (((lastA + 1) >> 2) * 4 - 64) & ~63);
        const int jskip_end = min(jh, jt);
        const int nwq = qnw;
        const unsigned * qrow_m = qmask + (long long) min(tcol, T - 1) * qnw;
        for (int jc = j0 & ~4095; jc < jskip_end; jc += 4096) {
            const int w0i = (jc >> 7) + 4 * (lane & 7);
            unsigned wk[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) wk[k] = (w0i + k < nwq) ? qrow_m[w0i + k] : 0u;
            unsigned M = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned bl = (unsigned) __ballot(wk[k] != 0u);
                const unsigned both = (bl | (bl >> 8)) & 0xffu;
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

#define FATTN_PAGED_KERNEL(name, KQ, VQ) \
extern "C" __global__ void __launch_bounds__(128) fattn_paged_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * posp, int cw, int nsplit, float * po, float * pml, int jlo, int jhi, int cont, float * plh, \
        const int * __restrict__ bt) { \
    fattn_paged_impl<KQ, VQ, false, false, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, bt); } \
extern "C" __global__ void __launch_bounds__(128) fattn_paged_t_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * posp, int cw, int nsplit, float * po, float * pml, int jlo, int jhi, int cont, float * plh, \
        const int * __restrict__ bt) { \
    fattn_paged_impl<KQ, VQ, true, false, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, bt); } \
extern "C" __global__ void __launch_bounds__(128) fattn_qsa_paged_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * posp, int cw, int nsplit, float * po, float * pml, int jlo, int jhi, int cont, float * plh, \
        const unsigned * qmask, int qnw, const int * __restrict__ bt) { \
    fattn_paged_impl<KQ, VQ, false, true, (!KQ && !VQ)>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, bt, qmask, qnw); } \
extern "C" __global__ void __launch_bounds__(128) fattn_qsa_paged_t_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * posp, int cw, int nsplit, float * po, float * pml, int jlo, int jhi, int cont, float * plh, \
        const unsigned * qmask, int qnw, const int * __restrict__ bt) { \
    fattn_paged_impl<KQ, VQ, true, true, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, bt, qmask, qnw); }

FATTN_PAGED_KERNEL(hh, false, false)
FATTN_PAGED_KERNEL(qh, true, false)
FATTN_PAGED_KERNEL(hq, false, true)
FATTN_PAGED_KERNEL(qq, true, true)

// ============================================================================
// 4. Paged Short-Context Decode / Verify Attention (`fdx_paged`)
// ============================================================================

static __device__ __forceinline__ void fdx_pf(const uint4 * __restrict__ pf, long long pf16, int T, float * __restrict__ sink) {
    const long long wg = ((long long) (blockIdx.x - T) * gridDim.y + blockIdx.y) * gridDim.z + blockIdx.z;
    const long long nt = (long long) (gridDim.x - T) * gridDim.y * gridDim.z * blockDim.x;
    unsigned x = 0;
    for (long long i = wg * blockDim.x + threadIdx.x; i < pf16; i += nt) { const uint4 v = pf[i]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0x9e3779b9u && pf16 < 0) sink[0] = 0.f;
}

template <bool KQ, bool VQ, bool MS = false>
static __device__ __forceinline__ void fdx_paged_impl(
        const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
        long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int nsplit,
        float * __restrict__ po, float * __restrict__ pml, const uint4 * __restrict__ pf, long long pf16,
        const int * __restrict__ bt_in, const int * __restrict__ slot_of = nullptr, int max_pages = 0) {
    __shared__ uint4 psh[2][4][16][2];
    __shared__ float msh[2][4][32];
    __shared__ float lsh[2][4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x, sp = blockIdx.z, kv = blockIdx.y;
    if (tok >= T) { if (pf) fdx_pf(pf, pf16, T, pml); return; }
    if (sp >= nsplit) return;
    const int pos = MS ? posp[tok] : (posp[0] + tok);
    const int * bt = MS ? (bt_in + (long long) slot_of[tok] * max_pages) : bt_in;
    const int span = fa_span(pos + 1, nsplit);
    const int j0 = sp * span, jend = min(pos + 1, j0 + span);
    if (j0 >= jend) return;
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;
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
        const int kt0_phys = bt[jb >> 6] << 2;
        uint4 vr[4][4]; uint2 vq[4][4]; uint4 vs[4][2];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (jb + pt * 16 > pos) continue;
            const int pA = 4 * (kt0_phys + pt) + 2 * hi;
            const int pB = pA + 1;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dt = 4 * w + e;
                if constexpr (VQ) {
                    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vq[pt][e] = make_uint2(pa, pb);
                } else {
                    const uint2 pa = KLD2((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint2 pb = KLD2((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vr[pt][e] = make_uint4(pa.x, pa.y, pb.x, pb.y);
                }
            }
            if constexpr (VQ) {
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
        if (!qready) { __syncthreads(); qready = true; }
        f32x8 s = f32x8{};
        const int jt = jb + w * 16;
        if (jt <= pos) {
            uint4 kr[16]; uint2 kq[16]; uint4 ks;
            const int pk = 4 * (kt0_phys + w) + (col >> 2);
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
            if (r < 0) continue;
            struct U8 { uint4 a, b; } bu{psh[bi][pt][col][0], psh[bi][pt][col][1]};
            const h16x16 b = __builtin_bit_cast(h16x16, bu);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                h16x16 a;
                if constexpr (VQ) a = frag_mine(deq8(vq[pt][e], vs[pt][e >> 1]), hi);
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

#define FDX_PAGED_KERNEL(name, KQ, VQ) \
extern "C" __global__ void __launch_bounds__(128) fdx_paged_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * posp, int nsplit, float * po, float * pml, const uint4 * pf, long long pf16, \
        const int * __restrict__ bt) { \
    fdx_paged_impl<KQ, VQ>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pf, pf16, bt); }

FDX_PAGED_KERNEL(hh, false, false)
FDX_PAGED_KERNEL(qh, true, false)
FDX_PAGED_KERNEL(hq, false, true)
FDX_PAGED_KERNEL(qq, true, true)

// ============================================================================
// 5. Multi-Slot Decode & State Kernels (M2)
// ============================================================================

#define D_EMBD 2048
#define HC 4
#define HC_D (HC * D_EMBD)
#define SCAND 1024

static __device__ __forceinline__ float silu_pg(float x) { return x / (1.f + expf(-x)); }
static __device__ __forceinline__ float sigm_pg(float x) { return 1.f / (1.f + expf(-x)); }

static __device__ __forceinline__ void wave_quant_pg(float v, int8_t * q, float * d, int i) {
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
}

template <int O> static __device__ __forceinline__ void amax_xor_pg(float & v, int & idx) {
    const float v2 = xshf<O>(v); const int i2 = xshf<O>(idx);
    const bool take = (v2 > v) | ((v2 == v) & (i2 < idx));
    v = take ? v2 : v; idx = take ? i2 : idx;
}
static __device__ __forceinline__ void warp_amax_pg(float & v, int & idx) {
    amax_xor_pg<16>(v, idx); amax_xor_pg<8>(v, idx); amax_xor_pg<4>(v, idx); amax_xor_pg<2>(v, idx); amax_xor_pg<1>(v, idx);
}

static __device__ __forceinline__ int q4_tok_pg(int tok, int nv, unsigned * err) {
    if ((unsigned) tok < (unsigned) nv) return tok;
    if (err) atomicOr(err, 1u);
    return 0;
}

// 5.1 Dense Paged Multi-Slot Decode Attention (non-QSA fallback)
#define FDX_PAGED_MS_KERNEL(name, KQ, VQ) \
extern "C" __global__ void __launch_bounds__(128) fdx_paged_ms_##name( \
        const _Float16 * q, const uint8_t * kc, const uint8_t * vc, long long hsk, long long hsv, int ctx, int T, \
        const int * pos_of, const int * slot_of, int max_pages, int nsplit, float * po, float * pml, \
        const uint4 * pf, long long pf16, const int * __restrict__ bt_base) { \
    fdx_paged_impl<KQ, VQ, true>(q, kc, vc, hsk, hsv, ctx, T, pos_of, nsplit, po, pml, pf, pf16, bt_base, slot_of, max_pages); }

FDX_PAGED_MS_KERNEL(hh, false, false)
FDX_PAGED_MS_KERNEL(qh, true, false)
FDX_PAGED_MS_KERNEL(hq, false, true)
FDX_PAGED_MS_KERNEL(qq, true, true)

// 5.2 Embedding & PLE (multi-slot)
extern "C" __global__ void __launch_bounds__(64) q4_embed_ms(
        const uint8_t * __restrict__ W, const int * __restrict__ tok, float * __restrict__ R,
        int nv, unsigned * err) {
    const int tk = blockIdx.x, g = threadIdx.x;
    const uint8_t * row = W + (long long) q4_tok_pg(tok[tk], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
    float o[32];
    T_IQ4_NL::deq(row + g * T_IQ4_NL::BYTES, 0, o);
    float * Rt = R + (long long) tk * HC_D;
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int i = 0; i < 32; ++i) Rt[s * D_EMBD + g * 32 + i] = o[i];
}

extern "C" __global__ void __launch_bounds__(64) q4_ple_deq_ms(
        const uint8_t * __restrict__ rows, float * __restrict__ e) {
    const int tk = blockIdx.x, g = threadIdx.x;
    const uint8_t * rt = rows + (long long) tk * 16 * 72;
    float * et = e + (long long) tk * D_EMBD;
    float o[32];
    T_IQ4_NL::deq(rt + g * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
    for (int i = 0; i < 32; ++i) et[g * 32 + i] = o[i];
}

extern "C" __global__ void __launch_bounds__(256) q4_ple_block_ms(
        float * __restrict__ R, const float * __restrict__ kv, const float * __restrict__ nk,
        const float * __restrict__ nq, const float * __restrict__ nc, const __half * __restrict__ cw,
        float * __restrict__ ring_base, const int * __restrict__ pos_of, const int * __restrict__ slot_of, float eps) {
    __shared__ float red[32];
    const int s = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int pos = pos_of[tk], sl = slot_of[tk];
    R += (long long) tk * HC_D;
    kv += (long long) tk * (HC_D + D_EMBD);
    float * ring = ring_base + (long long) sl * (16 * HC_D);
    float * Rs = R + s * D_EMBD;
    float k[8], q[8];
    float kss = 0.f, qss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        k[r] = kv[s * D_EMBD + i]; q[r] = Rs[i];
        kss += k[r] * k[r]; qss += q[r] * q[r];
    }
    kss = block_sum<256>(kss, red);
    qss = block_sum<256>(qss, red);
    const float ks = 1.f / sqrtf(kss / D_EMBD + eps), qs = 1.f / sqrtf(qss / D_EMBD + eps);
    float dotp = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + t + 256 * r;
        dotp += (k[r] * ks * nk[i]) * (q[r] * qs * nq[i]);
    }
    dotp = block_sum<256>(dotp, red);
    const float sc = dotp * (1.f / sqrtf((float) D_EMBD));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
    const float g = sigm_pg(sg * mag);
    float gv[8];
    float gss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) { gv[r] = kv[HC_D + t + 256 * r] * g; gss += gv[r] * gv[r]; }
    gss = block_sum<256>(gss, red);
    const float gs = 1.f / sqrtf(gss / D_EMBD + eps);
    float * cur = ring + (long long)(pos & 15) * HC_D;
    const float * h3 = ring + (long long)((pos - 3) & 15) * HC_D;
    const float * h6 = ring + (long long)((pos - 6) & 15) * HC_D;
    const float * h9 = ring + (long long)((pos - 9) & 15) * HC_D;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + t + 256 * r;
        const float x = gv[r] * gs * nc[i];
        const __half * w = cw + 4 * i;
        const float acc = __half2float(w[0]) * h9[i] + __half2float(w[1]) * h6[i] + __half2float(w[2]) * h3[i] + __half2float(w[3]) * x;
        const float c = silu_pg(acc);
        cur[i] = x;
        Rs[t + 256 * r] += gv[r] + c;
    }
}

// 5.3 Multi-Slot GDN & Replay
static __device__ __forceinline__ float gdn_conv1_pg(const float * __restrict__ row, const float * __restrict__ qkvz,
        float * __restrict__ conv, const float * __restrict__ convw, int pos, int pos0, int c, bool wr) {
    constexpr int CH = 8192, LD = 12288;
    const float xin = row[c];
    const float * wc = convw + c * 4;
    float in3[3];
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const int p = pos - 3 + e;
        in3[e] = p >= pos0 ? qkvz[(long long)(p - pos0) * LD + c] : conv[(p & 15) * CH + c];
    }
    float acc = 0.f;
    acc += in3[0] * wc[0];
    acc += in3[1] * wc[1];
    acc += in3[2] * wc[2];
    acc += xin * wc[3];
    if (wr) conv[(pos & 15) * CH + c] = xin;
    return silu_pg(acc);
}

static __device__ __forceinline__ float gdn_sum128_pg(float v0, float v1, float v2, float v3) {
#pragma clang fp contract(off)
    v0 += xshf<4>(v0); v1 += xshf<4>(v1); v2 += xshf<4>(v2); v3 += xshf<4>(v3);
    v0 += xshf<2>(v0); v1 += xshf<2>(v1); v2 += xshf<2>(v2); v3 += xshf<2>(v3);
    v0 += xshf<1>(v0); v1 += xshf<1>(v1); v2 += xshf<1>(v2); v3 += xshf<1>(v3);
    const int u = __float_as_int((v0 + v2) + (v1 + v3));
    float s = 0.f;
    s += __int_as_float(__builtin_amdgcn_readlane(u, 0));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 8));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 16));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 24));
    s += 0.f; s += 0.f; s += 0.f; s += 0.f;
    return s;
}

static __device__ __forceinline__ float warp_sumsq_f_pg(float x) {
#pragma clang fp contract(off)
    const float sq = x * x;
    float v = __builtin_fmaf(x, x, xshf<16>(sq));
    v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}

static __device__ __forceinline__ float gdn_o_pg(float eg, float dq, float delta, float kq, float scale) {
#pragma clang fp contract(off)
    return __builtin_fmaf(eg, dq, delta * kq) * scale;
}

extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4_abv_ms(
        const float * __restrict__ qkvz, const uint8_t * __restrict__ Wab,
        const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv_base, long long conv_slot_f,
        float * __restrict__ state_base, long long state_slot_f, long long slot_stride,
        const int * __restrict__ slot_ids, const int * __restrict__ tok_off, const int * __restrict__ tok_cnt,
        const int * __restrict__ pos_of, const int * __restrict__ par,
        float * __restrict__ outf, int8_t * __restrict__ outq, float * __restrict__ outd,
        float * __restrict__ sav, float eps, int inplace) {
    constexpr int S = 128, HK = 16, LD = 12288, BM = 8, R = 4, NW = 32, CHN = 3 * S, NT = NW * 32;
    const int s = blockIdx.y;
    const int B = tok_cnt[s];
    if (B <= 0) return;
    const int sl = slot_ids[s], off = tok_off[s];
    const int pos0 = pos_of[off], pin = par[s];
    qkvz += (long long) off * LD;
    xq += (long long) off * D_EMBD;
    xd += (long long) off * (D_EMBD / 32);
    float * conv = conv_base + (long long) sl * conv_slot_f;
    float * state = state_base + (long long) sl * state_slot_f;
    if (outf) outf += (long long) off * 4096;
    outq += (long long) off * 4096;
    outd += (long long) off * 128;
    if (sav) sav += (long long) off * (32 * 258);

    __shared__ float sab[8 * 64];
    __shared__ __attribute__((aligned(16))) float lq[BM][S], lk[BM][S];
    __shared__ float lv[BM][S], lg[BM][4], lo[BM][S];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int h = blockIdx.x, kh = h % HK;
    const int j0 = w * R;

    if (w < 2 * B && w < 16) {
        const int tk = w >> 1, row = (w & 1) * 32 + h;
        const int8_t * xq_t = xq + (long long) tk * D_EMBD;
        const float * xd_t = xd + tk * (D_EMBD / 32);
        const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
        float acc = 0.f;
        acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq_t + lane * 32, xd_t + lane, nullptr);
        acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq_t + (lane + 32) * 32, xd_t + lane + 32, nullptr);
        acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (lane == 0) sab[tk * 64 + row] = acc;
    }
    const float * st_in = state + (long long) pin * slot_stride + (long long) h * S * S;
    float * st_out = state + (long long)(inplace ? pin : 1 - pin) * slot_stride + (long long) h * S * S;
    float4 m[R];
#pragma unroll
    for (int r = 0; r < R; ++r) m[r] = SLD(st_in + (j0 + r) * S + lane * 4);
    __syncthreads();

    float pa = 0.f, pb = 0.f;
    if (lane < B) { pa = sab[lane * 64 + 32 + h]; pb = sab[lane * 64 + h]; }
    const float pdt = dt_bias[h], psa = ssm_a[h];
    float pz[4] = {}, pn[4] = {};
    if (w < B) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { pz[i] = qkvz[(long long) w * LD + 2 * HK * S + 32 * S + h * S + 32 * i + lane]; pn[i] = normw[32 * i + lane]; }
    }
    for (int idx = t; idx < B * CHN; idx += NT) {
        const int tk = idx / CHN, c = idx % CHN;
        const int ch = c < S ? kh * S + c : c < 2 * S ? HK * S + kh * S + (c - S) : 2 * HK * S + h * S + (c - 2 * S);
        const float y = gdn_conv1_pg(qkvz + (long long) tk * LD, qkvz, conv, convw, pos0 + tk, pos0, ch, c >= 2 * S || h < HK);
        if (c < S) lq[tk][c] = y; else if (c < 2 * S) lk[tk][c - S] = y;
        else {
            lv[tk][c - 2 * S] = y;
            if (sav) sav[((long long) tk * 32 + h) * 258 + 128 + (c - 2 * S)] = y;
        }
    }
    __syncthreads();

    if (w < B) {
        const int tk = w;
        const float4 qv = *(const float4 *)(&lq[tk][lane * 4]), kv = *(const float4 *)(&lk[tk][lane * 4]);
        const float qss = gdn_sum128_pg(qv.x * qv.x, qv.y * qv.y, qv.z * qv.z, qv.w * qv.w);
        const float kss = gdn_sum128_pg(kv.x * kv.x, kv.y * kv.y, kv.z * kv.z, kv.w * kv.w);
        const float qs = 1.f / sqrtf(qss + eps), ks = 1.f / sqrtf(kss + eps);
        float4 q4, k4;
        q4.x = qv.x * qs; q4.y = qv.y * qs; q4.z = qv.z * qs; q4.w = qv.w * qs;
        k4.x = kv.x * ks; k4.y = kv.y * ks; k4.z = kv.z * ks; k4.w = kv.w * ks;
        const float kq = gdn_sum128_pg(q4.x * k4.x, q4.y * k4.y, q4.z * k4.z, q4.w * k4.w);
        const float al = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pa), tk)) + pdt;
        const float sp = al > 20.f ? al : log1pf(expf(al));
        const float eg = expf(sp * psa);
        const float beta = sigm_pg(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(pb), tk)));
        *(float4 *)(&lq[tk][lane * 4]) = q4; *(float4 *)(&lk[tk][lane * 4]) = k4;
        if (lane == 0) { lg[tk][0] = eg; lg[tk][1] = beta; lg[tk][2] = kq; }
        if (sav) {
            float * sv_out = sav + ((long long) tk * 32 + h) * 258;
            *(float4 *)(sv_out + lane * 4) = k4;
            if (lane == 0) { sv_out[256] = eg; sv_out[257] = beta; }
        }
    }
    __syncthreads();

    const float scale = 1.f / sqrtf((float) S);
    for (int tk = 0; tk < B; ++tk) {
        const float4 q4 = *(const float4 *)(&lq[tk][lane * 4]), k4 = *(const float4 *)(&lk[tk][lane * 4]);
        const float eg = lg[tk][0], beta = lg[tk][1], kq = lg[tk][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = j0 + r;
            const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
            const float dq = warp_sum(m[r].x * q4.x + m[r].y * q4.y + m[r].z * q4.z + m[r].w * q4.w);
            const float delta = (lv[tk][j] - eg * dk) * beta;
            float4 n;
            n.x = eg * m[r].x + k4.x * delta; n.y = eg * m[r].y + k4.y * delta;
            n.z = eg * m[r].z + k4.z * delta; n.w = eg * m[r].w + k4.w * delta;
            m[r] = n;
            const float o = gdn_o_pg(eg, dq, delta, kq, scale);
            if (lane == 0) lo[tk][j] = o;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) SST(st_out + (j0 + r) * S + lane * 4, m[r]);
    __syncthreads();

    if (w < B) {
        const int tk = w;
        float ov[4], ws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { ov[i] = lo[tk][32 * i + lane]; ws[i] = warp_sumsq_f_pg(ov[i]); }
        float oss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) oss += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ws[i]), 0));
        oss += 0.f; oss += 0.f; oss += 0.f; oss += 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = 32 * i + lane;
            const float y = ov[i] / sqrtf(oss / S + eps) * pn[i] * sigm_pg(pz[i]);
            if (outf) outf[(long long) tk * 4096 + h * S + e] = y;
            wave_quant_pg(y, outq, outd, tk * 4096 + h * S + e);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) gdn_replay_ms(
        float * __restrict__ state_base, long long state_slot_f, long long layer_stride, long long slot_stride,
        const int * __restrict__ slot_ids, const int * __restrict__ tok_off, const int * __restrict__ tok_cnt,
        const int * __restrict__ par, const int * __restrict__ nacc,
        const float * __restrict__ sav, long long sav_layer_stride) {
    constexpr int S = 128;
    const int s = blockIdx.z;
    const int B = tok_cnt[s], n = nacc[s];
    if (B <= 1 || n >= B - 1) return;
    __shared__ float sv[S];
    const int sl = slot_ids[s], off = tok_off[s];
    const int h = blockIdx.x, l = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    float * state = state_base + (long long) sl * state_slot_f;
    const float * st_in = state + (long long) l * layer_stride + (long long) par[s] * slot_stride + (long long) h * S * S;
    float * st_out = state + (long long) l * layer_stride + (long long)(1 - par[s]) * slot_stride + (long long) h * S * S;
    sav += (long long) l * sav_layer_stride + (long long) off * (32 * 258);
    float4 m[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) m[r] = SLD(st_in + (w * 16 + r) * S + lane * 4);
    for (int tk = 0; tk <= n; ++tk) {
        const float * sp = sav + ((long long) tk * 32 + h) * 258;
        __syncthreads();
        if (t < S) sv[t] = sp[128 + t];
        __syncthreads();
        const float4 k4 = *(const float4 *)(sp + lane * 4);
        const float eg = sp[256], beta = sp[257];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = w * 16 + r;
            const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
            const float delta = (sv[j] - eg * dk) * beta;
            float4 nn;
            nn.x = eg * m[r].x + k4.x * delta; nn.y = eg * m[r].y + k4.y * delta;
            nn.z = eg * m[r].z + k4.z * delta; nn.w = eg * m[r].w + k4.w * delta;
            m[r] = nn;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) SST(st_out + (w * 16 + r) * S + lane * 4, m[r]);
}

// 5.4 Multi-Slot Attention Prep & QSA Score/Select
static __device__ __forceinline__ void attn_prep_head_paged(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, int pos, int tk, int hb,
        _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot,
        long long hsk, long long hsv, int ctx, int kq8, int vq8, int krot, int vrot, const int * __restrict__ bt) {
    constexpr int D = 256, NH = 16;
    __shared__ float sx[D];
    __shared__ float red[32];
    __shared__ float shr[D];
    const int t = threadIdx.x;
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
        float theta = (float) pg_rope(bt, pos, i);
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
    }
    if (krot) r = fwht<256>(r, shr);
    if (isq) {
        q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
    } else {
        const int ppos = pg_pos(bt, pos);
        const int kv = hb - NH;
        uint8_t * kh = kc + kv * hsk;
        if (kq8) q8_store(r, (int8_t *) kh + k_off(ppos, t), (_Float16 *)(kh + (long long) ctx * 256) + (long long) ppos * 8 + (t >> 5));
        else ((_Float16 *) kh)[k_off(ppos, t)] = (_Float16) r;
        float v = row[NH * 2 * D + 2 * D + kv * D + t];
        if (vrot) v = fwht<64>(v, shr);
        uint8_t * vh = vc + kv * hsv;
        if (vq8) q8_store(v, (int8_t *) vh + v_off(ppos, t), (_Float16 *)(vh + (long long) ctx * 256) + v_sc_off(ppos, t));
        else ((_Float16 *) vh)[v_off(ppos, t)] = (_Float16) v;
    }
}

extern "C" __global__ void __launch_bounds__(256) attn_prep_ms(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pos_of,
        int ctx, _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot,
        long long hsk, long long hsv, int kq8, int vq8, int krot, int vrot,
        const int * __restrict__ bt_base, const int * __restrict__ slot_of, int max_pages) {
    const int hb = blockIdx.x, tk = blockIdx.y;
    const int sl = slot_of[tk];
    attn_prep_head_paged(qkv, ld, qnw, knw, kc, vc, pos_of[tk], tk, hb, q16, qscale, eps, theta_scale, n_rot,
                         hsk, hsv, ctx, kq8, vq8, krot, vrot, bt_base + (long long) sl * max_pages);
}

extern "C" __global__ void __launch_bounds__(512) q4_idx_prep_ms(
        const float * __restrict__ proj, const float * __restrict__ kn, const float * __restrict__ qn,
        _Float16 * __restrict__ raw_base, long long idxr_slot_h, _Float16 * __restrict__ pool,
        const int * __restrict__ pos_of, const int * __restrict__ slot_of, float * __restrict__ qout,
        float eps, float theta_scale, int n_rot, const int * __restrict__ bt_base, int max_pages) {
    const int tk = blockIdx.x, sl = slot_of[tk], pos = pos_of[tk];
    int off = tk;
    while (off > 0 && slot_of[off - 1] == sl) --off;
    idx_prep_paged_impl<true>(
        proj + (long long) tk * 640, kn, qn, raw_base + (long long) sl * idxr_slot_h, pool, pos,
        qout + (long long) tk * 512, eps, theta_scale, n_rot, proj + (long long) off * 640, pos_of[off],
        bt_base + (long long) sl * max_pages);
}

extern "C" __global__ void __launch_bounds__(512) q4_attn_idx_prep_ms(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pos_of,
        _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot,
        long long hsk, long long hsv, const float * __restrict__ iproj, const float * __restrict__ ikn,
        const float * __restrict__ iqn, _Float16 * __restrict__ raw_base, long long idxr_slot_h,
        _Float16 * __restrict__ pool, float * __restrict__ qidx, int ctx, int kq8, int vq8, int krot, int vrot,
        const int * __restrict__ bt_base, const int * __restrict__ slot_of, int max_pages) {
    const int tk = blockIdx.y, sl = slot_of[tk], pos = pos_of[tk];
    const int * bt = bt_base + (long long) sl * max_pages;
    if (blockIdx.x < 18) {
        if (threadIdx.x >= 256) return;
        attn_prep_head_paged(qkv, ld, qnw, knw, kc, vc, pos, tk, (int) blockIdx.x, q16, qscale, eps, theta_scale,
                             n_rot, hsk, hsv, ctx, kq8, vq8, krot, vrot, bt);
        return;
    }
    int off = tk;
    while (off > 0 && slot_of[off - 1] == sl) --off;
    idx_prep_paged_impl<true>(
        iproj + (long long) tk * 640, ikn, iqn, raw_base + (long long) sl * idxr_slot_h, pool, pos,
        qidx + (long long) tk * 512, eps, theta_scale, n_rot, iproj + (long long) off * 640, pos_of[off], bt);
}

extern "C" __global__ void __launch_bounds__(256) q4_idx_score_ms(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ pos_of, const int * __restrict__ slot_of,
        float * __restrict__ scores, int lds, int topk,
        const int * __restrict__ bt_base, int max_pages) {
    const int tk = blockIdx.y;
    const int pos = pos_of[tk];
    const int nvis = (pos + 1) >> 2;
    if (nvis <= topk) return;
    const int * bt = bt_base + (long long) slot_of[tk] * max_pages;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const float w = 1.f / sqrtf((float) IDX_D);
    float4 qv[IDX_H];
#pragma unroll
    for (int hh = 0; hh < IDX_H; ++hh) qv[hh] = *(const float4 *)(q + (long long) tk * 512 + hh * IDX_D + lane * 4);
    const int stride = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + wv; j < nvis; j += stride) {
        const uint2 kw = *(const uint2 *)(pool + (long long) pg_pool(bt, j) * IDX_D + lane * 4);
        const _Float16 * kh = (const _Float16 *) &kw;
        const float k0 = (float) kh[0], k1 = (float) kh[1], k2 = (float) kh[2], k3 = (float) kh[3];
        float sc = 0.f;
#pragma unroll
        for (int hh = 0; hh < IDX_H; ++hh) {
            const float qk = warp_sum(qv[hh].x * k0 + qv[hh].y * k1 + qv[hh].z * k2 + qv[hh].w * k3);
            sc += fmaxf(qk, 0.f) * w;
        }
        if (lane == 0) scores[(long long) tk * lds + j] = sc;
    }
}

// q4_idx_score_ms with the packed sums of idx_score_p_paged_impl (XTX_Q4_SCOREP); bit-identical
extern "C" __global__ void __launch_bounds__(256) q4_idx_score_p_ms(
        const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ pos_of, const int * __restrict__ slot_of,
        float * __restrict__ scores, int lds, int topk,
        const int * __restrict__ bt_base, int max_pages) {
    const int tk = blockIdx.y;
    const int pos = pos_of[tk];
    if (((pos + 1) >> 2) <= topk) return;
    idx_score_p_paged_impl<1>(pool, q + (long long) tk * 512, pos, scores + (long long) tk * lds, lds, bt_base + (long long) slot_of[tk] * max_pages);
}

extern "C" __global__ void __launch_bounds__(1024) q4_idx_select3_ms(
        const float * __restrict__ scores, int lds,
        const int * __restrict__ pos_of, const int * __restrict__ slot_of,
        int topk, int * __restrict__ sel, int sels,
        const int * __restrict__ bt_base, int max_pages) {
    const int tk = blockIdx.x;
    const int sl = slot_of[tk];
    idx_select_paged_impl3(scores + (long long) tk * lds, pos_of[tk], topk,
                           sel + (long long) tk * sels, bt_base + (long long) sl * max_pages);
}

// 5.5 Multi-Slot Sampling & History Push
static __device__ __forceinline__ uint32_t fkey_pg(float f) { const uint32_t b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : b | 0x80000000u; }
static __device__ __forceinline__ uint64_t mix64_pg(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
static __device__ __forceinline__ void radix_digit_pg(const uint32_t * hc, int & kk, int & dsel) {
    const int lane = threadIdx.x & 31;
    int c[8], s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { c[j] = (int) hc[255 - 8 * lane - j]; s += c[j]; }
    int inc = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up(inc, o, 32); if (lane >= o) inc += u; }
    const int exc = inc - s;
    int d = 0, acc = exc, found = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = 255 - 8 * lane - j;
        if (!found && dd >= 1) { if (acc + c[j] >= kk) { d = dd; found = 1; } else acc += c[j]; }
    }
    const unsigned long long m = __ballot(found);
    if (m) { const int fl = __ffsll((long long) m) - 1; d = __shfl(d, fl, 32); acc = __shfl(acc, fl, 32); }
    else { d = 0; acc = __shfl(inc, 31, 32) - (int) hc[0]; }
    kk -= acc; dsel = d;
}
static __device__ __forceinline__ void sample_tail_pg(const float * __restrict__ v, const int * __restrict__ id, int nn, int K,
        const float * __restrict__ sp, int rowpos, int * __restrict__ outp, uint32_t * hcnt, float * cv, int * ci, int & ncand, int & sel_sh, int & kk_sh) {
    const int t = threadIdx.x;
    uint32_t prefix = 0, pmask = 0; int kk = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hcnt[t] = 0;
        __syncthreads();
        for (int i = t; i < nn; i += 1024) {
            const uint32_t k = fkey_pg(v[i]);
            if ((k & pmask) == prefix) atomicAdd(&hcnt[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t < 32) { int d; radix_digit_pg(hcnt, kk, d); if (t == 0) { sel_sh = d; kk_sh = kk; } }
        __syncthreads();
        kk = kk_sh;
        prefix |= (uint32_t) sel_sh << shift; pmask |= 255u << shift;
        __syncthreads();
    }
    if (t == 0) { ncand = 0; hcnt[0] = 0; }
    __syncthreads();
    for (int i = t; i < nn; i += 1024) {
        const uint32_t k = fkey_pg(v[i]);
        const int tok = id ? id[i] : i;
        bool take = k > prefix;
        if (k == prefix) take = (int) atomicAdd(&hcnt[0], 1u) < ((tok & 1023) == 0 ? kk : K);
        if (take) { const int s = atomicAdd(&ncand, 1); if (s < SCAND) { cv[s] = v[i]; ci[s] = tok; } }
    }
    __syncthreads();
    const int nc = min(ncand, SCAND);
    if (t >= nc) { cv[t] = -INFINITY; ci[t] = 0x7fffffff; }
    __syncthreads();
    for (int k2 = 2; k2 <= SCAND; k2 <<= 1) {
        for (int j = k2 >> 1; j > 0; j >>= 1) {
            const int ix = t ^ j;
            if (ix > t) {
                const bool up = (t & k2) == 0;
                const float a = cv[t], b = cv[ix]; const int ia = ci[t], ib = ci[ix];
                const bool a_first = a > b || (a == b && ia < ib);
                if (up ? !a_first : a_first) { cv[t] = b; cv[ix] = a; ci[t] = ib; ci[ix] = ia; }
            }
            __syncthreads();
        }
    }
    if (t == 0) {
        int m = nc;
        const float topp = sp[3], minp = sp[4], temp = sp[1];
        if (topp < 1.f) {
            float z = 0.f;
            for (int i = 0; i < m; ++i) z += expf(cv[i] - cv[0]);
            float c = 0.f; int keep = m;
            for (int i = 0; i < m; ++i) { c += expf(cv[i] - cv[0]) / z; if (c >= topp) { keep = i + 1; break; } }
            m = max(1, keep);
        }
        if (minp > 0.f) {
            const float thr = cv[0] + logf(minp);
            int keep = 0;
            while (keep < m && cv[keep] >= thr) ++keep;
            m = max(1, keep);
        }
        const float it = temp > 0.f ? 1.f / temp : 1.f;
        float z = 0.f;
        for (int i = 0; i < m; ++i) z += expf((cv[i] - cv[0]) * it);
        const uint64_t seed = (uint64_t) __float_as_uint(sp[9]) | ((uint64_t) __float_as_uint(sp[10]) << 32);
        const uint64_t ctr = ((uint64_t) __float_as_uint(sp[11]) << 32) ^ (uint64_t) rowpos;
        const float u = (float)(mix64_pg(seed ^ mix64_pg(ctr)) >> 40) * (1.f / 16777216.f) * z;
        float c = 0.f; int pick = m - 1;
        for (int i = 0; i < m; ++i) { c += expf((cv[i] - cv[0]) * it); if (u < c) { pick = i; break; } }
        outp[0] = ci[pick];
    }
}

#define GP_ROW_PG(G) ((long long)(G) * (2 * SCAND + 1))
extern "C" __global__ void __launch_bounds__(1024) sample_b_ms(
        float * __restrict__ logits, int n, const float * __restrict__ sp_base,
        const int * __restrict__ hist_base, long long hist_slot_i, int hmask,
        const int * __restrict__ vt, const int * __restrict__ rng_pos, const int * __restrict__ slot_of,
        int * __restrict__ out, int * __restrict__ pcnt, float * gpart, unsigned * gcnt) {
    __shared__ uint32_t hcnt[256];
    __shared__ float cv[SCAND];
    __shared__ int ci[SCAND];
    __shared__ int ncand, sel_prefix_sh, kk_sh;
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ bool glast;
    __shared__ int off_sh[33];
    const int r = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, G = gridDim.x, g = blockIdx.x;
    const int sl = slot_of[r];
    const float * sp = sp_base + (long long) sl * 16;
    const int * hist = hist_base + (long long) sl * hist_slot_i;
    float * x = logits + (long long) r * n;
    const float rep = sp[5], fpen = sp[6], ppen = sp[7];
    const int win = (int) sp[8];
    const bool greedy = sp[0] != 0.f;
    const int topk = (int) sp[2];
    const int K = topk > 0 ? min(topk, SCAND) : SCAND;
    float * pr = gpart + (long long) r * GP_ROW_PG(G);

    if ((rep != 1.f || fpen != 0.f || ppen != 0.f) && win > 0) {
        const int hc = hist[hmask + 1];
        const int nh = min(hc, hmask + 1);
        int off = r;
        while (off > 0 && slot_of[off - 1] == sl) --off;
        const int lr = r - off;
        const int tot = nh + lr + 1;
        const int start = max(0, tot - win);
        int * c = pcnt + (long long) r * n;
        for (int j = start + t; j < tot; j += 1024) {
            const int tok = j < nh ? hist[(hc - nh + j) & hmask] : vt[off + (j - nh)];
            if (tok >= 0 && tok < n && (tok >> 10) % G == g) atomicAdd(&c[tok], 1);
        }
        __threadfence();
        __syncthreads();
        for (int j = start + t; j < tot; j += 1024) {
            const int tok = j < nh ? hist[(hc - nh + j) & hmask] : vt[off + (j - nh)];
            if (tok < 0 || tok >= n || (tok >> 10) % G != g) continue;
            const int cnt = atomicExch(&c[tok], 0);
            if (cnt > 0) {
                float l = x[tok];
                if (rep != 1.f) l = l <= 0.f ? l * rep : l / rep;
                l -= (float) cnt * fpen + (cnt > 0 ? ppen : 0.f);
                x[tok] = l;
            }
        }
        __threadfence();
        __syncthreads();
    }
    if (greedy) {
        float v = -INFINITY; int idx = 0x7fffffff;
        for (int i = g * 1024 + t; i < n; i += G * 1024) { const float a = x[i]; if (a > v) { v = a; idx = i; } }
        warp_amax_pg(v, idx);
        if (lane == 0) { bv[w] = v; bi[w] = idx; }
        __syncthreads();
        if (t < 32) { v = bv[t]; idx = bi[t]; warp_amax_pg(v, idx); }
        if (G == 1) { if (t == 0) out[r] = idx; return; }
        if (t == 0) {
            pr[g] = v; ((int *) pr)[G + g] = idx;
            __threadfence();
            glast = atomicAdd(gcnt + r, 1u) == (unsigned)(G - 1);
        }
        __syncthreads();
        if (!glast || t >= 32) return;
        __threadfence();
        v = -INFINITY; idx = 0x7fffffff;
        for (int i = t; i < G; i += 32) {
            const float a = __hip_atomic_load(pr + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const int ia = __hip_atomic_load((int *) pr + G + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (a > v || (a == v && ia < idx)) { v = a; idx = ia; }
        }
        warp_amax_pg(v, idx);
        if (t == 0) { out[r] = idx; gcnt[r] = 0; }
        return;
    }
    if (G == 1) { sample_tail_pg(x, nullptr, n, K, sp, rng_pos[r], out + r, hcnt, cv, ci, ncand, sel_prefix_sh, kk_sh); return; }

    uint32_t prefix = 0, pmask = 0; int kk = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hcnt[t] = 0;
        __syncthreads();
        for (int i = g * 1024 + t; i < n; i += G * 1024) {
            const uint32_t k = fkey_pg(x[i]);
            if ((k & pmask) == prefix) atomicAdd(&hcnt[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t < 32) { int d; radix_digit_pg(hcnt, kk, d); if (t == 0) { sel_prefix_sh = d; kk_sh = kk; } }
        __syncthreads();
        kk = kk_sh;
        prefix |= (uint32_t) sel_prefix_sh << shift; pmask |= 255u << shift;
        __syncthreads();
    }
    float * uv = pr; int * ui = (int *)(pr + (long long) G * SCAND); int * uc = (int *)(pr + 2LL * G * SCAND);
    if (t == 0) { ncand = 0; hcnt[0] = 0; }
    __syncthreads();
    for (int i = g * 1024 + t; i < n; i += G * 1024) {
        const float a = x[i];
        const uint32_t k = fkey_pg(a);
        bool take = k > prefix;
        if (k == prefix) take = (int) atomicAdd(&hcnt[0], 1u) < K;
        if (take) { const int s = atomicAdd(&ncand, 1); if (s < SCAND) { uv[g * SCAND + s] = a; ui[g * SCAND + s] = i; } }
    }
    __syncthreads();
    if (t == 0) {
        uc[g] = min(ncand, SCAND);
        __threadfence();
        glast = atomicAdd(gcnt + r, 1u) == (unsigned)(G - 1);
    }
    __syncthreads();
    if (!glast) return;
    __threadfence();
    if (t == 0) {
        int o = 0;
        for (int q = 0; q < G; ++q) { off_sh[q] = o; o += __hip_atomic_load(uc + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        off_sh[G] = o;
    }
    __syncthreads();
    const int nu = off_sh[G];
    for (int q = 0; q < G; ++q) {
        const int c = off_sh[q + 1] - off_sh[q];
        float a = 0.f; int ia = 0;
        if (t < c) { a = __hip_atomic_load(uv + q * SCAND + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                     ia = __hip_atomic_load(ui + q * SCAND + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        __syncthreads();
        if (t < c) { uv[off_sh[q] + t] = a; ui[off_sh[q] + t] = ia; }
        __syncthreads();
    }
    __threadfence();
    sample_tail_pg(uv, ui, nu, K, sp, rng_pos[r], out + r, hcnt, cv, ci, ncand, sel_prefix_sh, kk_sh);
    if (t == 0) gcnt[r] = 0;
}

extern "C" __global__ void __launch_bounds__(32) q4_hist_push_ms(
        const int * __restrict__ toks, const int * __restrict__ slot_of, int B,
        int * __restrict__ hist_base, long long hist_slot_i, int hmask) {
    if (threadIdx.x != 0) return;
    for (int r = 0; r < B; ++r) {
        int * hist = hist_base + (long long) slot_of[r] * hist_slot_i;
        int hc = hist[hmask + 1];
        hist[hc & hmask] = toks[r];
        hist[hmask + 1] = hc + 1;
    }
}

// ============================================================================
// 6. Multi-Slot Batched MTP (M5)
// ============================================================================

static __device__ __forceinline__ void amax_block_pg(float & v, int & idx, float * bv, int * bi) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    warp_amax_pg(v, idx);
    if (lane == 0) { bv[w] = v; bi[w] = idx; }
    __syncthreads();
    if (t < 32) {
        v = t < 8 ? bv[t] : -INFINITY;
        idx = t < 8 ? bi[t] : 0x7fffffff;
        warp_amax_pg(v, idx);
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_mtp_in_draft_ms(
        const uint8_t * __restrict__ W, const int * __restrict__ tok_base, const int * __restrict__ tok_off,
        const int * __restrict__ dtok, const int * __restrict__ slot_ids,
        const float * __restrict__ pend_base, const float * __restrict__ hrows,
        const float * __restrict__ enorm, const float * __restrict__ hnorm,
        float eps, int8_t * __restrict__ xq, float * __restrict__ xd,
        int use_hrows, int nv, unsigned * err) {
    __shared__ float red[32];
    __shared__ float e[D_EMBD];
    const int t = blockIdx.x, tid = threadIdx.x, s = blockIdx.y >> 1, half = blockIdx.y & 1;
    const long long base = ((long long) t * HC + s) * 2 * D_EMBD + half * D_EMBD;
    if (half == 0) {
        const int token = use_hrows ? dtok[t] : tok_base[tok_off[t]];
        const uint8_t * row = W + (long long) q4_tok_pg(token, nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
        if (tid < 64) {
            float o[32];
            T_IQ4_NL::deq(row + tid * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
            for (int i = 0; i < 32; ++i) e[tid * 32 + i] = o[i];
        }
        __syncthreads();
        float ess = 0.f;
        for (int i = tid; i < D_EMBD; i += 256) ess += e[i] * e[i];
        ess = block_sum<256>(ess, red);
        const float es = 1.f / sqrtf(ess / D_EMBD + eps);
        for (int i = tid; i < D_EMBD; i += 256) wave_quant_pg(e[i] * es * enorm[i], xq, xd, (int)(base + i));
    } else {
        const float * hr = use_hrows ? (hrows + (long long) t * HC_D)
                                     : (pend_base + (long long) slot_ids[t] * HC_D);
        float hss = 0.f;
        for (int i = tid; i < HC_D; i += 256) hss += hr[i] * hr[i];
        hss = block_sum<256>(hss, red);
        const float hs = 1.f / sqrtf(hss / HC_D + eps);
        for (int i = tid; i < D_EMBD; i += 256) wave_quant_pg(hr[s * D_EMBD + i] * hs * hnorm[s * D_EMBD + i], xq, xd, (int)(base + i));
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_argmax_rows_map_ms(
        const float * __restrict__ x, int n, const int * __restrict__ map, const int * __restrict__ tok_off,
        int step1, int * __restrict__ tok_base, int * __restrict__ dtok, float * part, unsigned * cnt) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ bool last;
    const int r = blockIdx.y, G = gridDim.x, t = threadIdx.x;
    const float * xr = x + (long long) r * n;
    float v = -INFINITY; int idx = 0x7fffffff;
    for (int i = blockIdx.x * 256 + t; i < n; i += G * 256) {
        const float a = xr[i];
        if (a > v) { v = a; idx = i; }
    }
    amax_block_pg(v, idx, bv, bi);
    float * pv = part + r * G;
    int * pi = (int *)(part + gridDim.y * G) + r * G;
    if (t == 0) {
        pv[blockIdx.x] = v; pi[blockIdx.x] = idx;
        __threadfence();
        last = atomicAdd(cnt + r, 1u) == (unsigned)(G - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    v = t < G ? __hip_atomic_load(pv + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    idx = t < G ? __hip_atomic_load(pi + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0x7fffffff;
    __syncthreads();
    amax_block_pg(v, idx, bv, bi);
    if (t == 0) {
        const int res = (map && (unsigned) idx < (unsigned) n) ? map[idx] : idx;
        dtok[r] = res;
        tok_base[tok_off[r] + step1] = res;
        cnt[r] = 0;
    }
}

extern "C" __global__ void __launch_bounds__(256) q4_mtp_in_ingest_ms(
        const uint8_t * __restrict__ W, const int * __restrict__ tok, const int * __restrict__ slot_of,
        const float * __restrict__ pend_base, const float * __restrict__ hrows,
        const float * __restrict__ enorm, const float * __restrict__ hnorm,
        float eps, int8_t * __restrict__ xq, float * __restrict__ xd, int nv, unsigned * err) {
    __shared__ float red[32];
    __shared__ float e[D_EMBD];
    const int tk = blockIdx.x, tid = threadIdx.x, s = blockIdx.y >> 1, half = blockIdx.y & 1;
    const long long base = ((long long) tk * HC + s) * 2 * D_EMBD + half * D_EMBD;
    if (half == 0) {
        const uint8_t * row = W + (long long) q4_tok_pg(tok[tk], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
        if (tid < 64) {
            float o[32];
            T_IQ4_NL::deq(row + tid * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
            for (int i = 0; i < 32; ++i) e[tid * 32 + i] = o[i];
        }
        __syncthreads();
        float ess = 0.f;
        for (int i = tid; i < D_EMBD; i += 256) ess += e[i] * e[i];
        ess = block_sum<256>(ess, red);
        const float es = 1.f / sqrtf(ess / D_EMBD + eps);
        for (int i = tid; i < D_EMBD; i += 256) wave_quant_pg(e[i] * es * enorm[i], xq, xd, (int)(base + i));
    } else {
        const int sl = slot_of[tk];
        const bool is_first = (tk == 0) || (slot_of[tk - 1] != sl);
        const float * hr = is_first ? (pend_base + (long long) sl * HC_D)
                                    : (hrows + (long long)(tk - 1) * HC_D);
        float hss = 0.f;
        for (int i = tid; i < HC_D; i += 256) hss += hr[i] * hr[i];
        hss = block_sum<256>(hss, red);
        const float hs = 1.f / sqrtf(hss / HC_D + eps);
        for (int i = tid; i < D_EMBD; i += 256) wave_quant_pg(hr[s * D_EMBD + i] * hs * hnorm[s * D_EMBD + i], xq, xd, (int)(base + i));
    }
}

extern "C" __global__ void __launch_bounds__(512) q4_ingest_kv_idx_prep_ms(
        const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw,
        uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pos_of,
        _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot,
        long long hsk, long long hsv, const float * __restrict__ iproj, const float * __restrict__ ikn,
        const float * __restrict__ iqn, _Float16 * __restrict__ raw_base, long long idxr_slot_h,
        _Float16 * __restrict__ pool, float * __restrict__ qidx, int ctx, int kq8, int vq8, int krot, int vrot,
        const int * __restrict__ bt_base, const int * __restrict__ slot_of, int max_pages) {
    const int tk = blockIdx.y, sl = slot_of[tk], pos = pos_of[tk];
    const int * bt = bt_base + (long long) sl * max_pages;
    if (blockIdx.x < 2) {
        if (threadIdx.x >= 256) return;
        attn_prep_head_paged(qkv, ld, qnw, knw, kc, vc, pos, tk, 16 + (int) blockIdx.x, q16, qscale, eps, theta_scale,
                             n_rot, hsk, hsv, ctx, kq8, vq8, krot, vrot, bt);
        return;
    }
    int off = tk;
    while (off > 0 && slot_of[off - 1] == sl) --off;
    idx_prep_paged_impl<true>(
        iproj + (long long) tk * 640, ikn, iqn, raw_base + (long long) sl * idxr_slot_h, pool, pos,
        qidx + (long long) tk * 512, eps, theta_scale, n_rot, iproj + (long long) off * 640, pos_of[off], bt);
}

extern "C" __global__ void __launch_bounds__(32) spec_accept_ms(
        const int * __restrict__ vt, const int * __restrict__ st,
        const int * __restrict__ tok_off, const int * __restrict__ tok_cnt,
        int S, int * __restrict__ nacc, int * __restrict__ next_tok) {
    const int s = threadIdx.x;
    if (s >= S) return;
    const int off = tok_off[s], cnt = tok_cnt[s];
    int n = 0;
    while (n < cnt - 1 && vt[off + n + 1] == st[off + n]) ++n;
    nacc[s] = n;
    next_tok[s] = st[off + n];
}

extern "C" __global__ void __launch_bounds__(32) q4_hist_push_acc_ms(
        const int * __restrict__ vt, const int * __restrict__ slot_ids, const int * __restrict__ tok_off,
        const int * __restrict__ nacc, int S, int * __restrict__ hist_base, long long hist_slot_i, int hmask) {
    const int s = threadIdx.x;
    if (s >= S) return;
    const int sl = slot_ids[s], off = tok_off[s], n = nacc[s];
    int * hist = hist_base + (long long) sl * hist_slot_i;
    int hc = hist[hmask + 1];
    for (int i = 0; i <= n; ++i) {
        hist[hc & hmask] = vt[off + i];
        ++hc;
    }
    hist[hmask + 1] = hc;
}

extern "C" __global__ void __launch_bounds__(256) q4_update_pend_ms(
        const float * __restrict__ r, const int * __restrict__ slot_ids, const int * __restrict__ tok_off,
        const int * __restrict__ nacc, int S, float * __restrict__ pend_base) {
    const int s = blockIdx.x;
    if (s >= S) return;
    const int sl = slot_ids[s];
    const int row = tok_off[s] + (nacc ? nacc[s] : 0);
    const float * src = r + (long long) row * HC_D;
    float * dst = pend_base + (long long) sl * HC_D;
    for (int i = threadIdx.x; i < HC_D; i += 256) dst[i] = src[i];
}
