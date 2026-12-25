#pragma once
#include "lib/wmma.h"
#include "models/dense/common/attn_dense.h"
#include "models/dense/muse/vq8.h"

// ---------------------------------------------------------------------------------------------------------------------
// Decode attention of Muse-Glimmer (head dim 128, 16 query heads per KV head; docs/models/muse-glimmer.md 11.16): WMMA
// split-K flash decode over the linear f16 KV cache of the dense engine (layout and partials as dn::attn_dec in
// kernels/models/dense/common/attn_dense.h; the merge is dn::attn_merge, gated). Window and global layers (win 0).
// Grid (n_kv, NS), 4 waves. A split has ceil(visible / NS) tokens rounded up to 64 (4 waves x 16 keys): the grid is fixed
// (one captured graph for every position) and the splits after the last token write an empty partial.
// One wave works on 16 keys at a time, without workgroup barriers, with its own running maximum and sum:
//   S^T (16 keys x 16 heads) = K (16 keys x 128) * Q^T: 8 WMMAs; A = the K rows read from the cache (one b128 per lane),
//   B = the 16 query heads of the KV group (f16 of q * scale, in registers). A lane holds one head (lane % 16) and 8 keys.
//   O^T (128 x 16 heads) += V^T (128 x 16 keys) * P^T: 8 WMMAs; V^T from a per-wave LDS tile (the V rows are read with
//   b128 loads and stored transposed), P^T = f16 of exp(s - m) (the two lane halves exchange their 8 keys).
// At the end the 4 waves combine their (m, l, O) in LDS into the partial of the split.
// Rounding differs from dn::attn_dec (f16 q * scale and f16 p; f32 accumulation): the Tier 1 test bounds the difference.

static __device__ __forceinline__ uint32_t mx16(uint32_t v) {   // the value of lane l ^ 16
    return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, false);
}
static __device__ __forceinline__ float mx16f(float v) { return __uint_as_float(mx16(__float_as_uint(v))); }

// V 0: decode, one token. V 1: verify, row blockIdx.z of a batch (q row z at z * q_stride, partials of row z after those of
// row z - 1): the token at position pos_p[z] of sequence slot_p[z], computed as in V 0. V 2: blocks of B tokens (B % 4 == 0)
// without a causal limit (the DFlash drafter), one block per sequence: 4 query heads per KV head, so the 16 columns are the
// heads of 4 tokens (blockIdx.z * 4 ..); the tokens of a block see the keys up to the last position of the block, and no key
// before their own window. The caches of the sequences follow each other: [slot][n_kv][kv_ctx][D].
// Q8: the V cache of vq8.h, KQ8: also the K cache (global layers only).
template <int V, bool Q8 = false, bool KQ8 = false>
static __device__ __forceinline__ void mattn_dec(const float * __restrict__ q, int q_stride, const _Float16 * __restrict__ kc,
        const _Float16 * __restrict__ vc, int kv_ctx, int win, const int * __restrict__ pos_p, float scale, float * __restrict__ op,
        float * __restrict__ ml, const int * __restrict__ slot_p, int B) {
    constexpr int D = 128, G = 16, NW = 4, KT = 16, CH = NW * KT, OS = D + 1;
    __shared__ uint32_t vt[NW][D][KT / 2];          // V^T tile of each wave: [d][key pair] (16 KB)
    __shared__ float os[NW][G][OS];                 // O of each wave (33 KB)
    __shared__ float msh[NW][G], lsh[NW][G];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    const int h = blockIdx.x, s = blockIdx.y, NS = gridDim.y;
    const int z = V ? blockIdx.z : 0, t0 = V == 2 ? z * 4 : z, tc = V == 2 ? col >> 2 : 0;
    const int pos = V == 2 ? pos_p[t0 / B * B] + B - 1 : pos_p[t0];      // the last visible key
    const int posq = V == 2 ? pos_p[t0] : pos;                                     // position of the first query token
    int p0 = win > 0 ? posq - win + 1 : 0;
    if (p0 < 0) p0 = 0;
    if (pos - p0 + 1 > kv_ctx) p0 = pos - kv_ctx + 1;   // never read a slot twice (as dn::attn_dec)
    const int nt = pos - p0 + 1;
    int chunk = (nt + NS - 1) / NS;
    chunk = (chunk + CH - 1) / CH * CH;
    const int j0 = p0 + s * chunk, j1 = min(j0 + chunk, pos + 1);
    // B fragments of Q^T: lane column = head col, the 16 dims of chunk c (both lane halves hold the full row)
    h16x16 qf[D / 16];
    {
        const float4 * qh = (const float4 *)(q + (V == 0 ? (size_t)(h * G + col) * D :
            V == 1 ? (size_t) z * q_stride + (size_t)(h * G + col) * D : (size_t)(t0 + tc) * q_stride + (size_t)(h * 4 + (col & 3)) * D));
#pragma unroll
        for (int c = 0; c < D / 16; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = qh[4 * c + i];
                qf[c][4 * i] = (_Float16)(v.x * scale); qf[c][4 * i + 1] = (_Float16)(v.y * scale);
                qf[c][4 * i + 2] = (_Float16)(v.z * scale); qf[c][4 * i + 3] = (_Float16)(v.w * scale);
            }
    }
    float m = -INFINITY, l = 0.f;
    f32x8 o[D / 16];
#pragma unroll
    for (int c = 0; c < D / 16; ++c) o[c] = f32x8{};
    const size_t kvh = (V ? (size_t) slot_p[t0] * gridDim.x : 0) + h;
    const _Float16 * kh = kc + kvh * kv_ctx * D;
    const _Float16 * vh = vc + kvh * kv_ctx * D;
    for (int jt = j0 + w * KT; jt < j1; jt += CH) {
        // V tile -> LDS, transposed: item = (key pair kp, dims 8 db .. 8 db + 7); a key after j1 gives zeros (an unused slot
        // may hold any bits, and 0 * NaN is NaN)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int it = lane + 32 * i, kp = it & 7, db = it >> 3, pa = jt + 2 * kp, pb = pa + 1;
            uint4 a = {0u, 0u, 0u, 0u}, b = {0u, 0u, 0u, 0u};
            if constexpr (Q8) {
                if (pa < j1) vq8_pair((const uint8_t *) vc, kvh, kv_ctx, pa, db, true, pb < j1, a, b);
            } else {
                if (pa < j1) a = *(const uint4 *)(vh + (size_t)(pa % kv_ctx) * D + 8 * db);
                if (pb < j1) b = *(const uint4 *)(vh + (size_t)(pb % kv_ctx) * D + 8 * db);
            }
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                vt[w][8 * db + 2 * e][kp] = (av[e] & 0xffffu) | (bv[e] << 16);
                vt[w][8 * db + 2 * e + 1][kp] = (av[e] >> 16) | (bv[e] & 0xffff0000u);
            }
        }
        // S^T: A row = key col (a key after j1 reads the first key of the tile; its score is masked)
        const int pk = jt + col < j1 ? jt + col : jt;
        const _Float16 * kr = kh + (size_t)(pk % kv_ctx) * D;
        f32x8 st = f32x8{};
        if constexpr (KQ8) {
            const uint8_t * khq = (const uint8_t *) kc + kvh * kv_ctx * VQ8_ROW;
            const uint2 ksc = kq8_scales(khq, kv_ctx, pk);
#pragma unroll
            for (int c = 0; c < D / 16; ++c) st = wmma(frag_mine(kq8_row(khq, pk, 2 * c + hi, ksc), hi), qf[c], st);
        } else
#pragma unroll
        for (int c = 0; c < D / 16; ++c) st = wmma(frag_x16(kr + 16 * c, hi), qf[c], st);
        // element v: key 2 v + hi of the tile, head col
        float tmax = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) { if (jt + 2 * v + hi >= j1 || (V == 2 && jt + 2 * v + hi < posq + tc - win + 1)) st[v] = -INFINITY; tmax = fmaxf(tmax, st[v]); }
        tmax = fmaxf(tmax, mx16f(tmax));   // key jt is visible: finite
        const float mn = fmaxf(m, tmax), alpha = m == -INFINITY ? 0.f : expf(m - mn);
        m = mn;
        _Float16 pv[8];
        float ps = 0.f;
#pragma unroll
        for (int v = 0; v < 8; ++v) { pv[v] = (_Float16)(st[v] == -INFINITY ? 0.f : expf(st[v] - mn)); ps += (float)pv[v]; }
        ps += mx16f(ps);
        l = l * alpha + ps;
#pragma unroll
        for (int c = 0; c < D / 16; ++c) o[c] *= alpha;
        // B fragment of P^T: lane column = head col, keys 0..15 (own keys 2 v + hi, the partner's 2 v + 1 - hi)
        h16x16 pf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t own = (uint32_t)__builtin_bit_cast(uint16_t, pv[2 * j]) | ((uint32_t)__builtin_bit_cast(uint16_t, pv[2 * j + 1]) << 16);
            const uint32_t oth = mx16(own);
            const _Float16 o0 = __builtin_bit_cast(_Float16, (uint16_t)(oth & 0xffffu)), o1 = __builtin_bit_cast(_Float16, (uint16_t)(oth >> 16));
            pf[4 * j] = hi ? o0 : pv[2 * j];         pf[4 * j + 1] = hi ? pv[2 * j] : o0;
            pf[4 * j + 2] = hi ? o1 : pv[2 * j + 1]; pf[4 * j + 3] = hi ? pv[2 * j + 1] : o1;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int c = 0; c < D / 16; ++c) o[c] = wmma(frag_x16f((const _Float16 *)&vt[w][16 * c + col][0]), pf, o[c]);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        __builtin_amdgcn_wave_barrier();
    }
    // O^T element v of chunk c: dim 16 c + 2 v + hi, head col
#pragma unroll
    for (int c = 0; c < D / 16; ++c)
#pragma unroll
        for (int v = 0; v < 8; ++v) os[w][col][16 * c + 2 * v + hi] = o[c][v];
    if (hi == 0) { msh[w][col] = m; lsh[w][col] = l; }
    __syncthreads();
    const int hh = tid >> 3, d0 = (tid & 7) * 16,
        hq = V == 0 ? h * G + hh : V == 1 ? (z * gridDim.x + h) * G + hh : (t0 + (hh >> 2)) * gridDim.x * 4 + h * 4 + (hh & 3);
    float M = -INFINITY;
#pragma unroll
    for (int i = 0; i < NW; ++i) M = fmaxf(M, msh[i][hh]);
    float ew[NW], L = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) { ew[i] = msh[i][hh] == -INFINITY ? 0.f : expf(msh[i][hh] - M); L += ew[i] * lsh[i][hh]; }
    float * opr = op + ((size_t)hq * NS + s) * D;
#pragma unroll
    for (int d = d0; d < d0 + 16; ++d) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i) a += ew[i] * os[i][hh][d];
        opr[d] = a;
    }
    if ((tid & 7) == 0) { ml[((size_t)hq * NS + s) * 2] = M; ml[((size_t)hq * NS + s) * 2 + 1] = M == -INFINITY ? 0.f : L; }
}

