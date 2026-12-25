#pragma once
// ---------------------------------------------------------------------------------------------------------------------
// Prefill attention of Muse-Glimmer (head dim 128, 16 query heads per KV head; docs/models/muse-glimmer.md 11.16): WMMA
// flash attention over the linear f16 KV cache of the dense engine. The KV layout and the partials are those of
// dn::attn_dec<128, 16, true> (kernels/models/dense/common/attn_dense.h). The merge is dn::attn_merge, gated.
// Grid (n_kv, NS, ceil(T / NW)), NW waves. Wave w works on one token (blockIdx.z * NW + w): the 16 query heads of the KV
// head are the 16 WMMA columns, so the causal limit and the window are the same for a full wave. The waves of a workgroup
// share the K and V rows: a block of 64 keys is read one time from the cache into LDS (K rows, V transposed).
//   S^T (16 keys x 16 heads) = K (16 keys x 128) * Q^T, then the online softmax of each head,
//   O^T (128 x 16 heads) += V^T (128 x 16 keys) * P^T; 8 WMMAs each for 16 keys.
// The blocks start at multiples of 64 positions and a key outside the visible range of a token has the weight 0.
// slot_p: the tokens are of sequence slot_p[0] (caches [slot][n_kv][kv_ctx][D]); null: the first one.
// Rounding differs from dn::attn_dec (f16 q * scale and f16 weights; f32 sums): the Tier 1 test bounds the difference.
#include "lib/wmma.h"
#include "models/dense/common/attn_dense.h"
#include "models/dense/muse/mattn_dec.h"
#include "models/dense/muse/vq8.h"

// e^x for x <= 0 (one v_exp; the weights are rounded to f16)
static __device__ __forceinline__ float exp_w(float x) {
    return __builtin_amdgcn_exp2f(x * 1.44269504f);
}
// TREE: the tokens are the rows of a tree of drafts (row 0: its root). Row z is stored at position pos_p[0] + z, its position in the text is
// tpos[z], and it sees the keys before the tree and the rows of the bit mask anc[z] (its ancestors and itself).
// Q8: the V cache of vq8.h, KQ8: also the K cache (global layers only).
template <int NW, bool TREE = false, bool Q8 = false, bool KQ8 = false>
static __device__ __forceinline__ void mattn_pre(const float * __restrict__ q, int q_stride, const _Float16 * __restrict__ kc,
        const _Float16 * __restrict__ vc, int kv_ctx, int win, const int * __restrict__ pos_p, float scale, float * __restrict__ op,
        float * __restrict__ ml, int T, const int * __restrict__ slot_p, const int * __restrict__ tpos = nullptr, const int * __restrict__ anc = nullptr) {
    constexpr int D = 128, G = 16, DC = D / 16, KB = 64, NT = NW * 32;
    // LDS has 32 banks of 4 bytes. The 16 rows of a WMMA fragment are read at the same time: with rows of 256 or 128 bytes they all are in
    // the same 4 banks, and the full kernel was 3.5 times slower. 16 bytes more for each row spread them over all the banks. The lanes that
    // store V write the dims 0, 8, 16 ... at the same time (8 rows = a multiple of 32 banks): 16 bytes more after each 8 rows of V
    __shared__ __attribute__((aligned(16))) uint4 ks[KB][D / 8 + 1];     // K rows of the block [key][8 dims]
    __shared__ __attribute__((aligned(16))) uint32_t vt[D * (KB / 2 + 4) + D / 2];  // V transposed [dim][key pair]
    constexpr int VR = KB / 2 + 4, VC = 16 * VR + 8;                      // words of a V row, of 16 V rows
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    const int h = blockIdx.x, s = blockIdx.y, NS = gridDim.y, nh = gridDim.x * G;
    const int z0 = blockIdx.z * NW, z = z0 + w, pos0 = pos_p[0];
    const bool on = z < T;                                               // wave-uniform
    const int pos = pos0 + z;
    const uint32_t vis = TREE ? (uint32_t) anc[on ? z : z0] : 0;
    const int p0 = win > 0 ? max((TREE ? tpos[on ? z : z0] : pos) - win + 1, 0) : 0;                  // the visible keys of the wave's token: p0 .. pos
    const int end = pos0 + min(z0 + NW, T);                              // keys of the workgroup: beg .. end - 1
    const int beg = (win > 0 ? max(pos0 + (TREE ? 0 : z0) - win + 1, 0) : 0) & ~(KB - 1);
    const int span = ((end - beg + NS - 1) / NS + KB - 1) & ~(KB - 1);
    const int j0 = beg + s * span, j1 = min(j0 + span, end);
    h16x16 qf[DC];
    {
        const float4 * qh = (const float4 *)(q + (size_t)(on ? z : z0) * q_stride + (size_t)(h * G + col) * D);
#pragma unroll
        for (int c = 0; c < DC; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = qh[4 * c + i];
                qf[c][4 * i] = (_Float16)(v.x * scale); qf[c][4 * i + 1] = (_Float16)(v.y * scale);
                qf[c][4 * i + 2] = (_Float16)(v.z * scale); qf[c][4 * i + 3] = (_Float16)(v.w * scale);
            }
    }
    float m = -INFINITY, l = 0.f;
    f32x8 o[DC];
#pragma unroll
    for (int c = 0; c < DC; ++c) o[c] = f32x8{};
    const size_t kvh = (slot_p ? (size_t) slot_p[0] * gridDim.x : 0) + h;
    const _Float16 * kh = kc + kvh * kv_ctx * D;
    const _Float16 * vh = vc + kvh * kv_ctx * D;
    for (int jb = j0; jb < j1; jb += KB) {
        // the K and V rows of the block -> LDS. A key that is not stored yet (nk <= key) reads the first key of the block and becomes zero
        const int sb = jb % kv_ctx, nk = j1 - jb;
        auto row = [&](const _Float16 * b, int i, int e) __attribute__((always_inline)) {
            const int x = sb + (i < nk ? i : 0);
            const uint4 v = *(const uint4 *)(b + (size_t)(x >= kv_ctx ? x - kv_ctx : x) * D + 8 * e);
            const uint32_t k = i < nk ? ~0u : 0u;
            return uint4{v.x & k, v.y & k, v.z & k, v.w & k};
        };
#pragma unroll
        for (int it = tid; it < KB * D / 8; it += NT) {
            if constexpr (KQ8) {
                const int i = it >> 4, x = sb + (i < nk ? i : 0);
                const uint8_t * khq = (const uint8_t *) kc + kvh * kv_ctx * VQ8_ROW;
                const uint4 v = kq8_row(khq, x, it & 15, kq8_scales(khq, kv_ctx, x));
                const uint32_t k = i < nk ? ~0u : 0u;
                ks[i][it & 15] = uint4{v.x & k, v.y & k, v.z & k, v.w & k};
            } else ks[it >> 4][it & 15] = row(kh, it >> 4, it & 15);
        }
#pragma unroll
        for (int it = tid; it < KB / 2 * D / 8; it += NT) {
            const int kp = it >> 4, e = it & 15;
            uint4 a, b;
            if constexpr (Q8) vq8_pair((const uint8_t *) vc, kvh, kv_ctx, sb + (2 * kp < nk ? 2 * kp : 0), e, 2 * kp < nk, 2 * kp + 1 < nk, a, b);
            else { a = row(vh, 2 * kp, e); b = row(vh, 2 * kp + 1, e); }
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                vt[e * (8 * VR + 4) + kp + 2 * r * VR] = (av[r] & 0xffffu) | (bv[r] << 16);
                vt[e * (8 * VR + 4) + kp + (2 * r + 1) * VR] = (av[r] >> 16) | (bv[r] & 0xffff0000u);
            }
        }
        __syncthreads();
        if (on && jb <= pos && jb + KB > p0) {                           // wave-uniform: some key of the block is visible
            f32x8 st[KB / 16];
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt) st[pt] = f32x8{};
#pragma unroll
            for (int c = 0; c < DC; ++c)
#pragma unroll
                for (int pt = 0; pt < KB / 16; ++pt) st[pt] = wmma(frag_x16f((const _Float16 *) &ks[pt * 16 + col][2 * c]), qf[c], st[pt]);
            // element v of tile pt: key jb + 16 pt + 2 v + hi, head col
            float mx = -INFINITY;
            if (TREE && jb + KB > pos0)                                  // the last blocks: no row of another branch
#pragma unroll 1
                for (int i = 0; i < NW * 2; ++i) {
                    const int j = pos0 + i - jb;                         // key pos0 + i: element (j % 16) / 2 of tile j / 16, lanes with hi = j % 2
                    if (!((vis >> i) & 1) && j >= 0 && j < KB && (j & 1) == hi)
#pragma unroll
                        for (int e = 0; e < KB / 2; ++e) if (e == j >> 1) st[e >> 3][e & 7] = -INFINITY;
                }
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = jb + 16 * pt + 2 * v + hi;
                    if ((unsigned)(j - p0) > (unsigned)(pos - p0)) st[pt][v] = -INFINITY;
                    mx = fmaxf(mx, st[pt][v]);
                }
            mx = fmaxf(mx, xshf<16>(mx));                                // finite: a key of the block is visible
            const float mn = fmaxf(m, mx), corr = mn == m ? 1.f : exp_w(m - mn);
            m = mn;
            float ls = 0.f;
            h16x16 pb[KB / 16];
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float a = exp_w(st[pt][2 * v] - mn), b = exp_w(st[pt][2 * v + 1] - mn);
                    ls += a; ls += b;
                    // keys 4 v + hi and 4 v + 2 + hi; the partner lane has the other two
                    const uint32_t own = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) a) | ((uint32_t) __builtin_bit_cast(uint16_t, (_Float16) b) << 16);
                    const uint32_t oth = mx16(own), e = hi ? oth : own, f = hi ? own : oth;
                    pb[pt][4 * v] = __builtin_bit_cast(_Float16, (uint16_t) e); pb[pt][4 * v + 1] = __builtin_bit_cast(_Float16, (uint16_t) f);
                    pb[pt][4 * v + 2] = __builtin_bit_cast(_Float16, (uint16_t)(e >> 16)); pb[pt][4 * v + 3] = __builtin_bit_cast(_Float16, (uint16_t)(f >> 16));
                }
            l = l * corr + ls;
            if (!__all(corr == 1.f))
#pragma unroll
                for (int c = 0; c < DC; ++c) o[c] *= corr;
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt)
#pragma unroll
                for (int c = 0; c < DC; ++c) o[c] = wmma(frag_x16f((const _Float16 *) (&vt[col * VR + (col >> 3) * 4] + c * VC + 8 * pt)), pb[pt], o[c]);
        }
        __syncthreads();
    }
    if (!on) return;
    l += xshf<16>(l);
    const size_t r = ((size_t)(z * nh + h * G + col)) * NS + s;
#pragma unroll
    for (int c = 0; c < DC; ++c)
#pragma unroll
        for (int v = 0; v < 8; ++v) op[r * D + 16 * c + 2 * v + hi] = o[c][v];
    if (hi == 0) { ml[2 * r] = m; ml[2 * r + 1] = l; }
}
