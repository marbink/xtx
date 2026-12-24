// Muse-Glimmer kernels of the dense family (code object `dense_muse`; manifests/muse.manifest): the Q4_K embedding, the
// LM head scale and soft cap, the QK-norm of the batched prefill, and the WMMA attention (prefill and decode). The common dense kernels are in
// kernels/models/dense/common/dense.hip; the launch code is src/models/dense/muse/kernels.rs. The same includes and flags
// as dense.hip (the kernels moved from there with their code unchanged).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "lib/wave.h"

// token ids tok[0..T) -> rows of a Q4_K [n_vocab][n] table (n % 256 == 0), dequantised to y[T][n] (f32); an id out of
// range gives a row of zeros. Block layout of ggml block_q4_K: d @0, dmin @2, scales[12] @4, qs[128] @16; element i of a
// block is sub-block c = i / 32 (pair j = c / 2, low nibble for c even, high for c odd) at qs[32 j + i % 32]. Value =
// (d * sc_c) * q - (dmin * m_c), each product and the difference rounded to f32 (no fused multiply-add), as ggml's
// dequantize_row_q4_K and the CPU reference of the tests.
extern "C" __global__ void __launch_bounds__(256) dn_embed_q4_k(const uint8_t * __restrict__ w, const int * __restrict__ tok,
        float * __restrict__ y, int n, int n_vocab) {
    const int t = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int id = tok[t];
    float v = 0.f;
    if ((unsigned) id < (unsigned) n_vocab) {
        const uint8_t * b = w + ((size_t) id * (n / 256) + i / 256) * 144;
        const int c = (i & 255) >> 5, l = i & 31, j = c >> 1;
        const uint8_t * s = b + 4;
        int sc, m;
        if (c < 4) { sc = s[c] & 63; m = s[c + 4] & 63; }
        else { sc = (s[c + 4] & 0xF) | ((s[c - 4] >> 6) << 4); m = (s[c + 4] >> 4) | ((s[c] >> 6) << 4); }
        const int q = (b[16 + 32 * j + l] >> (4 * (c & 1))) & 0xF;
        const float d1 = __fmul_rn(__half2float(*(const __half *) b), (float) sc);
        const float m1 = __fmul_rn(__half2float(*(const __half *)(b + 2)), (float) m);
        v = __fsub_rn(__fmul_rn(d1, (float) q), m1);
    }
    y[(size_t) t * n + i] = v;
}

// LM head scale and soft cap (n values, y may be x), in the order of llama.cpp (ggml_scale, ggml_scale by 1 / c,
// ggml_tanh, ggml_scale by c): y = c * tanh((x * s) * inv_c), with inv_c = 1 / c rounded to f32 on the host; c = 0:
// y = x * s (no cap)
extern "C" __global__ void __launch_bounds__(256) dn_softcap(const float * x, float * y, int n, float s, float inv_c, float c) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float a = __fmul_rn(x[i], s);
    y[i] = c == 0.f ? a : __fmul_rn(tanhf(__fmul_rn(a, inv_c)), c);
}

// QK-norm of T tokens in place (Muse-Glimmer batched prefill): grid (n_q + n_k, T), block 256. Head row hb of token z:
// Q head hb at x + z * stride + hb * d (hb < n_q), K head hb - n_q at x + z * stride + koff + (hb - n_q) * d; weight wq or
// wk ([d]). The arithmetic of dn_rmsnorm on one row of d values.
extern "C" __global__ void __launch_bounds__(256) dn_rmsnorm_heads(float * x, int stride, int koff, const float * __restrict__ wq,
        const float * __restrict__ wk, int n_q, int d, float eps) {
    __shared__ float red[32];
    const int hb = blockIdx.x, z = blockIdx.y;
    float * xr = x + (size_t) z * stride + (hb < n_q ? (size_t) hb * d : (size_t) koff + (size_t)(hb - n_q) * d);
    const float * w = hb < n_q ? wq : wk;
    float s = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) s += xr[i] * xr[i];
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) d + eps);
    for (int i = threadIdx.x; i < d; i += 256) xr[i] = (xr[i] * sc) * w[i];
}

// dn_rmsnorm (dense.hip) for a constant row length N: the same operations in the same order (bit-exact), but all the loads
// of a thread start before the first use. The loop of dn_rmsnorm waits for the memory N / 256 times, one after the other.
template <int N, class OUT>
static __device__ __forceinline__ void mrmsnorm(const float * x, const float * __restrict__ w, OUT * y, float eps) {
    static_assert(N % 256 == 0, "mrmsnorm: N");
    constexpr int C = N / 256;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) blockIdx.x * N + tid;
    OUT * yr = y + (size_t) blockIdx.x * N + tid;
    float xv[C], wv[C];
#pragma unroll
    for (int i = 0; i < C; ++i) xv[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w[tid + i * 256];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(xv[i], xv[i], s);   // explicit: a contracted `s += x * x` can fuse x0 * x0 into x1 * x1
    s = block_sum<256>(s, red);
    const float sc = 1.0f / sqrtf(s / (float) N + eps);
#pragma unroll
    for (int i = 0; i < C; ++i) yr[i * 256] = (OUT)((xv[i] * sc) * wv[i]);
}
extern "C" __global__ void __launch_bounds__(256) dn_mrmsnorm_6656(const float * x, const float * w, float * y, float eps) { mrmsnorm<6656>(x, w, y, eps); }
// the same with an f16 result (dn_rmsnorm_h)
extern "C" __global__ void __launch_bounds__(256) dn_mrmsnorm_h_6656(const float * x, const float * w, _Float16 * y, float eps) { mrmsnorm<6656>(x, w, y, eps); }

// The end of a block of the prefill in one pass over the rows: t' = mrmsnorm(t, w1), x += t', y16 = dn_rmsnorm_h(x, w2). The same bits as
// the three launches. One workgroup for each row
extern "C" __global__ void __launch_bounds__(256) dn_mnext_6656(float * x, const float * t, const float * __restrict__ w1, const float * __restrict__ w2,
        __half * y, float eps1, float eps2) {
    constexpr int N = 6656, C = N / 256;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    float * xr = x + (size_t) blockIdx.x * N + tid;
    const float * tr = t + (size_t) blockIdx.x * N + tid;
    __half * yr = y + (size_t) blockIdx.x * N + tid;
    float tv[C], xv[C], wv[C];
#pragma unroll
    for (int i = 0; i < C; ++i) tv[i] = tr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) xv[i] = xr[i * 256];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w1[tid + i * 256];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(tv[i], tv[i], s);
    s = block_sum<256>(s, red);
    float sc = 1.0f / sqrtf(s / (float) N + eps1);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float r = (tv[i] * sc) * wv[i];
        asm volatile("" : "+v"(r));                    // no fused multiply-add: the sum of the rounded product, as dn_add
        xv[i] += r;
    }
#pragma unroll
    for (int i = 0; i < C; ++i) xr[i * 256] = xv[i];
#pragma unroll
    for (int i = 0; i < C; ++i) wv[i] = w2[tid + i * 256];
    s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) s = fmaf(xv[i], xv[i], s);
    s = block_sum<256>(s, red);
    sc = 1.0f / sqrtf(s / (float) N + eps2);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        float r = (xv[i] * sc) * wv[i];
        asm volatile("" : "+v"(r));
        yr[i * 256] = __float2half(r);
    }
}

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

// e^x for x <= 0 (one v_exp; the weights are rounded to f16)
static __device__ __forceinline__ float exp_w(float x) {
    return __builtin_amdgcn_exp2f(x * 1.44269504f);
}
// TREE: the tokens are the rows of a tree of drafts (row 0: its root). Row z is stored at position pos_p[0] + z, its position in the text is
// tpos[z], and it sees the keys before the tree and the rows of the bit mask anc[z] (its ancestors and itself).
template <int NW, bool TREE = false>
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
        for (int it = tid; it < KB * D / 8; it += NT) ks[it >> 4][it & 15] = row(kh, it >> 4, it & 15);
#pragma unroll
        for (int it = tid; it < KB / 2 * D / 8; it += NT) {
            const int kp = it >> 4, e = it & 15;
            const uint4 a = row(vh, 2 * kp, e), b = row(vh, 2 * kp + 1, e);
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
extern "C" __global__ void __launch_bounds__(256) dn_mattn_pre_d128_g16(const float * q, int q_stride, const _Float16 * kc,
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p) {
    mattn_pre<8>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, T, slot_p); }
extern "C" __global__ void __launch_bounds__(256) dn_mattn_tree_d128_g16(const float * q, int q_stride, const _Float16 * kc,
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T, const int * slot_p, const int * tpos, const int * anc) {
    mattn_pre<8, true>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, T, slot_p, tpos, anc); }
// the gated merge of the splits (the same code as dn_attn_merge_pre_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_pre_d128_gate(const float * op, const float * ml, const float * gate, __half * out, int ns) {
    dn::attn_merge<128, true, true, __half>(op, ml, gate, out, ns); }

extern "C" __global__ void __launch_bounds__(128) dn_mattn_dec_d128_g16(const float * q, const _Float16 * kc, const _Float16 * vc, int kv_ctx,
        int win, const int * pos_p, float scale, float * op, float * ml) {
    mattn_dec<0>(q, 0, kc, vc, kv_ctx, win, pos_p, scale, op, ml, nullptr, 1); }

// the gated merge of the dn_mattn_dec splits (dn::attn_merge, the same code as dn_attn_merge_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_d128_gate(const float * op, const float * ml, const float * gate, float * out, int ns) {
    dn::attn_merge<128, true>(op, ml, gate, out, ns); }
