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
template <int N>
static __device__ __forceinline__ void mrmsnorm(const float * x, const float * __restrict__ w, float * y, float eps) {
    static_assert(N % 256 == 0, "mrmsnorm: N");
    constexpr int C = N / 256;
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) blockIdx.x * N + tid;
    float * yr = y + (size_t) blockIdx.x * N + tid;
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
    for (int i = 0; i < C; ++i) yr[i * 256] = (xv[i] * sc) * wv[i];
}
extern "C" __global__ void __launch_bounds__(256) dn_mrmsnorm_6656(const float * x, const float * w, float * y, float eps) { mrmsnorm<6656>(x, w, y, eps); }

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
// Rounding differs from dn::attn_dec (f16 q * scale and f16 weights; f32 sums): the Tier 1 test bounds the difference.
#include "lib/wmma.h"
#include "models/dense/common/attn_dense.h"

template <int NW>
static __device__ __forceinline__ void mattn_pre(const float * __restrict__ q, int q_stride, const _Float16 * __restrict__ kc,
        const _Float16 * __restrict__ vc, int kv_ctx, int win, const int * __restrict__ pos_p, float scale, float * __restrict__ op,
        float * __restrict__ ml, int T) {
    constexpr int D = 128, G = 16, DC = D / 16, KB = 64, NT = NW * 32;
    __shared__ __attribute__((aligned(16))) uint4 ks[KB][D / 8];         // K rows of the block [key][8 dims]
    __shared__ __attribute__((aligned(16))) uint32_t vt[D][KB / 2];      // V transposed [dim][key pair]
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    const int h = blockIdx.x, s = blockIdx.y, NS = gridDim.y, nh = gridDim.x * G;
    const int z0 = blockIdx.z * NW, z = z0 + w, pos0 = pos_p[0];
    const bool on = z < T;                                               // wave-uniform
    const int pos = pos0 + z;
    const int p0 = win > 0 ? max(pos - win + 1, 0) : 0;                  // the visible keys of the wave's token: p0 .. pos
    const int end = pos0 + min(z0 + NW, T);                              // keys of the workgroup: beg .. end - 1
    const int beg = (win > 0 ? max(pos0 + z0 - win + 1, 0) : 0) & ~(KB - 1);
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
    const _Float16 * kh = kc + (size_t) h * kv_ctx * D;
    const _Float16 * vh = vc + (size_t) h * kv_ctx * D;
    for (int jb = j0; jb < j1; jb += KB) {
        const int sb = jb % kv_ctx, nk = j1 - jb;                        // keys >= nk are not stored yet: zeros
        auto slot = [&](int i) { const int x = sb + i; return (size_t)(x >= kv_ctx ? x - kv_ctx : x) * D; };
        const uint4 zero = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int it = tid; it < KB * D / 8; it += NT) {
            const int i = it >> 4, e = it & 15;
            ks[i][e] = i < nk ? *(const uint4 *)(kh + slot(i) + 8 * e) : zero;
        }
#pragma unroll
        for (int it = tid; it < KB / 2 * D / 8; it += NT) {
            const int kp = it >> 4, e = it & 15;
            const uint4 a = 2 * kp < nk ? *(const uint4 *)(vh + slot(2 * kp) + 8 * e) : zero;
            const uint4 b = 2 * kp + 1 < nk ? *(const uint4 *)(vh + slot(2 * kp + 1) + 8 * e) : zero;
            const uint32_t av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                vt[8 * e + 2 * r][kp] = (av[r] & 0xffffu) | (bv[r] << 16);
                vt[8 * e + 2 * r + 1][kp] = (av[r] >> 16) | (bv[r] & 0xffff0000u);
            }
        }
        __syncthreads();
        if (on && jb <= pos && jb + KB > p0) {                           // wave-uniform: some key of the block is visible
            f32x8 st[KB / 16];
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt) {
                st[pt] = f32x8{};
#pragma unroll
                for (int c = 0; c < DC; ++c) st[pt] = wmma(frag_x16f((const _Float16 *) &ks[pt * 16 + col][2 * c]), qf[c], st[pt]);
            }
            // element v of tile pt: key jb + 16 pt + 2 v + hi, head col
            float mx = -INFINITY;
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = jb + 16 * pt + 2 * v + hi;
                    if (j > pos || j < p0) st[pt][v] = -INFINITY;
                    mx = fmaxf(mx, st[pt][v]);
                }
            mx = fmaxf(mx, xshf<16>(mx));                                // finite: a key of the block is visible
            const float mn = fmaxf(m, mx), corr = mn == m ? 1.f : expf(m - mn);
            m = mn;
            float ls = 0.f;
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) { const float p = expf(st[pt][v] - mn); st[pt][v] = p; ls += p; }
            l = l * corr + ls;
            if (!__all(corr == 1.f))
#pragma unroll
                for (int c = 0; c < DC; ++c) o[c] *= corr;
#pragma unroll
            for (int pt = 0; pt < KB / 16; ++pt) {
                h16x16 b;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float other = xshf<16>(st[pt][v]);
                    b[2 * v] = (_Float16)(hi ? other : st[pt][v]);
                    b[2 * v + 1] = (_Float16)(hi ? st[pt][v] : other);
                }
#pragma unroll
                for (int c = 0; c < DC; ++c) o[c] = wmma(frag_x16f((const _Float16 *) &vt[16 * c + col][8 * pt]), b, o[c]);
            }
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
        const _Float16 * vc, int kv_ctx, int win, const int * pos_p, float scale, float * op, float * ml, int T) {
    mattn_pre<8>(q, q_stride, kc, vc, kv_ctx, win, pos_p, scale, op, ml, T); }
// the gated merge of the splits (the same code as dn_attn_merge_pre_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_pre_d128_gate(const float * op, const float * ml, const float * gate, __half * out, int ns) {
    dn::attn_merge<128, true, true, __half>(op, ml, gate, out, ns); }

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

extern "C" __global__ void __launch_bounds__(128) dn_mattn_dec_d128_g16(const float * __restrict__ q, const _Float16 * __restrict__ kc,
        const _Float16 * __restrict__ vc, int kv_ctx, int win, const int * __restrict__ pos_p, float scale, float * __restrict__ op,
        float * __restrict__ ml) {
    constexpr int D = 128, G = 16, NW = 4, KT = 16, CH = NW * KT, OS = D + 1;
    __shared__ uint32_t vt[NW][D][KT / 2];          // V^T tile of each wave: [d][key pair] (16 KB)
    __shared__ float os[NW][G][OS];                 // O of each wave (33 KB)
    __shared__ float msh[NW][G], lsh[NW][G];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hi = lane >> 4;
    const int h = blockIdx.x, s = blockIdx.y, NS = gridDim.y;
    const int pos = pos_p[0];
    int p0 = win > 0 ? pos - win + 1 : 0;
    if (p0 < 0) p0 = 0;
    if (pos - p0 + 1 > kv_ctx) p0 = pos - kv_ctx + 1;   // never read a slot twice (as dn::attn_dec)
    const int nt = pos - p0 + 1;
    int chunk = (nt + NS - 1) / NS;
    chunk = (chunk + CH - 1) / CH * CH;
    const int j0 = p0 + s * chunk, j1 = min(j0 + chunk, pos + 1);
    // B fragments of Q^T: lane column = head col, the 16 dims of chunk c (both lane halves hold the full row)
    h16x16 qf[D / 16];
    {
        const float4 * qh = (const float4 *)(q + (size_t)(h * G + col) * D);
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
    const _Float16 * kh = kc + (size_t)h * kv_ctx * D;
    const _Float16 * vh = vc + (size_t)h * kv_ctx * D;
    for (int jt = j0 + w * KT; jt < j1; jt += CH) {
        // V tile -> LDS, transposed: item = (key pair kp, dims 8 db .. 8 db + 7); a key after j1 gives zeros (an unused slot
        // may hold any bits, and 0 * NaN is NaN)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int it = lane + 32 * i, kp = it & 7, db = it >> 3, pa = jt + 2 * kp, pb = pa + 1;
            uint4 a = {0u, 0u, 0u, 0u}, b = {0u, 0u, 0u, 0u};
            if (pa < j1) a = *(const uint4 *)(vh + (size_t)(pa % kv_ctx) * D + 8 * db);
            if (pb < j1) b = *(const uint4 *)(vh + (size_t)(pb % kv_ctx) * D + 8 * db);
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
#pragma unroll
        for (int c = 0; c < D / 16; ++c) st = wmma(frag_x16(kr + 16 * c, hi), qf[c], st);
        // element v: key 2 v + hi of the tile, head col
        float tmax = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) { if (jt + 2 * v + hi >= j1) st[v] = -INFINITY; tmax = fmaxf(tmax, st[v]); }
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
    const int hh = tid >> 3, d0 = (tid & 7) * 16, hq = h * G + hh;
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

// the gated merge of the dn_mattn_dec splits (dn::attn_merge, the same code as dn_attn_merge_d128_gate of dense.hip)
extern "C" __global__ void __launch_bounds__(128) dn_mattn_merge_d128_gate(const float * op, const float * ml, const float * gate, float * out, int ns) {
    dn::attn_merge<128, true>(op, ml, gate, out, ns); }
