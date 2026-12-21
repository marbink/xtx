// Dense attention templates (docs/REFACTOR_PLAN.md 10.4 and C7): split-K flash decode over a linear f16 KV cache and the
// merge of the splits. Templates over the head dim D and the group size G (query heads per KV head); the window is a
// run-time argument (0 = global). They do not use lib/attn.h (fixed at D = 256 and a tiled KV layout), so no Qwen4 object
// changes. Move them to kernels/lib when a model outside the dense family uses them.
//
// KV layout of one layer: K and V each [n_kv][kv_ctx][D] f16. The token at position p is in slot p % kv_ctx (a global
// layer has kv_ctx > every position; a window layer has a ring of kv_ctx >= window slots).
// Partial results of split s of query head hq (NS = gridDim.y splits): op[(hq * NS + s) * D + d] (sum of p * V, not
// normalised), ml[(hq * NS + s) * 2] = running maximum m, ml[... + 1] = sum of exp(score - m). An empty split writes
// m = -inf, l = 0 and zeros.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "lib/wave.h"
#include <type_traits>

namespace dn {

constexpr int ATT_NT = 256;   // threads of the decode workgroup

// One workgroup per (KV head, split). The G query heads of the KV head share the K and V reads.
// q: [n_head][D] f32 (after RoPE); scale: 1 / sqrt(D); win: window in tokens (0 = global); pos_p[0]: position of the
// current token (the tokens 0..pos are visible, the last `win` of them for a window layer).
// TOK (prefill, causal): grid.z = T query tokens, token z at position pos_p[0] + z with its q row at q + z * q_stride and
// its partials after those of tokens 0..z ([T][n_head][NS] layout).
template <int D, int G, bool TOK = false>
__device__ __forceinline__ void attn_dec(const float * __restrict__ q, const __half * __restrict__ kc, const __half * __restrict__ vc,
        int kv_ctx, int win, const int * __restrict__ pos_p, float scale, float * __restrict__ op, float * __restrict__ ml, int q_stride = 0) {
    constexpr int NT = ATT_NT, TILE = NT / G, OPT = G * D / NT;
    static_assert(NT % G == 0 && (G * D) % NT == 0 && D % 2 == 0, "attn_dec: shape");
    __shared__ float qs[G * D];
    __shared__ float sc[G * TILE];
    __shared__ float mrow[G], lrow[G], alpha[G];
    const int tid = threadIdx.x, h = blockIdx.x, s = blockIdx.y, NS = gridDim.y;
    int pos = pos_p[0];
    if constexpr (TOK) {
        const int z = blockIdx.z, nh = gridDim.x * G;
        pos += z;
        q += (size_t) z * q_stride;
        op += (size_t) z * nh * NS * D;
        ml += (size_t) z * nh * NS * 2;
    }
    int p0 = win > 0 ? pos - win + 1 : 0;
    if (p0 < 0) p0 = 0;
    if (pos - p0 + 1 > kv_ctx) p0 = pos - kv_ctx + 1;   // never read a slot twice (a host error; no fault either way)
    const int nt = pos - p0 + 1;
    const int chunk = (nt + NS - 1) / NS;
    const int j0 = p0 + s * chunk;
    const int j1 = min(j0 + chunk, pos + 1);
    for (int i = tid; i < G * D; i += NT) qs[i] = q[(size_t)(h * G + i / D) * D + i % D] * scale;
    if (tid < G) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
    float acc[OPT];
#pragma unroll
    for (int e = 0; e < OPT; ++e) acc[e] = 0.f;
    __syncthreads();
    const __half * kh = kc + (size_t)h * kv_ctx * D;
    const __half * vh = vc + (size_t)h * kv_ctx * D;
    const int g = tid / TILE, jj = tid % TILE;
    for (int jt = j0; jt < j1; jt += TILE) {
        const int p = jt + jj;
        float sv = -INFINITY;
        if (p < j1) {
            const __half2 * kr = (const __half2 *)(kh + (size_t)(p % kv_ctx) * D);
            const float * qg = qs + g * D;
            float d0 = 0.f;
#pragma unroll
            for (int i = 0; i < D / 2; ++i) { const float2 kf = __half22float2(kr[i]); d0 += qg[2 * i] * kf.x + qg[2 * i + 1] * kf.y; }
            sv = d0;
        }
        sc[g * TILE + jj] = sv;
        __syncthreads();
        if (tid < G) {   // the first token of a tile is always visible: the tile maximum is finite
            float mt = -INFINITY;
            for (int i = 0; i < TILE; ++i) mt = fmaxf(mt, sc[tid * TILE + i]);
            const float mo = mrow[tid], mn = fmaxf(mo, mt);
            alpha[tid] = mo == -INFINITY ? 0.f : expf(mo - mn);
            mrow[tid] = mn;
        }
        __syncthreads();
        sc[g * TILE + jj] = sv == -INFINITY ? 0.f : expf(sv - mrow[g]);
        __syncthreads();
        if (tid < G) {
            float l = 0.f;
            for (int i = 0; i < TILE; ++i) l += sc[tid * TILE + i];
            lrow[tid] = lrow[tid] * alpha[tid] + l;
        }
        const int nj = min(TILE, j1 - jt);
#pragma unroll
        for (int e = 0; e < OPT; ++e) {
            const int idx = tid + e * NT, g2 = idx / D, d = idx % D;
            float a = acc[e] * alpha[g2];
            const float * pr = sc + g2 * TILE;
            for (int i = 0; i < nj; ++i) a += pr[i] * __half2float(vh[(size_t)((jt + i) % kv_ctx) * D + d]);
            acc[e] = a;
        }
        __syncthreads();
    }
#pragma unroll
    for (int e = 0; e < OPT; ++e) {
        const int idx = tid + e * NT, hq = h * G + idx / D, d = idx % D;
        op[((size_t)hq * NS + s) * D + d] = acc[e];
    }
    if (tid < G) {
        const int hq = h * G + tid;
        ml[((size_t)hq * NS + s) * 2] = mrow[tid];
        ml[((size_t)hq * NS + s) * 2 + 1] = lrow[tid];
    }
}

// Merge of the NS splits of one query head (grid n_head, block D): out[hq * D + d] = sum_s w_s op_s[d] / sum_s w_s l_s
// with w_s = exp(m_s - max m). GATE: out *= sigmoid(gate[hq * D + d]) (gated attention, an element-wise gate).
// TOK: grid.y = T tokens (partials as attn_dec<TOK>), output row z at out + z * n_head * D; OUT: float or __half.
template <int D, bool GATE, bool TOK = false, class OUT = float>
__device__ __forceinline__ void attn_merge(const float * __restrict__ op, const float * __restrict__ ml, const float * __restrict__ gate,
        OUT * __restrict__ out, int NS) {
    const int hq = blockIdx.x, d = threadIdx.x;
    if (d >= D) return;
    if constexpr (TOK) {
        const int z = blockIdx.y, nh = gridDim.x;
        op += (size_t) z * nh * NS * D;
        ml += (size_t) z * nh * NS * 2;
        out += (size_t) z * nh * D;
        if (GATE) gate += (size_t) z * nh * D;
    }
    const float * m = ml + (size_t)hq * NS * 2;
    float M = -INFINITY;
    for (int s = 0; s < NS; ++s) M = fmaxf(M, m[2 * s]);
    float num = 0.f, den = 0.f;
    for (int s = 0; s < NS; ++s) {
        const float ms = m[2 * s];
        if (ms == -INFINITY) continue;
        const float w = expf(ms - M);
        num += w * op[((size_t)hq * NS + s) * D + d];
        den += w * m[2 * s + 1];
    }
    float r = den > 0.f ? num / den : 0.f;
    if constexpr (GATE) r *= sigm(gate[(size_t)hq * D + d]);
    if constexpr (std::is_same<OUT, __half>::value) out[(size_t)hq * D + d] = __float2half(r);
    else out[(size_t)hq * D + d] = r;
}

} // namespace dn
