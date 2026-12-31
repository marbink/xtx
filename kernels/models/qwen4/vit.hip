// Vision tower of Qwen4-35B-A3B (Qwen3-VL ViT, mmproj `qwen3vl_merger`), code object `vit` (src/models/qwen4/vision/vit.rs).
// Matrix products: f16 operands, f32 sums on RDNA3 WMMA; LayerNorm, GELU, RoPE and the residual are f32. Patches are in
// merge order (2 x 2 groups row-major), so four consecutive patches are one embedding of the merger.
// The softmax scheme and the graph follow Crimson's vit_*.comp (MIT, Copyright (c) 2026 Maggus407).
#include "lib/wmma.h"

static __device__ __forceinline__ _Float16 sat16(float v) { return (_Float16) fminf(fmaxf(v, -65504.f), 65504.f); }
static __device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608f * x * (1.f + 0.044715f * x * x)));
}

// Y[t][n] = sum_k X[t][k] W[n][k] + bias[n].  W f16 [N][K], X f16 [M][ldx]; N % 128 == 0, K % 64 == 0.
// mode 0: store f32; 1: add to the f32 in Y; 2: GELU, store f16.   grid ceil(M / 128) x N / 128, 256 threads.
// A workgroup is 128 tokens x 128 outputs; both operands go through LDS in steps of 64 k, 8 waves = 4 (M) x 2 (N).
extern "C" __global__ void __launch_bounds__(256) vit_gemm(const _Float16 * __restrict__ W, const _Float16 * __restrict__ X,
        int ldx, int K, int M, const float * __restrict__ bias, void * __restrict__ Y, int ldy, int mode) {
    constexpr int B = 128, KS = 64, LD = 72;
    __shared__ __attribute__((aligned(16))) _Float16 Ws[B * LD];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[B * LD];
    const int m0 = blockIdx.x * B, n0 = blockIdx.y * B, nr = min(B, M - m0);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, col = lane & 15;
    // thread -> (row, 32 of the 64 halves)
    const int r = tid >> 1, h = tid & 1;
    const _Float16 * wp = W + (size_t)(n0 + r) * K + 32 * h;
    const _Float16 * xp = X + (size_t)(m0 + (r < nr ? r : 0)) * ldx + 32 * h;
    const int wm = wave >> 1, wn = wave & 1;
    f32x8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f32x8{};
    uint4 wv[4], xv[4];
    auto load = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { wv[i] = *(const uint4 *)(wp + k0 + 8 * i); xv[i] = *(const uint4 *)(xp + k0 + 8 * i); }
    };
    load(0);
    for (int k0 = 0; k0 < K; k0 += KS) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(uint4 *)(Ws + r * LD + 32 * h + 8 * i) = wv[i];
            *(uint4 *)(Xs + r * LD + 32 * h + 8 * i) = xv[i];
        }
        __syncthreads();
        if (k0 + KS < K) load(k0 + KS);
#pragma unroll
        for (int kk = 0; kk < KS; kk += 16) {
            h16x16 a[2], b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = frag_x16f(Ws + (wn * 64 + j * 16 + col) * LD + kk);
#pragma unroll
            for (int i = 0; i < 2; ++i) a[i] = frag_x16f(Xs + (wm * 32 + i * 16 + col) * LD + kk);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = wmma(a[i], b[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + wn * 64 + j * 16 + col;
            const float bi = bias[n];
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = m0 + wm * 32 + i * 16 + 2 * v + (lane >> 4);
                if (t >= M) continue;
                const size_t o = (size_t) t * ldy + n;
                const float y = acc[i][j][v] + bi;
                if (mode == 0) ((float *) Y)[o] = y;
                else if (mode == 1) ((float *) Y)[o] += y;
                else ((_Float16 *) Y)[o] = sat16(gelu_tanh(y));
            }
        }
}

// LayerNorm of row t: o[t] = (x - mean) / sqrt(var + eps) * w + b, f16.  grid n, 128 threads x 9 values
extern "C" __global__ void __launch_bounds__(128) vit_ln(const float * __restrict__ x, const float * __restrict__ w,
        const float * __restrict__ b, _Float16 * __restrict__ o, float eps) {
    constexpr int D = 1152, NT = 128, C = D / NT;
    __shared__ float red[4];
    const int tid = threadIdx.x;
    const float * xr = x + (size_t) blockIdx.x * D;
    float v[C], s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) { v[i] = xr[i * NT + tid]; s += v[i]; }
    const float mean = block_sum<NT>(s, red) / D;
    s = 0.f;
#pragma unroll
    for (int i = 0; i < C; ++i) { v[i] -= mean; s += v[i] * v[i]; }
    const float k = 1.f / sqrtf(block_sum<NT>(s, red) / D + eps);
#pragma unroll
    for (int i = 0; i < C; ++i) o[(size_t) blockIdx.x * D + i * NT + tid] = sat16(v[i] * k * w[i * NT + tid] + b[i * NT + tid]);
}

// Fused qkv rows (f32 [slice][3456], bias already added) of patches t0 .. -> operands of vit_attn, f16
//   dst[which][head][patch tile of 16][g < 5][16][16]: q and k as [patch][dim], v as [dim][patch]; 72 dims padded with zeros to 80.
// q, k: 2-D RoPE, pair j < 36 turns (e[j], e[j + 36]); j < 18 by the y table row, else by x; cs = [256][18][cos, sin].
// q also carries 1 / sqrt(72). Patches n .. n_pad are zero.  grid = patches of the slice, 256 threads (240 used)
extern "C" __global__ void __launch_bounds__(256) vit_qkv(const float * __restrict__ c, const float * __restrict__ cs,
        _Float16 * __restrict__ dst, int t0, int n, int n_pad, int pw) {
    constexpr int W = 1152, HD = 72, HALF = 36;
    const int L = threadIdx.x, s = blockIdx.x, t = t0 + s;
    if (L >= 240) return;
    const int which = L / 80, head = (L % 80) / 5, g = L % 5;
    const int bg = t >> 2, r = t & 3, gw = pw >> 1;
    const int py = 2 * (bg / gw) + (r >> 1), px = 2 * (bg % gw) + (r & 1);
    const float * row = c + (size_t) s * 3 * W + which * W + head * HD;
    _Float16 * d = dst + ((size_t)(which * 16 + head) * n_pad * 80) + ((size_t)(t >> 4) * 5 + g) * 256;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = 16 * g + i;
        float v = 0.f;
        if (t < n && e < HD) {
            v = row[e];
            if (which < 2) {
                const int j = e < HALF ? e : e - HALF;
                const float * a = cs + 2 * (j < 18 ? py * 18 + j : px * 18 + j - 18);
                const float u = row[e < HALF ? e + HALF : e - HALF];
                v = e < HALF ? v * a[0] - u * a[1] : u * a[1] + v * a[0];
                if (which == 0) v *= 0.11785113019775793f;
            }
        }
        d[which < 2 ? (t & 15) * 16 + i : i * 16 + (t & 15)] = sat16(v);
    }
}

// Full self-attention of one head: o[q] = sum_k softmax_k(Q[q] . K[k]) V[k], keys 0 .. n - 1.
// A workgroup has 128 queries, one tile of 16 per wave; its 8 waves share each block of 64 keys and values in LDS, and the loads
// of the next block overlap the products. Lane l works for query l % 16. The transposed products keep everything of a
// query in its two lanes: S' = K Q' (lane: keys 2 v + l / 16 of a key tile), O' = V' P' (lane: dims 2 v + l / 16), so the online
// softmax (running maximum m, sum ls, rescale of the output by exp(m_old - m)) stays in the wave. p * 1024 as f16.
// The LDS rows have 16 bytes more than their data: the 16 rows of a fragment then use all the banks.
// grid ceil(n / 128) x 16 heads, 256 threads
extern "C" __global__ void __launch_bounds__(256) vit_attn(const _Float16 * __restrict__ qkv, _Float16 * __restrict__ out, int n, int n_pad) {
    constexpr int G = 5, KT = 4, KB = 16 * KT, NU = KT * G * 32, L = 2 * NU / 256;   // NU: uint4 of a key block
    __shared__ __attribute__((aligned(16))) uint4 ks[KB][2 * G + 1];          // [key][dims]
    __shared__ __attribute__((aligned(16))) uint4 vs[G * 16][2 * KT + 1];     // [dim][keys]
    const int tid = threadIdx.x, l = tid & 31, col = l & 15, hi = l >> 4, head = blockIdx.y, q0 = blockIdx.x * 128 + (tid >> 5) * 16;
    const bool on = q0 < n;                                                   // the same for the whole wave
    const size_t plane = (size_t) n_pad * 80;
    const uint4 * Kp = (const uint4 *)(qkv + (16 + head) * plane), * V = (const uint4 *)(qkv + (32 + head) * plane);
    h16x16 q[G];
    f32x8 o[G];
    float m = -INFINITY, ls = 0.f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g] = frag_x16f(qkv + head * plane + (size_t)(((on ? q0 : 0) >> 4) * G + g) * 256 + col * 16);
        o[g] = f32x8{};
    }
    // element it of a block: tile, g, row, half as in memory; the keys first, then the values
    uint4 b[L];
    auto load = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const int it = tid + i * 256;
            b[i] = (it < NU ? Kp : V)[(size_t)(k0 >> 4) * G * 32 + (it < NU ? it : it - NU)];
        }
    };
    load(0);
    for (int k0 = 0; k0 < n; k0 += KB) {
#pragma unroll
        for (int i = 0; i < L; ++i) {
            const int it = tid + i * 256, e = it < NU ? it : it - NU, j = e / (G * 32), g = (e >> 5) % G, row = (e >> 1) & 15;
            if (it < NU) ks[j * 16 + row][2 * g + (e & 1)] = b[i]; else vs[g * 16 + row][2 * j + (e & 1)] = b[i];
        }
        if (k0 + KB < n) load(k0 + KB);
        __syncthreads();
        if (on) {
            f32x8 s[KT];
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                s[j] = f32x8{};
#pragma unroll
                for (int g = 0; g < G; ++g) s[j] = wmma(frag_x16f((const _Float16 *) &ks[j * 16 + col][2 * g]), q[g], s[j]);
            }
            float mc = m;
#pragma unroll
            for (int j = 0; j < KT; ++j)
#pragma unroll
                for (int v = 0; v < 8; ++v) if (k0 + 16 * j + 2 * v + hi < n) mc = fmaxf(mc, s[j][v]);
            mc = fmaxf(mc, xshf<16>(mc));
            const float r = expf(m - mc);             // the first block: exp(-inf) = 0
            m = mc;
            float sum = 0.f;
            h16x16 p[KT];
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                uint32_t own[4];
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float e = k0 + 16 * j + 2 * v + hi < n ? expf(s[j][v] - mc) : 0.f;
                    sum += e;
                    const uint32_t h = __builtin_bit_cast(uint16_t, (_Float16)(e * 1024.f));
                    if (v & 1) own[v >> 1] |= h << 16; else own[v >> 1] = h;
                }
                // interleave the even keys (lanes 0 .. 15) with the odd keys (lanes 16 .. 31)
                struct U { uint32_t w[8]; } f;
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const uint32_t ot = __builtin_amdgcn_permlanex16(0u, own[v], 0x76543210u, 0xfedcba98u, false, false);
                    const uint32_t ev = hi ? ot : own[v], od = hi ? own[v] : ot;
                    f.w[2 * v] = (ev & 0xFFFFu) | (od << 16);
                    f.w[2 * v + 1] = (ev >> 16) | (od & 0xFFFF0000u);
                }
                p[j] = __builtin_bit_cast(h16x16, f);
            }
            ls = ls * r + sum + xshf<16>(sum);
#pragma unroll
            for (int g = 0; g < G; ++g) o[g] *= r;
#pragma unroll
            for (int j = 0; j < KT; ++j)
#pragma unroll
                for (int g = 0; g < G; ++g) o[g] = wmma(frag_x16f((const _Float16 *) &vs[g * 16 + col][2 * j]), p[j], o[g]);
        }
        __syncthreads();
    }
    const int t = q0 + col;
    if (t >= n) return;
    const float k = 1.f / (1024.f * ls);
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int d = 16 * g + 2 * v + hi;
            if (d < 72) out[(size_t) t * 1152 + head * 72 + d] = sat16(o[g][v] * k);
        }
}
