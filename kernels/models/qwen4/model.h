// Decode kernels shared by the Qwen4 decode / verify path (included by kernels/q4.hip): attention prep, MoE routing and
// swiglu, multi-workgroup argmax, MTP verify bookkeeping, grammar mask, draft-head row gather. The file started as the
// Qwen3.6 (qwen35moe) decode kernels (semantics: llama.cpp src/models/qwen35moe.cpp + delta-net-base.cpp and the ggml CPU
// ops, MIT, (c) the ggml authors); P1 removed the Qwen3.6-only kernels and moved the wave helpers (lib/wave.h), the GDN
// verify / replay (gdn.h) and the device sampler (sample.h) to their own headers, included at their old places.
// All per-token scalars that change between tokens (position, token id) are read from device memory, so one decode
// step is a fixed launch sequence that can be captured once into a hipGraph and replayed.
#include "lib/qtypes.h"

#define D_EMBD 2048
#include "lib/wave.h"

// ---------------------------------------------------------------- full attention: Q/K norm, RoPE, KV store
// qkv: [Qfull 16 x (q 256 | gate 256) | K 2 x 256 | V 2 x 256]. Workgroups 0..15: q heads -> qout (f32, for dumps)
// and q16 (f16, scaled by qscale, input of fattn in prefill.hip); 16..17: kv heads -> kc [kv][ctx][256] at position pos
// and vt [kv][ctx/64][256][64] (V transposed per 64-key block, the WMMA A-operand layout of fattn), both f16.
extern "C" __global__ void __launch_bounds__(256) attn_prep(const float * __restrict__ qkv, const float * __restrict__ qnw,
        const float * __restrict__ knw, __half * __restrict__ kc, __half * __restrict__ vt, const int * __restrict__ posp,
        int ctx, float * __restrict__ qout, __half * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot) {
    constexpr int D = 256, NH = 16;
    __shared__ float sx[D];
    __shared__ float red[32];
    const int hb = blockIdx.x, t = threadIdx.x;
    const int pos = posp[0];
    const bool isq = hb < NH;
    const float x = isq ? qkv[hb * 2 * D + t] : qkv[NH * 2 * D + (hb - NH) * D + t];
    const float ss = block_sum<256>(x * x, red);
    const float y = x / sqrtf(ss / D + eps) * (isq ? qnw[t] : knw[t]);
    sx[t] = y;
    __syncthreads();
    float r = y;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t % half;
        float theta = (float) pos;               // theta_i = pos * theta_scale^i, accumulated like ggml's cache init
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
    }
    if (isq) {
        qout[hb * D + t] = r;
        q16[hb * D + t] = __float2half(r * qscale);
    } else {
        const int kv = hb - NH;
        // tiled layout of prefill.hip (k_off / v_off): 16x16 tiles, K tiles key-major, V tiles dim-major
        const long long tile = ((long long)((pos >> 4) * 16 + (t >> 4)) << 8);
        kc[(long long) kv * ctx * D + tile + (pos & 15) * 16 + (t & 15)] = __float2half(r);
        vt[(long long) kv * ctx * D + tile + (t & 15) * 16 + (pos & 15)] = __float2half(qkv[NH * 2 * D + 2 * D + kv * D + t]);
    }
}

// ---------------------------------------------------------------- MoE routing
// logits[0..255] router, logits[256] shared-expert gate. softmax -> top-8 (ties: lower index) -> weights / sum
// (sum clamped at 6.103515625e-5 as llama.cpp) -> ids[8], wts[0..7]; wts[8] = sigmoid(shared gate).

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
        for (int w = 1; w < 8; ++w) { const bool g = p[w] > v; v = g ? p[w] : v; idx = g ? 32 * w + lane : idx; }   // ties: lower index
        warp_amax(v, idx);
        svk[k] = v; sik[k] = idx;
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = 32 * w + lane == idx ? -INFINITY : p[w];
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
extern "C" __global__ void __launch_bounds__(32) moe_route(const float * __restrict__ logits, int * __restrict__ ids,
        float * __restrict__ wts) {
    route_wave(logits, ids, wts);
}

// swiglu of the 8 routed slots (gu[s] = [gate 512 | up 512]) and the shared expert (gs = [gate 512 | up 512]),
// written as q8 for the down GEMVs: slot s (0..8) at aq + 512*s. grid (9, 2) x 256.
extern "C" __global__ void __launch_bounds__(256) moe_act(const float * __restrict__ gu, const float * __restrict__ gs,
        int8_t * __restrict__ aq, float * __restrict__ ad, float * __restrict__ af) {
    const int s = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const float * src = s < 8 ? gu + s * 1024 : gs;
    const float y = silu(src[i]) * src[512 + i];
    if (af) af[s * 512 + i] = y;
    wave_quant(y, aq, ad, s * 512 + i);
}

// ---------------------------------------------------------------- greedy sampling + step bookkeeping

// Multi-workgroup argmax (Opt 2), same result as the removed one-workgroup argmax_step (the (value, lower index) maximum is order-independent):
// grid G (<= 256) x 256, thread grid-strided over the logits; each workgroup writes its (value, index) to part[G] /
// part[256 + G], the last workgroup to finish (ticket counter cnt, reset to 0 by it) reduces them -> tok[0], pos[0] += 1.
// argmax_step used ONE workgroup for the whole vocabulary (248320 logits, ~80 us in the M6 profile).
// device-coherent load (bypasses the per-CU cache) of data written by other workgroups of the same launch
template <class X> static __device__ __forceinline__ X ld_dev(const X * p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
static __device__ __forceinline__ void amax_block(float & v, int & idx, float * bv, int * bi) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    warp_amax(v, idx);
    if (lane == 0) { bv[w] = v; bi[w] = idx; }
    __syncthreads();
    if (t < 32) {
        v = t < (int)(blockDim.x >> 5) ? bv[t] : -INFINITY; idx = t < (int)(blockDim.x >> 5) ? bi[t] : 0x7fffffff;
        warp_amax(v, idx);
    }
}
// flip != null (decode step with out-of-place GDN layers, Opt 3): *flip ^= 1 (GDN state slot parity) with pos += 1
extern "C" __global__ void __launch_bounds__(256) argmax_mb(const float * __restrict__ x, int n, int * __restrict__ tok,
        int * __restrict__ pos, float * part, unsigned * cnt, int * __restrict__ flip, const int * __restrict__ map) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ bool last;
    const int t = threadIdx.x, G = gridDim.x;
    float v = -INFINITY; int idx = 0x7fffffff;
    for (int i = blockIdx.x * 256 + t; i < n; i += G * 256) { const float a = x[i]; if (a > v) { v = a; idx = i; } }
    amax_block(v, idx, bv, bi);
    if (t == 0) {
        part[blockIdx.x] = v; ((int *) part)[256 + blockIdx.x] = idx;
        __threadfence();
        last = atomicAdd(cnt, 1u) == (unsigned)(G - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    v = t < G ? ld_dev(part + t) : -INFINITY;
    idx = t < G ? ld_dev((int *) part + 256 + t) : 0x7fffffff;
    __syncthreads();
    amax_block(v, idx, bv, bi);
    // map: Opt 5 reduced draft vocabulary, row index of the compact LM head -> token id (null = identity). Only rows
    // < n are looked up: the no-maximum sentinel (NaN logits) passes through unmapped (token-id guards downstream)
    if (t == 0) { tok[0] = (map && (unsigned) idx < (unsigned) n) ? map[idx] : idx; pos[0] += 1; cnt[0] = 0; if (flip) flip[0] ^= 1; }
}
// argmax_mb plus the top-2 margin (best minus second-best logit, 0 for a tie) written to margin[0] (host-mapped for the draft steps of an
// MTP round): the draft head's confidence, used to decide how many drafts a round verifies. Same token result as argmax_mb;
// part2[G] holds the second-best value of each workgroup (the winner's workgroup contributes its own second best).
extern "C" __global__ void __launch_bounds__(256) argmax_mb_m(const float * __restrict__ x, int n, int * __restrict__ tok,
        int * __restrict__ pos, float * part, unsigned * cnt, int * __restrict__ flip, const int * __restrict__ map,
        float * __restrict__ part2, float * __restrict__ margin) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ int wi;
    __shared__ bool last;
    const int t = threadIdx.x, G = gridDim.x;
    float v = -INFINITY, v2 = -INFINITY; int idx = 0x7fffffff;
    for (int i = blockIdx.x * 256 + t; i < n; i += G * 256) { const float a = x[i]; if (a > v) { v2 = v; v = a; idx = i; } else if (a > v2) v2 = a; }
    const float o1 = v, o2 = v2; const int oi = idx;
    amax_block(v, idx, bv, bi);
    if (t == 0) wi = idx;
    __syncthreads();
    float c = oi == wi ? o2 : o1; int dm = 0;
    amax_block(c, dm, bv, bi);       // after the first reduction: shared arrays are free again once all threads passed the barrier above
    if (t == 0) {
        part[blockIdx.x] = v; ((int *) part)[256 + blockIdx.x] = idx; part2[blockIdx.x] = c;
        __threadfence();
        last = atomicAdd(cnt, 1u) == (unsigned)(G - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    v = t < G ? ld_dev(part + t) : -INFINITY;
    idx = t < G ? ld_dev((int *) part + 256 + t) : 0x7fffffff;
    const float s2 = t < G ? ld_dev(part2 + t) : -INFINITY;
    const float p1 = v; const int pi = idx;
    __syncthreads();
    amax_block(v, idx, bv, bi);
    if (t == 0) wi = idx;
    __syncthreads();
    float c2 = pi == wi ? s2 : p1; int dm2 = 0;
    amax_block(c2, dm2, bv, bi);
    if (t == 0) {
        tok[0] = (map && (unsigned) idx < (unsigned) n) ? map[idx] : idx; pos[0] += 1; cnt[0] = 0; if (flip) flip[0] ^= 1;
        margin[0] = v - c2;
    }
}

// ================================================================ MTP: batched verify kernels (B <= 5 tokens)
// Every kernel below computes, for each token, exactly the arithmetic of its batch-1 counterpart above (same
// expressions, same reduction order), so a verify batch reproduces token-by-token decode bit for bit.

#include "gdn.h"

// swiglu of B tokens: routed slots (t*8+s) from gu[(t*8+s)*1024], shared expert from gs[t*1024]; q8 outputs routed
// aq[(t*8+s)*512] and shared aqs[t*512] (+ scales). grid (9, 2, B) x 256. Same arithmetic as moe_act.
extern "C" __global__ void __launch_bounds__(256) moe_act_b(const float * __restrict__ gu, const float * __restrict__ gs,
        int8_t * __restrict__ aq, float * __restrict__ ad, int8_t * __restrict__ aqs, float * __restrict__ ads) {
    const int s = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x, tk = blockIdx.z;
    const float * src = s < 8 ? gu + ((long long) tk * 8 + s) * 1024 : gs + (long long) tk * 1024;
    const float y = silu(src[i]) * src[512 + i];
    if (s < 8) wave_quant(y, aq, ad, (tk * 8 + s) * 512 + i);
    else wave_quant(y, aqs, ads, tk * 512 + i);
}

#include "sample.h"

// speculative acceptance (1 thread): vt[0..B-1] = verified tokens (id_last + drafts), st[0..B-1] = target samples per
// row. n = number of leading drafts equal to the target sample of the previous row. res = [n, st[0..B-1]];
// stats[0] += B-1 (drafted), stats[1] += n (accepted)
extern "C" __global__ void spec_accept(const int * __restrict__ vt, const int * __restrict__ st, int B, int * __restrict__ nacc,
        int * __restrict__ res, int * __restrict__ stats) {
    if (threadIdx.x != 0) return;
    int n = 0;
    while (n < B - 1 && vt[n + 1] == st[n]) ++n;
    nacc[0] = n;
    res[0] = n;
    for (int i = 0; i < B; ++i) res[1 + i] = st[i];
    stats[0] += B - 1; stats[1] += n;
}

// grammar mask (tool-call grammar, rare path): logits of tokens whose bit is clear -> -inf. grid ceil(n/256) x 256
extern "C" __global__ void __launch_bounds__(256) mask_logits(float * __restrict__ x, const unsigned * __restrict__ bits, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && !((bits[i >> 5] >> (i & 31)) & 1u)) x[i] = -INFINITY;
}

// ---------------------------------------------------------------- Opt 6: adaptive draft vocabulary
// compact draft head rebuild on the device: row r of dst = row map[r] of src (the resident full LM head), row_words
// 32-bit words per row (Q6_K, K = 2048: 420). One workgroup per row; no other kernel runs concurrently (between requests).
extern "C" __global__ void __launch_bounds__(128) gather_rows(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst,
        const int * __restrict__ map, int row_words) {
    const uint32_t * s = src + (size_t) map[blockIdx.x] * row_words;
    uint32_t * d = dst + (size_t) blockIdx.x * row_words;
    for (int i = threadIdx.x; i < row_words; i += 128) d[i] = s[i];
}

// Opt 8 launch-overhead probe (xtx launch-bench): does nothing but keep its argument alive
extern "C" __global__ void xtx_noop(int* p, int n) {
    if (n < 0 && blockIdx.x == 0 && threadIdx.x == 0) p[0] = n;
}
