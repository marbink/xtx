// Generic device sampling kernels (gfx1100): greedy argmax (multi-workgroup, with the draft-margin and host-copy variants,
// and the per-row argmax of a verify batch), the sampler sample_b (penalties, top-k, top-p, min-p, temperature, distribution),
// the penalty-history push and the grammar mask. Moved out of q4.hip and model.h in P5 step 5.4; the code is unchanged and
// the kernel names are unchanged (the launch trace and the host loaders use them). Built without -mllvm trackers, as q4.hip.
// The multi-slot variants (sample_b_ms, ...) stay in the paged code object of the model: they read the model's batch layout.
// One per-row argmax variant stays in the q4 code object of the model: moving it changes the code of 12 other kernels there
// (one more s_delay_alu), so that move is not bit-exact (docs/REFACTOR_PLAN.md, P5 deviations).
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "lib/wave.h"

// ---------------------------------------------------------------- greedy sampling + step bookkeeping

// Multi-workgroup argmax (Opt 2), same result as the removed one-workgroup argmax_step (the (value, lower index) maximum is order-independent):
// grid G (<= 256) x 256, thread grid-strided over the logits; each workgroup writes its (value, index) to part[G] /
// part[256 + G], the last workgroup to finish (ticket counter cnt, reset to 0 by it) reduces them -> tok[0], pos[0] += 1.
// argmax_step used ONE workgroup for the whole vocabulary (248320 logits, ~80 us in the M6 profile).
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
// speculative round): the draft head's confidence, used to decide how many drafts a round verifies. Same token result as argmax_mb;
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

// grammar mask (tool-call grammar, rare path): logits of tokens whose bit is clear -> -inf. grid ceil(n/256) x 256
extern "C" __global__ void __launch_bounds__(256) mask_logits(float * __restrict__ x, const unsigned * __restrict__ bits, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && !((bits[i >> 5] >> (i & 31)) & 1u)) x[i] = -INFINITY;
}

// sampled serving: append toks[0..=n] to the penalty-history ring (hist[0..hmask] + count hist[hmask + 1], as sample_b
// reads it); n = nacc[0] (a round: the pending token + the accepted drafts) or nfix - 1 (nacc null). n clamped to [0, 15]
// (toks buffers hold 16 ints). 1 thread.
extern "C" __global__ void q4_hist_push(const int * __restrict__ toks, const int * __restrict__ nacc, int nfix, int * __restrict__ hist, int hmask) {
    if (threadIdx.x != 0) return;
    int n = nacc ? nacc[0] : nfix - 1;
    n = n < 0 ? 0 : (n > 15 ? 15 : n);
    int hc = hist[hmask + 1];
    for (int i = 0; i <= n; ++i) { hist[hc & hmask] = toks[i]; ++hc; }
    hist[hmask + 1] = hc;
}
// the penalty-history push of the first model under a model-free name (core/sampler.rs: the device sampler of the other models)
extern "C" __global__ void hist_push(const int * __restrict__ toks, const int * __restrict__ nacc, int nfix, int * __restrict__ hist, int hmask) {
    if (threadIdx.x != 0) return;
    int n = nacc ? nacc[0] : nfix - 1;
    n = n < 0 ? 0 : (n > 15 ? 15 : n);
    int hc = hist[hmask + 1];
    for (int i = 0; i <= n; ++i) { hist[hc & hmask] = toks[i]; ++hc; }
    hist[hmask + 1] = hc;
}
// per-row argmax of B rows (greedy verify sampling): one workgroup per row, ties to the lower index (as argmax_mb).
// grid B x 1024
extern "C" __global__ void __launch_bounds__(1024) q4_argmax_rows(const float * __restrict__ x, int n, int * __restrict__ out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int r = blockIdx.x, t = threadIdx.x;
    const float * xr = x + (long long) r * n;
    float v = -INFINITY; int idx = 0x7fffffff;
    for (int i = t; i < n; i += 1024) { const float a = xr[i]; if (a > v) { v = a; idx = i; } }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 32); const int oi = __shfl_xor(idx, o, 32);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((t & 31) == 0) { bv[t >> 5] = v; bi[t >> 5] = idx; }
    __syncthreads();
    if (t < 32) {
        v = bv[t]; idx = bi[t];
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32); const int oi = __shfl_xor(idx, o, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (t == 0) out[r] = idx;
    }
}
// argmax_mb (the same reduction) + the copy of the token to host-mapped htok (the copy launch after the decode
// step's argmax, folded into this kernel). map: as argmax_mb
extern "C" __global__ void __launch_bounds__(256) q4_argmax_mb_h(const float * __restrict__ x, int n, int * __restrict__ tok,
        int * __restrict__ pos, float * part, unsigned * cnt, int * __restrict__ flip, const int * __restrict__ map, int * __restrict__ htok) {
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
    if (t == 0) {
        const int r = (map && (unsigned) idx < (unsigned) n) ? map[idx] : idx;
        tok[0] = r; htok[0] = r; pos[0] += 1; cnt[0] = 0; if (flip) flip[0] ^= 1;
    }
}

// Device sampler (moved from kernels/model.h in P1 step 1.2, unchanged): sample_b and its helpers (penalties, top-k,
// top-p, min-p, temperature, distribution). Needs kernels/lib/wave.h; included by kernels/model.h.

// ---------------------------------------------------------------- sampling (one row per workgroup of 1024 threads)
// sp: sampling parameters (floats): [0] greedy flag, [1] temperature, [2] top_k, [3] top_p, [4] min_p,
// [5] repeat penalty, [6] frequency penalty, [7] presence penalty, [8] penalty window (last N tokens), [9] seed lo,
// [10] seed hi (as float bit patterns of u32), [11] round counter (u32 bits, incremented by the host per call).
// Penalty history for row r: hist (ring of the last hmask+1 committed tokens, a power of two >= the context;
// hist[hmask+1] = count) followed by vt[0..r]; the window is its last sp[8] entries (llama.cpp penalty_last_n).
// Occurrences are counted with atomics in cnt (per row, n ints, all zero between calls: the counting pass adds, the
// applying pass takes each count back with atomicExch, so exactly one thread per distinct token applies the penalty
// with its count and the scratch is zero again afterwards).
// Order as llama.cpp's default chain: penalties -> top_k -> top_p -> min_p -> temperature -> dist. Candidates are the
// top min(top_k, 1024) logits (top_k <= 0: the top 1024; this caps top_p/min_p to 1024 candidates).
#define SCAND 1024
static __device__ __forceinline__ uint32_t fkey(float f) { const uint32_t b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : b | 0x80000000u; }
static __device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
// radix-select digit step (Anomaly 2: one wave instead of a serial loop of thread 0): the largest digit d >= 1 with
// sum_{e >= d} h[e] >= kk (else d = 0), kk -= sum_{e > d} h[e]. Exactly the result of the serial loop
// "acc = 0; for (d = 255; d > 0; --d) { if (acc + h[d] >= kk) break; acc += h[d]; } kk -= acc". Called by wave 0.
static __device__ __forceinline__ void radix_digit(const uint32_t * hc, int & kk, int & dsel) {
    const int lane = threadIdx.x & 31;
    int c[8], s = 0;                                   // lane l owns digits 255-8l .. 248-8l (descending)
#pragma unroll
    for (int j = 0; j < 8; ++j) { c[j] = (int) hc[255 - 8 * lane - j]; s += c[j]; }
    int inc = s;                                       // inclusive prefix over lanes 0..l (higher digits first)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up(inc, o, 32); if (lane >= o) inc += u; }
    const int exc = inc - s;
    // the crossing digit (largest d >= 1 with cumulative >= kk) is in the first lane whose inclusive sum reaches kk
    int d = 0, acc = exc, found = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dd = 255 - 8 * lane - j;
        if (!found && dd >= 1) { if (acc + c[j] >= kk) { d = dd; found = 1; } else acc += c[j]; }
    }
    const unsigned long long m = __ballot(found);
    if (m) { const int fl = __ffsll((long long) m) - 1; d = __shfl(d, fl, 32); acc = __shfl(acc, fl, 32); }
    else { d = 0; acc = __shfl(inc, 31, 32) - (int) hc[0]; }   // no digit >= 1 reaches kk: acc = sum over digits 1..255
    kk -= acc; dsel = d;
}
// top-K candidate selection + sort + top_p / min_p / temperature / dist over the values v[0..nn) with token ids
// id ? id[i] : i, as the single-workgroup sample_b of dd576c4 (same set of candidates when the K-th key is not tied,
// same order after the sort, same arithmetic and RNG). 1024 threads.
static __device__ __forceinline__ void sample_tail(const float * __restrict__ v, const int * __restrict__ id, int nn, int K,
        const float * __restrict__ sp, int rowpos, int * __restrict__ outp, uint32_t * hcnt, float * cv, int * ci, int & ncand, int & sel_sh, int & kk_sh) {
    const int t = threadIdx.x;
    uint32_t prefix = 0, pmask = 0; int kk = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hcnt[t] = 0;
        __syncthreads();
        for (int i = t; i < nn; i += 1024) {
            const uint32_t k = fkey(v[i]);
            if ((k & pmask) == prefix) atomicAdd(&hcnt[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t < 32) { int d; radix_digit(hcnt, kk, d); if (t == 0) { sel_sh = d; kk_sh = kk; } }
        __syncthreads();
        kk = kk_sh;
        prefix |= (uint32_t) sel_sh << shift; pmask |= 255u << shift;
        __syncthreads();
    }
    if (t == 0) { ncand = 0; hcnt[0] = 0; }
    __syncthreads();
    for (int i = t; i < nn; i += 1024) {
        const uint32_t k = fkey(v[i]);
        const int tok = id ? id[i] : i;
        bool take = k > prefix;
        // values equal to the K-th key: dd576c4 compared the tie counter with the remaining count kk only in thread 0
        // (the logits i = 0 mod 1024) and with K in every other thread (kk was not broadcast); kept as is (same tokens)
        if (k == prefix) take = (int) atomicAdd(&hcnt[0], 1u) < ((tok & 1023) == 0 ? kk : K);
        if (take) { const int s = atomicAdd(&ncand, 1); if (s < SCAND) { cv[s] = v[i]; ci[s] = tok; } }
    }
    __syncthreads();
    const int nc = min(ncand, SCAND);
    if (t >= nc) { cv[t] = -INFINITY; ci[t] = 0x7fffffff; }
    __syncthreads();
    // bitonic sort descending by value (ties: lower index first)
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
        // top_p over the softmax of the remaining candidates (temperature 1), min_keep 1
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
        const float u = (float)(mix64(seed ^ mix64(ctr)) >> 40) * (1.f / 16777216.f) * z;
        float c = 0.f; int pick = m - 1;
        for (int i = 0; i < m; ++i) { c += expf((cv[i] - cv[0]) * it); if (u < c) { pick = i; break; } }
        outp[0] = ci[pick];
    }
}
// Anomaly 2: grid (G, rows) x 1024 (G from the host: ~16k logits per workgroup). Without penalties the G workgroups of a
// row reduce in parallel and the last to arrive (ticket gcnt[r], reset by it) finishes:
//   greedy: each workgroup's (value, lower index) maximum of its grid-strided share -> gpart; the last reduces them
//     -> the same token as the 1-workgroup argmax (that maximum does not depend on the reduction order);
//   sampled: each workgroup selects the top K of its share (radix select as below) -> gpart (values, ids, count); the last
//     runs the selection + sort + sampling of dd576c4 over the union (<= G*SCAND values). A workgroup holds fewer than K
//     values above the global K-th key g, so its local K-th key is <= g and it keeps every value >= g (up to K ties):
//     the union holds every value >= g, its K-th key is g, and the final pass keeps the set dd576c4 keeps (values > g,
//     values == g under the same tie rule; dd576c4 is itself run-to-run nondeterministic when the ties exceed the cap).
// Penalties are applied in place first, each workgroup for the window tokens in its own share. The launch shape does not depend on the sampling parameters (device-side sp): one captured graph serves both.
// gpart per row: G*SCAND values + G*SCAND ids + G counts (+ the greedy (value, index) pairs in the same space).
#define GP_ROW(G) ((long long)(G) * (2 * SCAND + 1))
extern "C" __global__ void __launch_bounds__(1024) sample_b(float * __restrict__ logits, int n, const float * __restrict__ sp,
        const int * __restrict__ hist, int hmask, const int * __restrict__ vt, const int * __restrict__ posp, int * __restrict__ out,
        int * __restrict__ pcnt, float * gpart, unsigned * gcnt) {
    __shared__ uint32_t hcnt[256];
    __shared__ float cv[SCAND];
    __shared__ int ci[SCAND];
    __shared__ int ncand, sel_prefix_sh, kk_sh;
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ bool glast;
    __shared__ int off[33];
    const int r = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, G = gridDim.x, g = blockIdx.x;
    float * x = logits + (long long) r * n;
    const float rep = sp[5], fpen = sp[6], ppen = sp[7];
    const int win = (int) sp[8];
    const bool greedy = sp[0] != 0.f;
    const int topk = (int) sp[2];
    const int K = topk > 0 ? min(topk, SCAND) : SCAND;
    float * pr = gpart + (long long) r * GP_ROW(G);
    // penalties (in place). Workgroup g owns the logits i with (i >> 10) % G == g (its share below) and counts / applies
    // only window tokens in its share: per token the same count and arithmetic as one workgroup doing all of them.
    if ((rep != 1.f || fpen != 0.f || ppen != 0.f) && win > 0) {
        const int hc = hist[hmask + 1];
        const int nh = min(hc, hmask + 1);
        const int tot = nh + r + 1;
        const int start = max(0, tot - win);
        int * c = pcnt + (long long) r * n;
        for (int j = start + t; j < tot; j += 1024) {
            const int tok = j < nh ? hist[(hc - nh + j) & hmask] : vt[j - nh];
            if (tok >= 0 && tok < n && (tok >> 10) % G == g) atomicAdd(&c[tok], 1);
        }
        __threadfence();
        __syncthreads();
        for (int j = start + t; j < tot; j += 1024) {
            const int tok = j < nh ? hist[(hc - nh + j) & hmask] : vt[j - nh];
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
    if (greedy) {   // argmax (ties -> lower index) of the share, then over the G partials
        float v = -INFINITY; int idx = 0x7fffffff;
        for (int i = g * 1024 + t; i < n; i += G * 1024) { const float a = x[i]; if (a > v) { v = a; idx = i; } }
        warp_amax(v, idx);
        if (lane == 0) { bv[w] = v; bi[w] = idx; }
        __syncthreads();
        if (t < 32) { v = bv[t]; idx = bi[t]; warp_amax(v, idx); }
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
        warp_amax(v, idx);
        if (t == 0) { out[r] = idx; gcnt[r] = 0; }
        return;
    }
    if (G == 1) { sample_tail(x, nullptr, n, K, sp, posp[0] + r, out + r, hcnt, cv, ci, ncand, sel_prefix_sh, kk_sh); return; }
    // sampled, G > 1: local top K of this workgroup's share (elements i = g*1024 + t + j*G*1024)
    uint32_t prefix = 0, pmask = 0; int kk = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (t < 256) hcnt[t] = 0;
        __syncthreads();
        for (int i = g * 1024 + t; i < n; i += G * 1024) {
            const uint32_t k = fkey(x[i]);
            if ((k & pmask) == prefix) atomicAdd(&hcnt[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (t < 32) { int d; radix_digit(hcnt, kk, d); if (t == 0) { sel_prefix_sh = d; kk_sh = kk; } }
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
        const uint32_t k = fkey(a);
        bool take = k > prefix;
        if (k == prefix) take = (int) atomicAdd(&hcnt[0], 1u) < K;   // a superset of what the final selection keeps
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
    // compact the union in place: workgroup q's candidates (slots q*SCAND.., count uc[q]) move to the dense range
    // [off[q], off[q] + uc[q]) (off[q] <= q*SCAND; each range is read into registers before it is written)
    if (t == 0) {
        int o = 0;
        for (int q = 0; q < G; ++q) { off[q] = o; o += __hip_atomic_load(uc + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        off[G] = o;
    }
    __syncthreads();
    const int nu = off[G];
    for (int q = 0; q < G; ++q) {
        const int c = off[q + 1] - off[q];
        float a = 0.f; int ia = 0;
        if (t < c) { a = __hip_atomic_load(uv + q * SCAND + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                     ia = __hip_atomic_load(ui + q * SCAND + t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
        __syncthreads();
        if (t < c) { uv[off[q] + t] = a; ui[off[q] + t] = ia; }
        __syncthreads();
    }
    __threadfence();
    sample_tail(uv, ui, nu, K, sp, posp[0] + r, out + r, hcnt, cv, ci, ncand, sel_prefix_sh, kk_sh);
    if (t == 0) gcnt[r] = 0;
}
