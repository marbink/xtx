// Device sampler (moved from kernels/model.h in P1 step 1.2, unchanged): sample_b and its helpers (penalties, top-k,
// top-p, min-p, temperature, distribution). Needs kernels/lib/wave.h; included by kernels/model.h.
#pragma once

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
