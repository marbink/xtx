// Qwen4-35B-A3B (GGUF arch qwen4exp) decode kernels: hyper-connection residual streams + mixers, PLE block, the
// sigmoid-gated Gated DeltaNet variant. Everything else (GEMVs, attention, MoE routing / activation, argmax) is shared
// with Qwen3.6 (kernels/model.hip, prefill.hip, gemv.hip). Semantics: llama.cpp src/models/qwen4exp.cpp (MIT, (c) the
// ggml authors), see docs/QWEN4.md section 2. One token per launch (the layer-major prefill calls these per token too).
// Layouts: residual R = [4 streams][2048] f32; norm weights [4][2048] (gamma already folded to 1 + w by the converter).
#include "model.h"

#define HC 4
#define HC_D (HC * D_EMBD)

// token id guard (every kernel that indexes token_embd with a device-side token): an id outside [0, nv) (e.g. the
// 0x7fffffff that argmax returns for all-NaN logits) reads row 0 instead of faulting and sets err[0] (bit 0) for the host
static __device__ __forceinline__ int q4_tok(int tok, int nv, unsigned * err) {
    if ((unsigned) tok < (unsigned) nv) return tok;
    if (err) atomicOr(err, 1u);
    return 0;
}
// ---------------------------------------------------------------- embedding: R = 4 copies of token_embd[tok] (IQ4_NL)
extern "C" __global__ void __launch_bounds__(64) q4_embed(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        float * __restrict__ R, int nv, unsigned * err) {
    const int g = threadIdx.x;
    const uint8_t * row = W + (long long) q4_tok(tok[0], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
    float o[32];
    T_IQ4_NL::deq(row + g * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int i = 0; i < 32; ++i) R[s * D_EMBD + g * 32 + i] = o[i];
}

// ---------------------------------------------------------------- hc_combine + grouped RMSNorm (first part of hc_mix)
// grid HC (stream s) x 256 threads, 8 values per thread (i = t + 256 r).
// combine (na > 0): out[i] = sum_{k<na} (wts ? wts[k] : 1) * ya[k*2048 + i]  (the block output; na = 9: 8 routed experts +
//   the sigmoid-gated shared expert, as resid_norm), R_s += out * w_s with w_s = 2 sigmoid(li[256 + s] / 4) (the scatter
//   weights of the mixer that produced the block input; li = null: w_s = 1).
// norm: xn_s = R_s / sqrt(mean(R_s^2) + eps) * nw_s -> xnf (f32) and xnq / xnd (q8 per 32, input of the down GEMV).
template <int NA>
static __device__ __forceinline__ void hc_norm_impl(float * __restrict__ R, const float * __restrict__ ya, const float * __restrict__ wts,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ xnf, int8_t * __restrict__ xnq,
        float * __restrict__ xnd, float eps, float * red) {
    const int s = blockIdx.x, t = threadIdx.x;
    float * Rs = R + s * D_EMBD;
    float w[NA > 0 ? NA : 1];
#pragma unroll
    for (int k = 0; k < NA; ++k) w[k] = wts ? wts[k] : 1.f;
    const float ws = NA > 0 && li ? 2.f * sigm(li[256 + s] * (1.f / HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float a = Rs[i];
        if (NA > 0) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < NA; ++k) o += w[k] * ya[k * D_EMBD + i];
            a += o * ws;
        }
        v[r] = a;
        ss += a * a;
    }
    if (NA > 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) Rs[t + 256 * r] = v[r];
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + t + 256 * r;
        const float y = v[r] * sc * nw[i];
        xnf[i] = y;
        wave_quant(y, xnq, xnd, i);
    }
}
extern "C" __global__ void __launch_bounds__(256) q4_hc_norm(float * __restrict__ R, const float * __restrict__ ya,
        const float * __restrict__ wts, int na, const float * __restrict__ li, const float * __restrict__ nw,
        float * __restrict__ xnf, int8_t * __restrict__ xnq, float * __restrict__ xnd, float eps) {
    __shared__ float red[32];
    if (na == 9) hc_norm_impl<9>(R, ya, wts, li, nw, xnf, xnq, xnd, eps, red);
    else if (na == 1) hc_norm_impl<1>(R, ya, wts, li, nw, xnf, xnq, xnd, eps, red);
    else hc_norm_impl<0>(R, ya, wts, li, nw, xnf, xnq, xnd, eps, red);
}

// lo = silu(li[r] / 4) for the 256 low-rank rows -> q8 (input of the up GEMV). One workgroup of 256 threads.
extern "C" __global__ void __launch_bounds__(256) q4_hc_lo(const float * __restrict__ li, int8_t * __restrict__ lq,
        float * __restrict__ ld, float * __restrict__ lf) {
    const int t = threadIdx.x;
    const float y = silu(li[t] * (1.f / HC));
    if (lf) lf[t] = y;
    wave_quant(y, lq, ld, t);
}

// mixed[i] = (1/4) sum_s xn_s[i] * sigmoid(gate_s[i]) -> mf (f32) + mq / md (q8). One workgroup of 256 threads.
extern "C" __global__ void __launch_bounds__(256) q4_hc_mix(const float * __restrict__ xnf, const float * __restrict__ gate,
        float * __restrict__ mf, int8_t * __restrict__ mq, float * __restrict__ md) {
    const int t = threadIdx.x;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float m = xnf[i] * sigm(gate[i]);
#pragma unroll
        for (int s = 1; s < HC; ++s) m += xnf[s * D_EMBD + i] * sigm(gate[s * D_EMBD + i]);
        m *= 1.f / HC;
        mf[i] = m;
        wave_quant(m, mq, md, i);
    }
}

// ---------------------------------------------------------------- mixer kernels, phase 3a (5 launches -> 3)
// The norm is folded into the down GEMV: xn_s = R_s * nw_s * sc_s with sc_s = 1 / sqrt(mean(R_s^2) + eps), so
// down . xn = sum_s sc_s * (down_s . (R_s * nw_s)); the q8 activations are z = R * nw (unnormalised: the per-32 scale
// absorbs sc_s), the GEMV multiplies each 32-block's dot by sc of its stream. The per-stream sums of squares come as
// 64 partials per stream (one per wave of q4_hc_pre), reduced in a fixed order by every consumer workgroup.
//
// q4_hc_pre: hc_combine (na > 0: R_s += 2 sigmoid(li[256 + s] / 4) * sum_k wts[k] ya_k, as q4_hc_norm) of one element
//   per thread, z = R * nw -> zq / zd (q8 per 32), part[i / 32] = sum of the 32 squares. grid 8192 / 256 x 256.
template <int NA>
static __device__ __forceinline__ void hc_pre_impl(float * __restrict__ R, const float * __restrict__ ya, const float * __restrict__ ysh,
        const float * __restrict__ wts, const float * __restrict__ li, const float * __restrict__ nw, int8_t * __restrict__ zq,
        float * __restrict__ zd, float * __restrict__ part, const int base) {
    const int i = base + threadIdx.x, s = i / D_EMBD, d = i % D_EMBD;
    float a = R[i];
    if (NA > 0) {
        float o = 0.f;
#pragma unroll
        for (int k = 0; k < NA; ++k) o += (wts ? wts[k] : 1.f) * (k == 8 ? ysh[d] : ya[k * D_EMBD + d]);
        a += o * (li ? 2.f * sigm(li[256 + s] * (1.f / HC)) : 1.f);
        R[i] = a;
    }
    wave_quant(a * nw[i], zq, zd, i);
    const float ss = warp_sum(a * a);
    if ((threadIdx.x & 31) == 0) part[i / 32] = ss;
}
// token tk = blockIdx.y (MTP verify: grid.y = B): R / zq + 8192 tk, zd / part + 256 tk, ya + ytok tk (routed rows of the
// batched MoE GEMV: 8 * 2048; a token-mixer output: 2048), ysh (the shared-expert row; decode: ya + 8 * 2048) + 2048 tk,
// wts + 9 tk, li + 264 tk
extern "C" __global__ void __launch_bounds__(256) q4_hc_pre(float * __restrict__ R, const float * __restrict__ ya,
        const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na, const float * __restrict__ li,
        const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd, float * __restrict__ part) {
    const int tk = blockIdx.y;
    R += (long long) tk * HC_D; zq += (long long) tk * HC_D; zd += tk * (HC_D / 32); part += tk * (HC_D / 32);
    if (ya) ya += (long long) tk * ytok;
    if (ysh) ysh += (long long) tk * D_EMBD;
    if (wts) wts += tk * 9;
    if (li) li += tk * 264;
    if (na == 9) hc_pre_impl<9>(R, ya, ysh, wts, li, nw, zq, zd, part, blockIdx.x * 256);
    else if (na == 1) hc_pre_impl<1>(R, ya, ysh, wts, li, nw, zq, zd, part, blockIdx.x * 256);
    else hc_pre_impl<0>(R, ya, ysh, wts, li, nw, zq, zd, part, blockIdx.x * 256);
}
// per-stream scales from the 256 partials (64 per stream), same order in every workgroup: 128 threads, wave w sums
// partials 32w.. (stream w / 2) and 128 + 32w.. (stream 2 + w / 2); returns sc[4] in LDS
static __device__ __forceinline__ void hc_scales(const float * __restrict__ part, float eps, float * sc) {
    __shared__ float r8[8];
    const int t = threadIdx.x;
    if (t < 128) {
        const float a = warp_sum(part[t]), b = warp_sum(part[128 + t]);
        if ((t & 31) == 0) { r8[t >> 5] = a; r8[4 + (t >> 5)] = b; }
    }
    __syncthreads();
    if (t < HC) sc[t] = 1.f / sqrtf((r8[2 * t] + r8[2 * t + 1]) / D_EMBD + eps);
    __syncthreads();
}
// q4_hc_down: li = down . xn, Q8_0 [8192 -> nrows], one wave per row (32 lanes, units lane + 32 j), each unit's dot
//   scaled by sc of its stream. grid ceil(nrows / 4) x 128.
extern "C" __global__ void __launch_bounds__(128) q4_hc_down(const uint8_t * __restrict__ W, int nrows, const int8_t * __restrict__ zq,
        const float * __restrict__ zd, const float * __restrict__ part, float eps, float * __restrict__ out) {
    __shared__ float sc[HC];
    const int tk = blockIdx.y;   // token (grid.y = B): zq + 8192 tk, zd / part + 256 tk, out + 264 tk
    zq += (long long) tk * HC_D; zd += tk * (HC_D / 32); part += tk * (HC_D / 32); out += tk * 264;
    hc_scales(part, eps, sc);
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    constexpr int NBLK = HC_D / 32;
    const uint8_t * wr = W + (long long) row * NBLK * T_Q8_0::BYTES;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NBLK / 32; ++j) {
        const int u = lane + 32 * j;
        acc += dot<T_Q8_0>(wr + u * T_Q8_0::BYTES, 0, zq + u * 32, zd + u, nullptr) * sc[u / (D_EMBD / 32)];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
}

// grid barrier of the fused mixer kernels: all threads publish their writes (fence), thread 0 counts arrivals in a[0] and
// waits (bounded) until `n` workgroups of the token arrived, every thread then fences (acquire) before reading the others'
// results; the last leaver (a[1]) resets both counters for the next launch. A timeout sets bit 8 of err and goes on.
#define BAR_SPINS (1u << 22)
static __device__ __forceinline__ void grid_barrier(unsigned * a, unsigned n, unsigned * err) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(a, 1u);
        unsigned spins = 0;
        while (__hip_atomic_load(a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n) {
            if (++spins > BAR_SPINS) { if (err) atomicOr(err, 0x100u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence();
        if (atomicAdd(a + 1, 1u) == n - 1) { a[0] = 0; a[1] = 0; }
    }
    __syncthreads();
    __threadfence();
}

// q4_hc_pre_down: q4_hc_pre + q4_hc_down in one launch (one boundary and one launch latency less per mixer). The first
//   HC_D / 128 workgroups of a token run q4_hc_pre's per-element code on 128 elements (4 waves of 32: the same quantisation
//   groups and partial sums, bit-identical); a grid barrier (bar[2 tk] arrivals, bar[2 tk + 1] leavers, reset by the last
//   leaver) then orders the combine before every workgroup's down rows, which read all of zq / zd / part. Needs all
//   gridDim.x x gridDim.y workgroups resident (about 65 x B small workgroups: always true on an otherwise idle stream); the
//   wait is bounded (BAR_SPINS), a timeout sets bit 8 of err and the kernel goes on (wrong values, no hang).
//   grid ceil(nrows / 4) (>= HC_D / 128) x B x 128.
extern "C" __global__ void __launch_bounds__(128) q4_hc_pre_down(const uint8_t * __restrict__ W, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ out, unsigned * bar, unsigned * err) {
    __shared__ float sc[HC];
    const int tk = blockIdx.y;
    R += (long long) tk * HC_D; zq += (long long) tk * HC_D; zd += tk * (HC_D / 32); part += tk * (HC_D / 32); out += tk * 264;
    if (blockIdx.x < HC_D / 128) {
        const float * ya_t = ya ? ya + (long long) tk * ytok : nullptr;
        const float * ysh_t = ysh ? ysh + (long long) tk * D_EMBD : nullptr;
        const float * wts_t = wts ? wts + tk * 9 : nullptr;
        const float * li_t = li_prev ? li_prev + tk * 264 : nullptr;
        if (na == 9) hc_pre_impl<9>(R, ya_t, ysh_t, wts_t, li_t, nw, zq, zd, part, blockIdx.x * 128);
        else if (na == 1) hc_pre_impl<1>(R, ya_t, ysh_t, wts_t, li_t, nw, zq, zd, part, blockIdx.x * 128);
        else hc_pre_impl<0>(R, ya_t, ysh_t, wts_t, li_t, nw, zq, zd, part, blockIdx.x * 128);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned * a = bar + 2 * tk;
        const unsigned n = gridDim.x;
        __threadfence();
        atomicAdd(a, 1u);
        unsigned spins = 0;
        while (__hip_atomic_load(a, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n) {
            if (++spins > BAR_SPINS) { if (err) atomicOr(err, 0x100u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence();
        if (atomicAdd(a + 1, 1u) == n - 1) { a[0] = 0; a[1] = 0; }
    }
    __syncthreads();
    hc_scales(part, eps, sc);
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= nrows) return;
    constexpr int NBLK = HC_D / 32;
    const uint8_t * wr = W + (long long) row * NBLK * T_Q8_0::BYTES;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < NBLK / 32; ++j) {
        const int u = lane + 32 * j;
        acc += dot<T_Q8_0>(wr + u * T_Q8_0::BYTES, 0, zq + u * 32, zd + u, nullptr) * sc[u / (D_EMBD / 32)];
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = acc;
}

// q4_up_mix: lo = silu(li / 4) -> q8 (as q4_hc_lo, recomputed per workgroup in LDS), the up GEMV rows s * 2048 + d of
//   the workgroup's 32 positions d (all 4 streams: 128 rows, 16 lanes per row as gemv_q8_0_t16_w2_u1 with K = 256), then
//   mixed[d] = (1/4) sum_s xn_s[d] * sigmoid(gate_s[d]) -> mf / mq / md (as q4_hc_mix), xn_s = R_s * sc_s * nw_s with the
//   scales from the q4_hc_pre partials. grid 2048 / 32 x 256.
extern "C" __global__ void __launch_bounds__(256) q4_up_mix(const float * __restrict__ li, const uint8_t * __restrict__ W,
        const float * __restrict__ R, const float * __restrict__ nw, const float * __restrict__ part, float eps,
        float * __restrict__ mf, int8_t * __restrict__ mq, float * __restrict__ md) {
    __shared__ __attribute__((aligned(16))) int8_t lq[256];
    __shared__ float ld[8];
    __shared__ float g[HC][32];
    __shared__ float sc[HC];
    const int tk = blockIdx.y;   // token (grid.y = B)
    li += tk * 264; R += (long long) tk * HC_D; part += tk * (HC_D / 32); mf += tk * D_EMBD; mq += tk * D_EMBD; md += tk * (D_EMBD / 32);
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    wave_quant(silu(li[t] * (1.f / HC)), lq, ld, t);
    hc_scales(part, eps, sc);
    const int sub = lane % 16;
#pragma unroll 1
    for (int pp = 0; pp < 8; ++pp) {
        const int lr = wave * 16 + pp * 2 + lane / 16;           // local row 0..127 = s * 32 + dl
        const int s = lr >> 5, dl = lr & 31;
        const long long row = (long long) s * D_EMBD + blockIdx.x * 32 + dl;
        float acc = 0.f;
        if (sub < 256 / 32) acc += dot<T_Q8_0>(W + (row * (256 / 32) + sub) * T_Q8_0::BYTES, 0, lq + sub * 32, ld + sub, nullptr);
        acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (sub == 0) g[s][dl] = acc;
    }
    __syncthreads();
    if (wave == 0) {
        const int i = blockIdx.x * 32 + lane;
        float m = R[i] * sc[0] * nw[i] * sigm(g[0][lane]);
#pragma unroll
        for (int s = 1; s < HC; ++s) m += R[s * D_EMBD + i] * sc[s] * nw[s * D_EMBD + i] * sigm(g[s][lane]);
        m *= 1.f / HC;
        mf[i] = m;
        wave_quant(m, mq, md, i);
    }
}

// route_par128 on a 256-thread workgroup: thread t holds element t (group w = wave w: the same lanes, the same warp_sum
// and the same 8-term sum in wave order as route_par128's 2 x 4 groups), so ids / wts are bit-identical.
// FAST = 1 (q4_mixer_v): the same ranks from fewer comparisons. A key's rank inside its wave (32 keys, read with
// v_readlane) is counted first; only the keys of wave rank < 8 can be in the top 8 (a key above a top-8 key is itself in the
// top 8), so these 64 candidates go to LDS and a candidate's rank is the count of candidates above it. For a top-8 key
// that is its exact rank (every key above it is a candidate); any other key gets a rank >= 8, as before.
template <int FAST>
static __device__ __forceinline__ void route_par256(const float * lg, int * __restrict__ ids, float * __restrict__ wts) {
    __shared__ unsigned long long kl[256];
    __shared__ float red[8], svk[8];
    __shared__ int sik[8];
    const int t = threadIdx.x, lane = t & 31, v = t >> 5;
    const float xa = lg[t];
    const float mx0 = warp_max(xa);
    if (lane == 0) { red[v] = mx0; }
    __syncthreads();
    const float mx = fmaxf(fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3])), fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7])));
    __syncthreads();
    const float ea = expf(xa - mx);
    const float sa = warp_sum(ea);
    if (lane == 0) { red[v] = sa; }
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w];
    const float pa = ea / s;
    const unsigned long long ka = ((unsigned long long) __float_as_uint(pa) << 8) | (unsigned) (255 - t);
    unsigned ra = 0;
    if (FAST) {
        const unsigned klo = (unsigned) ka, khi = (unsigned) (ka >> 32);
        unsigned rw = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const unsigned long long kj = ((unsigned long long) (unsigned) __builtin_amdgcn_readlane(khi, j) << 32)
                                        | (unsigned) __builtin_amdgcn_readlane(klo, j);
            rw += (unsigned)((ka - kj) >> 63);
        }
        if (rw < 8) kl[8 * v + rw] = ka;
        __syncthreads();
        if (rw < 8) {
#pragma unroll 16
            for (int j = 0; j < 64; ++j) ra += (unsigned)((ka - kl[j]) >> 63);
        } else ra = 8;
    } else {
        kl[t] = ka;
        __syncthreads();
#pragma unroll 16
        for (int j = 0; j < 256; ++j) ra += (unsigned)((ka - kl[j]) >> 63);
    }
    if (ra < 8) { svk[ra] = pa; sik[ra] = t; }
    __syncthreads();
    if (t == 0) {
        float ssum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ssum += svk[k];
        ssum = fmaxf(ssum, 6.103515625e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) { ids[k] = sik[k]; wts[k] = svk[k] / ssum; }
        wts[8] = sigm(lg[256]);
    }
}

// q4_mixer: q4_hc_pre + q4_hc_down + q4_up_mix in one launch of 64 x B workgroups of 256 threads, two grid barriers (counters
//   bar[4 tk .. 4 tk + 3]). Phase 1: workgroup b combines elements 128 b .. 128 b + 127 (waves 0-3, as q4_hc_pre_down);
//   phase 2: down rows w * 64 + b (wave w, rows < nrows: the same per-row arithmetic as q4_hc_down); phase 3: q4_up_mix of
//   the workgroup's 32 positions, reading all of li (256 values) and R. Bit-identical to the three kernels.
// q4_mixer_v (V = 1, default; XTX_Q4_MIXV=0 selects q4_mixer): phase 3 with 8 lanes per up row (the row's 8 blocks; in
//   q4_mixer lanes 8..15 of a 16-lane row held 0 and the first butterfly step added exact zeros), 4 rows per wave and step,
//   4 steps instead of 8; the routing ranks with route_par256<1>. Bit-identical to q4_mixer.
using TR_BF16 = T_BF16;
template <int V, bool S = false, class TR = T_F32>
static __device__ __forceinline__ void q4_mixer_impl(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    __shared__ __attribute__((aligned(16))) int8_t lq[256];
    __shared__ float lg[257];
    __shared__ bool last;
    __shared__ float ld[8];
    __shared__ float g[HC][32];
    __shared__ float sc[HC];
    const int tk = blockIdx.y, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    R += (long long) tk * HC_D; zq += (long long) tk * HC_D; zd += tk * (HC_D / 32); part += tk * (HC_D / 32); li += tk * 264;
    mf += tk * D_EMBD; mq += tk * D_EMBD; md += tk * (D_EMBD / 32);
    if (t < 128) {
        const float * ya_t = ya ? ya + (long long) tk * ytok : nullptr;
        const float * ysh_t = ysh ? ysh + (long long) tk * D_EMBD : nullptr;
        const float * wts_t = wts ? wts + tk * 9 : nullptr;
        const float * lp_t = li_prev ? li_prev + tk * 264 : nullptr;
        if (na == 9) hc_pre_impl<9>(R, ya_t, ysh_t, wts_t, lp_t, nw, zq, zd, part, blockIdx.x * 128);
        else if (na == 1) hc_pre_impl<1>(R, ya_t, ysh_t, wts_t, lp_t, nw, zq, zd, part, blockIdx.x * 128);
        else hc_pre_impl<0>(R, ya_t, ysh_t, wts_t, lp_t, nw, zq, zd, part, blockIdx.x * 128);
    }
    grid_barrier(bar + 8 * tk, gridDim.x, err);
    hc_scales(part, eps, sc);
    {
        const int row = wave * 64 + blockIdx.x;
        if (row < nrows) {
            constexpr int NBLK = HC_D / 32;
            const uint8_t * wr = Wd + (long long) row * NBLK * T_Q8_0::BYTES;
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < NBLK / 32; ++j) {
                const int u = lane + 32 * j;
                acc += dot<T_Q8_0>(wr + u * T_Q8_0::BYTES, 0, zq + u * 32, zd + u, nullptr) * sc[u / (D_EMBD / 32)];
            }
            acc = warp_sum(acc);
            if (lane == 0) li[row] = acc;
        }
    }
    grid_barrier(bar + 8 * tk + 2, gridDim.x, err);
    wave_quant(silu(li[t] * (1.f / HC)), lq, ld, t);
    __syncthreads();   // lq / ld are read by every wave below (in q4_up_mix hc_scales' barrier sits here)
    if (V) {
        // keep the form acc = 0 + dot: with a bare dot the compiler may contract its last product into the first
        // butterfly add (an fma with the neighbour's value), which rounds differently
        const int sub = lane % 8;
#pragma unroll 1
        for (int pp = 0; pp < 4; ++pp) {
            const int lr = wave * 16 + pp * 4 + lane / 8;
            const int s = lr >> 5, dl = lr & 31;
            const long long row = (long long) s * D_EMBD + blockIdx.x * 32 + dl;
            float acc = 0.f;
            acc += dot<T_Q8_0>(Wu + (row * (256 / 32) + sub) * T_Q8_0::BYTES, 0, lq + sub * 32, ld + sub, nullptr);
            acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
            if (sub == 0) g[s][dl] = acc;
        }
    } else {
        const int sub = lane % 16;
#pragma unroll 1
        for (int pp = 0; pp < 8; ++pp) {
            const int lr = wave * 16 + pp * 2 + lane / 16;
            const int s = lr >> 5, dl = lr & 31;
            const long long row = (long long) s * D_EMBD + blockIdx.x * 32 + dl;
            float acc = 0.f;
            if (sub < 256 / 32) acc += dot<T_Q8_0>(Wu + (row * (256 / 32) + sub) * T_Q8_0::BYTES, 0, lq + sub * 32, ld + sub, nullptr);
            acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
            if (sub == 0) g[s][dl] = acc;
        }
    }
    __syncthreads();
    if (wave == 0) {
        const int i = blockIdx.x * 32 + lane;
        float m = R[i] * sc[0] * nw[i] * sigm(g[0][lane]);
#pragma unroll
        for (int s = 1; s < HC; ++s) m += R[s * D_EMBD + i] * sc[s] * nw[s * D_EMBD + i] * sigm(g[s][lane]);
        m *= 1.f / HC;
        mf[i] = m;
        wave_quant(m, mq, md, i);
    }
    if (!Wr) return;
    // phase 4 (the FFN mixer): the F32 router + shared-expert gate GEMV [2048 -> 257] of q4_router (row = wave * 64 + workgroup,
    // 16 lanes per row, the same arithmetic) on the finished mixed input, then the routing by the last workgroup to finish
    grid_barrier(bar + 8 * tk + 4, gridDim.x, err);
    {
        constexpr int NR = 257, TPR = 16;
        const int row = (lane < TPR) ? wave * 64 + blockIdx.x : NR, sub = lane % TPR;
        float acc = 0.f;
        if (row < NR) {
            constexpr int G = D_EMBD / 32 / TPR;
            const uint8_t * w = Wr + (long long) row * (D_EMBD / 32) * TR::BYTES;
            if constexpr (S) {
                // streamed (OPT-03): one group of 32 weights at a time (60 instead of 138 VGPR, occupancy 16 instead of 10: 384 instead
                // of 240 co-resident workgroups for the grid barriers), same group / element order of the accumulation
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float o[32];
                    TR::deq(w + (sub + TPR * g) * TR::BYTES, 0, o);
                    const float4 * x4 = (const float4 *)(mf + 32 * (sub + TPR * g));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 vv = x4[i];
                        acc += o[4*i] * vv.x + o[4*i + 1] * vv.y + o[4*i + 2] * vv.z + o[4*i + 3] * vv.w;
                    }
                }
            } else {
            float o[G][32];
#pragma unroll
            for (int g = 0; g < G; ++g) TR::deq(w + (sub + TPR * g) * TR::BYTES, 0, o[g]);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 * x4 = (const float4 *)(mf + 32 * (sub + TPR * g));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 vv = x4[i];
                    acc += o[g][4*i] * vv.x + o[g][4*i + 1] * vv.y + o[g][4*i + 2] * vv.z + o[g][4*i + 3] * vv.w;
                }
            }
            }
        }
        acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        logits += tk * 264; ids += tk * 8; wts_o += tk * 9; rcnt += tk;
        if (sub == 0 && row < NR) logits[row] = acc;
    }
    __syncthreads();
    if (t == 0) { __threadfence(); last = atomicAdd(rcnt, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = t; i < 257; i += 256) lg[i] = ld_dev(logits + i);
    __syncthreads();
    route_par256<V>(lg, ids, wts_o);
    if (t == 0) rcnt[0] = 0;
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<0>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer_rb(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<0, false, TR_BF16>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer_v(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<1>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer_v_rb(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<1, false, TR_BF16>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer_vs(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<1, true>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}
extern "C" __global__ void __launch_bounds__(256) q4_mixer_vs_rb(const uint8_t * __restrict__ Wd, int nrows, float * __restrict__ R,
        const float * __restrict__ ya, const float * __restrict__ ysh, int ytok, const float * __restrict__ wts, int na,
        const float * __restrict__ li_prev, const float * __restrict__ nw, int8_t * __restrict__ zq, float * __restrict__ zd,
        float * __restrict__ part, float eps, float * __restrict__ li, const uint8_t * __restrict__ Wu, float * __restrict__ mf,
        int8_t * __restrict__ mq, float * __restrict__ md, unsigned * bar, unsigned * err,
        const uint8_t * __restrict__ Wr, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts_o, unsigned * rcnt) {
    q4_mixer_impl<1, true, TR_BF16>(Wd, nrows, R, ya, ysh, ytok, wts, na, li_prev, nw, zq, zd, part, eps, li, Wu, mf, mq, md, bar, err, Wr, logits, ids, wts_o, rcnt);
}

// MoE routing by 128 threads, bit-identical to route_wave (model.hip): thread (wave v, lane l) holds the logits of the
// former threads 32v + l and 32(v + 4) + l; the softmax sum adds the 8 former waves' butterfly sums in wave order, as
// route_wave; the top-8 pick k of route_wave (largest p, ties to the lower index) is the expert of rank k, where rank =
// #{j : p_j > p_e or (p_j == p_e and j < e)}; the weight sum adds the picks in rank order, clamped as llama.cpp.
static __device__ __forceinline__ void route_par128(const float * lg, int * __restrict__ ids, float * __restrict__ wts) {
    // the rank test (p_j > p_e or (p_j == p_e and j < e)) as one 64-bit integer comparison of unique keys
    // (bits(p) << 8 | 255 - index; p >= 0 so its float bits order as unsigned), counted branch-free from the sign of
    // the difference (a compare per element made the compiler build SGPR masks and spill them: ~10 us)
    __shared__ unsigned long long kl[256];
    __shared__ float red[8], svk[8];
    __shared__ int sik[8];
    const int t = threadIdx.x, lane = t & 31, v = t >> 5;
    const float xa = lg[32 * v + lane], xb = lg[32 * (v + 4) + lane];
    float mx = fmaxf(warp_max(xa), warp_max(xb));
    if (lane == 0) { red[v] = mx; }
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    const float ea = expf(xa - mx), eb = expf(xb - mx);
    const float sa = warp_sum(ea), sb = warp_sum(eb);
    if (lane == 0) { red[v] = sa; red[v + 4] = sb; }
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += red[w];
    const float pa = ea / s, pb = eb / s;
    const int ia = 32 * v + lane, ib = 32 * (v + 4) + lane;
    const unsigned long long ka = ((unsigned long long) __float_as_uint(pa) << 8) | (unsigned) (255 - ia);
    const unsigned long long kb = ((unsigned long long) __float_as_uint(pb) << 8) | (unsigned) (255 - ib);
    kl[ia] = ka; kl[ib] = kb;
    __syncthreads();
    unsigned ra = 0, rb = 0;
#pragma unroll 16
    for (int j = 0; j < 256; ++j) {
        const unsigned long long kj = kl[j];
        ra += (unsigned)((ka - kj) >> 63);
        rb += (unsigned)((kb - kj) >> 63);
    }
    if (ra < 8) { svk[ra] = pa; sik[ra] = ia; }
    if (rb < 8) { svk[rb] = pb; sik[rb] = ib; }
    __syncthreads();
    if (t == 0) {
        float ssum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ssum += svk[k];
        ssum = fmaxf(ssum, 6.103515625e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) { ids[k] = sik[k]; wts[k] = svk[k] / ssum; }
        wts[8] = sigm(lg[256]);
    }
}

// q4_router: F32 router + shared-expert gate GEMV [2048 -> 257] (gemv_f32_impl<T_F32, 16, 4> arithmetic) + the routing of
//   moe_route (route_wave) by the last workgroup to finish (ticket counter, reset by it). grid ceil(257 / 4) x 128.
template <class TR>
static __device__ __forceinline__ void q4_router_impl(const uint8_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts, unsigned * cnt) {
    constexpr int NR = 257, TPR = 16, NW = 4;
    __shared__ float lg[NR];
    __shared__ bool last;
    const int tk = blockIdx.y;   // token (grid.y = B): x + 2048 tk, logits + 264 tk, ids + 8 tk, wts + 9 tk, own ticket
    x += tk * D_EMBD; logits += tk * 264; ids += tk * 8; wts += tk * 9; cnt += tk;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    // one row per wave (lanes 0..15; lanes 16..31 idle): twice the workgroups of 2 rows per wave for the same per-row
    // arithmetic (16 lanes, the same butterfly), more loads in flight on the 2 MB matrix. grid ceil(257 / 4) x 128.
    const int row = (lane < TPR) ? blockIdx.x * NW + wave : NR, sub = lane % TPR;
    float acc = 0.f;
    if (row < NR) {
        // the lane's 4 groups (gg = sub + 16 g) loaded up front (4 x 128 bytes in flight per lane instead of 1), then the
        // same products in the same order as the group loop
        constexpr int G = D_EMBD / 32 / TPR;
        const uint8_t * w = W + (long long) row * (D_EMBD / 32) * TR::BYTES;
        float o[G][32];
#pragma unroll
        for (int g = 0; g < G; ++g) TR::deq(w + (sub + TPR * g) * TR::BYTES, 0, o[g]);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 * x4 = (const float4 *)(x + 32 * (sub + TPR * g));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 vv = x4[i];
                acc += o[g][4*i] * vv.x + o[g][4*i + 1] * vv.y + o[g][4*i + 2] * vv.z + o[g][4*i + 3] * vv.w;
            }
        }
    }
    acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
    if (sub == 0 && row < NR) logits[row] = acc;
    __syncthreads();
    if (t == 0) { __threadfence(); last = atomicAdd(cnt, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = t; i < NR; i += NW * 32) lg[i] = ld_dev(logits + i);
    __syncthreads();
    route_par128(lg, ids, wts);
    if (t == 0) cnt[0] = 0;
}
extern "C" __global__ void __launch_bounds__(128) q4_router(const uint8_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts, unsigned * cnt) {
    q4_router_impl<T_F32>(W, x, logits, ids, wts, cnt);
}
extern "C" __global__ void __launch_bounds__(128) q4_router_rb(const uint8_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts, unsigned * cnt) {
    q4_router_impl<T_BF16>(W, x, logits, ids, wts, cnt);
}

// ---------------------------------------------------------------- PLE (per-layer n-gram embedding), layer 1
// rows: 16 gathered IQ4_NL rows of 128 (72 bytes each, head-major) -> e[2048] f32 (host-mapped or device memory).
// 64 threads, one 32-element block each.
extern "C" __global__ void __launch_bounds__(64) q4_ple_deq(const uint8_t * __restrict__ rows, float * __restrict__ e) {
    const int g = threadIdx.x;
    float o[32];
    T_IQ4_NL::deq(rows + g * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
    for (int i = 0; i < 32; ++i) e[g * 32 + i] = o[i];
}

// The PLE block on R (grid HC x 256, stream s per workgroup), kv = [ple_key . e (8192) | ple_value . e (2048)]:
//   key_s = rms(key_s) * nk_s; query_s = rms(R_s) * nq_s; sc = sum(key_s * query_s) / sqrt(2048)
//   g = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))); gated = value * g; x = rms(gated) * nc_s
//   conv (depthwise, kernel 4, dilation 3, causal): c = silu(w0 x[p-9] + w1 x[p-6] + w2 x[p-3] + w3 x[p]), the history
//   in a ring of 16 slots of 8192 (slot = position & 15, zeroed at sequence start)
//   R_s += gated + c
// dbg (optional, f32): [gate 4 | gated 8192 | conv_out 8192]
extern "C" __global__ void __launch_bounds__(256) q4_ple_block(float * __restrict__ R, const float * __restrict__ kv,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ nc, const __half * __restrict__ cw,
        float * __restrict__ ring, const int * __restrict__ posp, float eps, float * __restrict__ dbg) {
    __shared__ float red[32];
    const int s = blockIdx.x, t = threadIdx.x;
    const int pos = posp[0];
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
    float dot = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + t + 256 * r;
        dot += (k[r] * ks * nk[i]) * (q[r] * qs * nq[i]);
    }
    dot = block_sum<256>(dot, red);
    const float sc = dot * (1.f / sqrtf((float) D_EMBD));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
    const float g = sigm(sg * mag);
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
        const float c = silu(acc);
        cur[i] = x;
        Rs[t + 256 * r] += gv[r] + c;
        if (dbg) { dbg[4 + i] = gv[r]; dbg[4 + HC_D + i] = c; }
    }
    if (dbg && t == 0) dbg[s] = g;
}

// ---------------------------------------------------------------- Gated DeltaNet, Qwen4 variant (beta/alpha order, sigmoid gate)
extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4(const float * __restrict__ qkvz, const float * __restrict__ ab,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps, int inplace) {
    gdn_bw_impl<true>(qkvz, ab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, B, outf, outq, outd, sav, eps, inplace);
}
// workgroups past the 32 heads of a GDN launch (XTX_Q4_GDNPF): read the next kernel's weights [pf, pf + 16 pf16) once
// while the 32 head workgroups run their latency-bound scan, so that the GEMV after the launch finds them in the Infinity
// Cache (the scan leaves most CUs and most of the DRAM bandwidth idle). No outputs; reads only inside the range.
static __device__ __forceinline__ void gdn_pf(const uint4 * __restrict__ pf, long long pf16, float * __restrict__ sink) {
    const long long nt = (long long) (gridDim.x - 32) * blockDim.x;
    unsigned x = 0;
    for (long long i = (long long) (blockIdx.x - 32) * blockDim.x + threadIdx.x; i < pf16; i += nt) { const uint4 v = pf[i]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0x9e3779b9u && pf16 < 0) sink[0] = 0.f;   // never true (pf16 >= 0): keeps the loads
}
// the same with the ssm_beta_alpha GEMV folded in (B = 1): waves 0 / 1 of head h compute rows h (beta) and 32 + h (alpha)
// of the Q8_0 [2048 -> 64] GEMV from the q8 mixed input (lane mapping / order of gemv_q8_0_t32_w4_u2: 32 lanes per row,
// units sub and sub + 32) into LDS, which gdn_bw_impl reads as its ab vector (only entries h and 32 + h are used).
extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4_ab(const float * __restrict__ qkvz, const uint8_t * __restrict__ Wab,
        const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float eps, const uint4 * __restrict__ pf, long long pf16) {
    __shared__ float sab[64];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, h = blockIdx.x;
    if (h >= 32) { gdn_pf(pf, pf16, outd); return; }
    if (wave < 2) {
        const int row = wave * 32 + h;
        const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
        float acc = 0.f;
        acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq + lane * 32, xd + lane, nullptr);
        acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq + (lane + 32) * 32, xd + lane + 32, nullptr);
        acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (lane == 0) sab[row] = acc;
    }
    __syncthreads();
    gdn_bw_impl<true>(qkvz, sab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, 1, outf, outq, outd, nullptr, eps, 1);
}

// MTP verify form of gdn_bw_q4_ab (B <= 5 tokens, XTX_Q4_ABFUSE): waves 2 tk / 2 tk + 1 of head h compute rows h (beta) and
// 32 + h (alpha) of token tk with q4v_ab's lane mapping and order (32 lanes per row, units lane and lane + 32, the same
// butterfly) from the token's q8 mixed input (xq + 2048 tk, xd + 64 tk) into LDS; gdn_bw_impl reads ab[tk * 64 + ...] there.
// Replaces the q4v_ab launch before gdn_bw_q4; bit-identical.
extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4_abv(const float * __restrict__ qkvz, const uint8_t * __restrict__ Wab,
        const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps, int inplace, const uint4 * __restrict__ pf, long long pf16) {
    __shared__ float sab[8 * 64];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, h = blockIdx.x;
    if (h >= 32) { gdn_pf(pf, pf16, outd); return; }
    if (wave < 2 * B && wave < 16) {
        const int tk = wave >> 1, row = (wave & 1) * 32 + h;
        const int8_t * xq_t = xq + (long long) tk * D_EMBD;
        const float * xd_t = xd + tk * (D_EMBD / 32);
        const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
        float acc = 0.f;
        acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq_t + lane * 32, xd_t + lane, nullptr);
        acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq_t + (lane + 32) * 32, xd_t + lane + 32, nullptr);
        acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (lane == 0) sab[tk * 64 + row] = acc;
    }
    __syncthreads();
    gdn_bw_impl<true>(qkvz, sab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, B, outf, outq, outd, sav, eps, inplace);
}

// ---------------------------------------------------------------------------------------------------------------------------
// XTX_Q4_GDNOUT_FUSE (roadmap NEW-3 / V6a): the GDN launch also computes the ssm_out GEMV (Q8_0 [K -> nrows], decode: B = 1,
// verify: B <= 5 tokens). The 32 head workgroups run the scan exactly as gdn_bw_q4_ab / gdn_bw_q4_abv, publish their q8 output
// (release fence) and count themselves in cnt[0]; the npf >= 1 workgroups past them first read the ssm_out weights (gdn_pf, as
// XTX_Q4_GDNPF), then wait (bounded spin, s_sleep, err bit 0x100 on timeout) until the 32 heads are counted and compute the GEMV
// rows: wave task g (2 rows, 16 lanes per row) = the wave of gemv_q8_0_t16_w2_u1 (B = 1) / gemvb<B>_q8_0_t16_w2_u1 (B > 1) that
// covers rows 2 g, 2 g + 1, with the same unit loop, accumulation order and row reduction (the same values bit for bit). The
// heads (lower workgroup ids, dispatched first) never wait, so no co-residency is needed. The last GEMV workgroup resets cnt.
template <int NB>
static __device__ __forceinline__ void gdno_rows(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        float * __restrict__ y, int K, int nrows, int npf) {
    using T = T_Q8_0;
    constexpr int TPR = 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int nblk = K / T::QK;
    const int xtok = K, ytok = nrows;
    for (int g = wave * npf + (blockIdx.x - 32); g < nrows / 2; g += 32 * npf) {
        const int row = g * (32 / TPR) + lane / TPR;
        const int sub = lane % TPR;
        const uint8_t * w = W + (long long) row * nblk * T::BYTES;
        float acc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = 0.f;
        if (row < nrows) {
            const int nunits = nblk * T::UNITS;
#pragma unroll 1
            for (int t = sub; t < nunits; t += TPR) {
                const int blk = t / T::UNITS, u = t % T::UNITS;
                if constexpr (NB == 1) {
                    acc[0] += dot<T>(w + blk * T::BYTES, u, xq + blk * T::QK, xd + blk * (T::QK / 32), T::TAB());
                } else {
                    const typename T::R r = T::load(w + blk * T::BYTES, u);
#pragma unroll
                    for (int b = 0; b < NB; ++b)
                        acc[b] += T::dotr(r, u, xq + (long long) b * xtok + blk * T::QK, xd + (long long) b * xtok / 32 + blk * (T::QK / 32), T::TAB());
                }
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float a = acc[b];
            a += xshf<8>(a); a += xshf<4>(a); a += xshf<2>(a); a += xshf<1>(a);   // reduce_row<16>
            if (sub == 0 && row < nrows) y[(long long) b * ytok + row] = a;
        }
    }
}
// head side: publish the outputs, count the head (call after gdn_bw_impl, all threads)
static __device__ __forceinline__ void gdno_head_done(unsigned * cnt) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(cnt, 1u);
}
// GEMV side: prefetch, wait for the 32 heads, rows, reset
static __device__ __forceinline__ void gdno_tail(const uint4 * __restrict__ pf, long long pf16, float * __restrict__ sink, const uint8_t * __restrict__ Wo,
        const int8_t * __restrict__ xq, const float * __restrict__ xd, float * __restrict__ yo, int K, int nrows, int B, unsigned * __restrict__ cnt,
        unsigned * __restrict__ err) {
    gdn_pf(pf, pf16, sink);
    if (threadIdx.x == 0) {
        unsigned spins = 0;
        while (__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < 32u) {
            if (++spins > BAR_SPINS) { if (err) atomicOr(err, 0x100u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    const int npf = gridDim.x - 32;
    switch (B) {
    case 1: gdno_rows<1>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 2: gdno_rows<2>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 3: gdno_rows<3>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 4: gdno_rows<4>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 5: gdno_rows<5>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 6: gdno_rows<6>(Wo, xq, xd, yo, K, nrows, npf); break;
    case 7: gdno_rows<7>(Wo, xq, xd, yo, K, nrows, npf); break;
    default: gdno_rows<8>(Wo, xq, xd, yo, K, nrows, npf); break;
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cnt + 1, 1u) == (unsigned) npf - 1) { cnt[0] = 0; cnt[1] = 0; }
}
// gdn_bw_q4_ab + ssm_out (decode, B = 1). grid (32 + npf) x 1024, npf >= 1; pf / pf16 = the ssm_out weight range (pf_range)
extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4_abo(const float * __restrict__ qkvz, const uint8_t * __restrict__ Wab,
        const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float eps, const uint4 * __restrict__ pf, long long pf16,
        const uint8_t * __restrict__ Wo, float * __restrict__ yo, int K, int nrows, unsigned * __restrict__ cnt, unsigned * __restrict__ err) {
    __shared__ float sab[64];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, h = blockIdx.x;
    if (h >= 32) { gdno_tail(pf, pf16, outd, Wo, outq, outd, yo, K, nrows, 1, cnt, err); return; }
    if (wave < 2) {
        const int row = wave * 32 + h;
        const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
        float acc = 0.f;
        acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq + lane * 32, xd + lane, nullptr);
        acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq + (lane + 32) * 32, xd + lane + 32, nullptr);
        acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (lane == 0) sab[row] = acc;
    }
    __syncthreads();
    gdn_bw_impl<true>(qkvz, sab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, 1, outf, outq, outd, nullptr, eps, 1);
    gdno_head_done(cnt);
}
// gdn_bw_q4_abv + ssm_out (MTP verify, B <= 5 tokens; y rows of token tk at yo + nrows tk, q8 input of token tk at outq + K tk)
extern "C" __global__ void __launch_bounds__(1024) gdn_bw_q4_abvo(const float * __restrict__ qkvz, const uint8_t * __restrict__ Wab,
        const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps, int inplace, const uint4 * __restrict__ pf, long long pf16,
        const uint8_t * __restrict__ Wo, float * __restrict__ yo, int K, int nrows, unsigned * __restrict__ cnt, unsigned * __restrict__ err) {
    __shared__ float sab[8 * 64];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, h = blockIdx.x;
    if (h >= 32) { gdno_tail(pf, pf16, outd, Wo, outq, outd, yo, K, nrows, B, cnt, err); return; }
    if (wave < 2 * B && wave < 16) {
        const int tk = wave >> 1, row = (wave & 1) * 32 + h;
        const int8_t * xq_t = xq + (long long) tk * D_EMBD;
        const float * xd_t = xd + tk * (D_EMBD / 32);
        const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
        float acc = 0.f;
        acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq_t + lane * 32, xd_t + lane, nullptr);
        acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq_t + (lane + 32) * 32, xd_t + lane + 32, nullptr);
        acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
        if (lane == 0) sab[tk * 64 + row] = acc;
    }
    __syncthreads();
    gdn_bw_impl<true>(qkvz, sab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, B, outf, outq, outd, sav, eps, inplace);
    gdno_head_done(cnt);
}

// ---------------------------------------------------------------- QSA (Qwen sparse attention): lightning indexer + top-k
// docs/QWEN4.md 2.3. Per attention layer: raw indexer key k = k_proj . x (128, f16 cache row per cell); when cell p with
// p % 4 == 3 is written, pool p / 4 = rope(rms(mean of the 4 raw keys) * k_norm, position p - 3) -> f16 pool cache;
// indexer query q_h = rope(rms(q_proj . x)_h * q_norm, p) (4 heads x 128); score(pool) = sum_h relu(q_h . k_pool) /
// sqrt(128) over the complete pools (end <= p); the top min(n, 512) pools (radix select, ties to the lower index) plus the
// incomplete tail ((p + 1) % 4 cells) are gathered into a compact K/V scratch in the cache's tiled layout, and the shared
// decode attention runs over it. Pools are 4 aligned cells, the tail starts at a multiple of 4: the selection is a list
// of 4-cell groups. RoPE: NEOX pairs on the first n_rot dims (IMRoPE with equal text positions), as attn_prep_b.
#define IDX_D 128
// Pool-contiguous 4-key K / V cache offsets (elements), matching k_off / v_off / v_sc_off in prefill.hip
static __device__ __forceinline__ long long q4_k_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((j & 3) << 4) + (d & 15); }
static __device__ __forceinline__ long long q4_v_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((d & 15) << 2) + (j & 3); }
static __device__ __forceinline__ long long q4_v_sc_off(int j, int d) { return ((long long)(j >> 2) << 5) + ((d >> 5) << 2) + (j & 3); }
#define IDX_H 4
// group of 128 threads (wave w of the group = threadIdx.x / 32 % 4): sum over the group, red = 4 floats of the group
static __device__ __forceinline__ float group128_sum(float v, float * red) {
    v = warp_sum(v);
    const int w = (threadIdx.x >> 5) & 3, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}
static __device__ __forceinline__ float idx_rope(float y, float * sx, int d, int pos, float theta_scale, int n_rot) {
    sx[d] = y;
    __syncthreads();
    float r = y;
    const int half = n_rot / 2;
    if (d < n_rot) {
        const int i = d % half;
        float theta = (float) pos;
        for (int j = 0; j < i; ++j) theta *= theta_scale;
        const float c = cosf(theta), s = sinf(theta);
        r = d < half ? sx[d] * c - sx[d + half] * s : sx[d - half] * s + sx[d] * c;
    }
    return r;
}
// raw indexer key ring: 16 slots per attention layer (3 prior tail cells + up to BMAX=8 verify tokens are disjoint mod 16,
// so verify/rollback never overwrite live tail cells; saves ~352 MB VRAM at ctx 131072 vs full-context raw cache).
#define IDXR_RING 16
#define IDXR_MASK (IDXR_RING - 1)
// proj = [k_raw 128 | q 4 x 128] (f32), grid 1 x 512: group h of 128 threads = query head h; group 0 also stores the raw
// key (f16) and, at pool completion, the pooled key. V (MTP verify, q4v_idx_prep): the batch's tokens run in parallel;
// cells c >= pos0 of the pool come from the batch's projection rows (c - pos0) as (_Float16) proj, the value the raw
// cache holds for them (written by this launch, so not read back); cells < pos0 from the raw ring (earlier rounds).
template <bool V>
static __device__ __forceinline__ void idx_prep_impl(const float * __restrict__ proj, const float * __restrict__ kn,
        const float * __restrict__ qn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int pos,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot, const float * __restrict__ proj0, int pos0) {
    __shared__ float red[IDX_H][4];
    __shared__ float sx[IDX_H][IDX_D];
    const int t = threadIdx.x, h = t >> 7, d = t & 127;
    const _Float16 kr = (_Float16) proj[d];
    if (h == 0) raw[(long long)(pos & IDXR_MASK) * IDX_D + d] = kr;
    const float x = proj[IDX_D + t];
    const float ss = group128_sum(x * x, red[h]);
    const float y = x / sqrtf(ss / IDX_D + eps) * qn[d];
    qout[t] = idx_rope(y, sx[h], d, pos, theta_scale, n_rot);
    if ((pos & 3) != 3) return;                          // block-uniform
    __syncthreads();
    // pooled key (computed by every group, stored by group 0): ((k0 + k1) + k2) + k3, / 4, as llama.cpp's slice sum
    auto cell = [&](int i) -> float {                    // raw key of cell pos - 3 + i (i < 3)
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
    const float pr = idx_rope(py, sx[h], d, pos - 3, theta_scale, n_rot);
    if (h == 0) pool[(long long)(pos >> 2) * IDX_D + d] = (_Float16) pr;
}
extern "C" __global__ void __launch_bounds__(512) q4_idx_prep(const float * __restrict__ proj, const float * __restrict__ kn,
        const float * __restrict__ qn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot) {
    idx_prep_impl<false>(proj, kn, qn, raw, pool, posp[0], qout, eps, theta_scale, n_rot, nullptr, 0);
}
// MTP verify (docs/QWEN4.md 22): the B tokens of the batch at once, token t = blockIdx.x at posp[0] + t; projection rows
// proj + 640 t (layout of the batched indexer GEMV), roped queries qout + 512 t. grid B x 512
extern "C" __global__ void __launch_bounds__(512) q4v_idx_prep(const float * __restrict__ proj, const float * __restrict__ kn,
        const float * __restrict__ qn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp,
        float * __restrict__ qout, float eps, float theta_scale, int n_rot) {
    const int tk = blockIdx.x, pos0 = posp[0];
    idx_prep_impl<true>(proj + (long long) tk * 640, kn, qn, raw, pool, pos0 + tk, qout + (long long) tk * 512, eps, theta_scale, n_rot,
                        proj, pos0);
}
// Orthonormal Walsh-Hadamard transform over groups of N consecutive threads of a 256-thread block (matches prefill.hip fwht)
template <int N>
static __device__ __forceinline__ float q4_fwht(float v, float * sh) {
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
static __device__ __forceinline__ void q4_q8_store(float x, int8_t * dst, _Float16 * sdst) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    *dst = (int8_t) roundf(x * id);
    if ((threadIdx.x & 31) == 0) *sdst = (_Float16) d;
}

// OPT-04 Fusion A: attn_prep (Q / K RMSNorm, RoPE, f16 or q8_0+Hadamard K / V store; matches attn_prep_b bit-for-bit)
// and idx_prep in ONE launch, grid (19, T) x 512: blocks 0..17 (threads 0..255, the other waves exit at once) prepare
// the q / kv heads of token blockIdx.y, block 18 runs idx_prep for it. The two parts touch disjoint buffers.
// KV (MTP ingest, XTX_Q4_INGEST_TRIM): grid (3, T), blocks 0..1 = the kv heads only (head 16 + blockIdx.x), block 2 = idx_prep.
template <bool V, bool KV = false>
static __device__ __forceinline__ void attn_idx_prep_impl(const float * __restrict__ qkv, int ld, const float * __restrict__ qnw,
        const float * __restrict__ knw, uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pposp,
        _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot, long long hsk, long long hsv,
        const float * __restrict__ iproj, const float * __restrict__ ikn, const float * __restrict__ iqn, _Float16 * __restrict__ raw,
        _Float16 * __restrict__ pool, const int * __restrict__ iposp, float * __restrict__ qidx,
        int ctx, int kq8, int vq8, int krot, int vrot) {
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
            float theta = (float) pos;
            for (int j = 0; j < i; ++j) theta *= theta_scale;
            const float c = cosf(theta), s = sinf(theta);
            r = t < half ? sx[t] * c - sx[t + half] * s : sx[t - half] * s + sx[t] * c;
        }
        if (krot) r = q4_fwht<256>(r, sx);
        if (isq) {
            q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
        } else {
            const int kv = hb - NH;
            uint8_t * kh = kc + kv * hsk;
            if (kq8) q4_q8_store(r, (int8_t *) kh + q4_k_off(pos, t), (_Float16 *)(kh + (long long) ctx * 256) + (long long) pos * 8 + (t >> 5));
            else ((_Float16 *) kh)[q4_k_off(pos, t)] = (_Float16) r;
            float v = row[NH * 2 * D + 2 * D + kv * D + t];
            if (vrot) v = q4_fwht<64>(v, sx);
            uint8_t * vh = vc + kv * hsv;
            if (vq8) q4_q8_store(v, (int8_t *) vh + q4_v_off(pos, t), (_Float16 *)(vh + (long long) ctx * 256) + q4_v_sc_off(pos, t));
            else ((_Float16 *) vh)[q4_v_off(pos, t)] = (_Float16) v;
        }
        return;
    }
    if constexpr (V) {
        const int pos0 = iposp[0];
        idx_prep_impl<true>(iproj + (long long) tk * 640, ikn, iqn, raw, pool, pos0 + tk, qidx + (long long) tk * 512, eps, theta_scale, n_rot, iproj, pos0);
    } else {
        idx_prep_impl<false>(iproj, ikn, iqn, raw, pool, iposp[0], qidx, eps, theta_scale, n_rot, nullptr, 0);
    }
}
#define ATTN_IDX_PREP_ARGS const float * __restrict__ qkv, int ld, const float * __restrict__ qnw, const float * __restrict__ knw, \
    uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ pposp, _Float16 * __restrict__ q16, float qscale, \
    float eps, float theta_scale, int n_rot, long long hsk, long long hsv, const float * __restrict__ iproj, const float * __restrict__ ikn, \
    const float * __restrict__ iqn, _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ iposp, float * __restrict__ qidx, \
    int ctx, int kq8, int vq8, int krot, int vrot
extern "C" __global__ void __launch_bounds__(512) q4_attn_idx_prep(ATTN_IDX_PREP_ARGS) {
    attn_idx_prep_impl<false>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot);
}
extern "C" __global__ void __launch_bounds__(512) q4v_attn_idx_prep(ATTN_IDX_PREP_ARGS) {
    attn_idx_prep_impl<true>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot);
}
// MTP ingest (XTX_Q4_INGEST_TRIM): K / V of the 2 kv heads + idx_prep (raw key, pooled keys, query) of the T tokens. grid (3, T) x 512
extern "C" __global__ void __launch_bounds__(512) q4v_ingest_kv_idx_prep(ATTN_IDX_PREP_ARGS) {
    attn_idx_prep_impl<true, true>(qkv, ld, qnw, knw, kc, vc, pposp, q16, qscale, eps, theta_scale, n_rot, hsk, hsv, iproj, ikn, iqn, raw, pool, iposp, qidx, ctx, kq8, vq8, krot, vrot);
}
// score of every complete pool (one wave per pool, lane = 4 dims): grid ceil(ctx / 4 / 8) x 256
static __device__ __forceinline__ void idx_score_impl(const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos,
        float * __restrict__ scores) {
    const int nvis = (pos + 1) >> 2;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= nvis) return;                               // wave-uniform
    const uint2 kw = *(const uint2 *)(pool + (long long) j * IDX_D + lane * 4);
    const _Float16 * kh = (const _Float16 *) &kw;
    const float k0 = (float) kh[0], k1 = (float) kh[1], k2 = (float) kh[2], k3 = (float) kh[3];
    const float w = 1.f / sqrtf((float) IDX_D);
    float sc = 0.f;
#pragma unroll
    for (int hh = 0; hh < IDX_H; ++hh) {
        const float4 qv = *(const float4 *)(q + hh * IDX_D + lane * 4);
        const float qk = warp_sum(qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3);
        sc += fmaxf(qk, 0.f) * w;
    }
    if (lane == 0) scores[j] = sc;
}
extern "C" __global__ void __launch_bounds__(256) q4_idx_score(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores) {
    idx_score_impl(pool, q, posp[0], scores);
}
// MTP verify: token t = blockIdx.y at posp[0] + t, query q + 512 t, scores + lds t. grid (ceil(ctx / 4 / 8), B) x 256
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds) {
    const int tk = blockIdx.y;
    idx_score_impl(pool, q + (long long) tk * 512, posp[0] + tk, scores + (long long) tk * lds);
}
// MTP verify, one pass over the pool for all B tokens (docs/OPTIMIZATION_ROADMAP.md OPT-02): persistent grid (G workgroups x 8 waves,
// wave = one pool at a time, pools j = gw, gw + 8 G, ..), the B roped queries of the lane in registers, the pool key vector loaded once
// and scored for every token with exactly the arithmetic of idx_score_impl (token t: pos0 + t, scores + lds t, pools < (pos0 + t + 1) >> 2).
// The grid does not depend on the position (hipGraph).
template <int B>
static __device__ __forceinline__ void idx_score_b_impl(const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos0,
        float * __restrict__ scores, const int lds) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int nvis_max = (pos0 + B) >> 2;                // token B - 1 sees (pos0 + B) >> 2 pools
    const float w = 1.f / sqrtf((float) IDX_D);
    float4 qv[B][IDX_H];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int hh = 0; hh < IDX_H; ++hh) qv[t][hh] = *(const float4 *)(q + (long long) t * 512 + hh * IDX_D + lane * 4);
    const int stride = gridDim.x * 8;
    for (int j = blockIdx.x * 8 + wv; j < nvis_max; j += stride) {
        const uint2 kw = *(const uint2 *)(pool + (long long) j * IDX_D + lane * 4);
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
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    const int pos0 = posp[0];
    switch (B) {
    case 1: idx_score_b_impl<1>(pool, q, pos0, scores, lds); break;
    case 2: idx_score_b_impl<2>(pool, q, pos0, scores, lds); break;
    case 3: idx_score_b_impl<3>(pool, q, pos0, scores, lds); break;
    case 4: idx_score_b_impl<4>(pool, q, pos0, scores, lds); break;
    case 5: idx_score_b_impl<5>(pool, q, pos0, scores, lds); break;
    case 6: idx_score_b_impl<6>(pool, q, pos0, scores, lds); break;
    case 7: idx_score_b_impl<7>(pool, q, pos0, scores, lds); break;
    default: idx_score_b_impl<8>(pool, q, pos0, scores, lds); break;
    }
}
// one entry point per B (OPT-02 follow-up): the register arrays are sized for B, not for the worst case B = 8 of the switch above
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b1(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<1>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b2(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<2>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b3(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<3>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b4(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<4>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b5(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<5>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b6(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<6>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b7(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<7>(pool, q, posp[0], scores, lds);
}
extern "C" __global__ void __launch_bounds__(256) q4v_idx_score_b8(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        const int * __restrict__ posp, float * __restrict__ scores, int lds, int B) {
    idx_score_b_impl<8>(pool, q, posp[0], scores, lds);
}
// block-wide exclusive prefix sum of v over the 1024 threads (thread order); wt = 32 ints of LDS; *total = the sum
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
// top-k pool selection (QSA): the topk largest of the nvis pool scores, ties to the lower index. Scores are >= 0 (relu
// sums), so their float bits order as unsigned. One workgroup of 1024 threads per row:
//  - thread t holds the scores of pools t + 1024 i, i < R = ceil(nvis / 1024) (coalesced loads; R <= Q4_SEL_R, so
//    nvis <= 65536), in registers; the loops run to RB = R rounded up to a power of two (template), not to 64;
//  - radix select (4 x 8 bits, LDS histograms) of the topk-th largest bits T and of k = how many pools equal to T to
//    take; the histogram adds of a thread are merged per run of equal bins (one atomic per run) and per wave when the
//    whole wave's run ends in the same bin;
//  - bitmaps (one 32-bit word per wave and i: pools of a word are 32 consecutive indices) of the pools > T and == T, the
//    first k set bits of the == T map in index order (block scan over the words), sel bitmap = gt | eq taken.
// Same selection as the earlier per-thread-range version (qsa-select-test compares both with a CPU reference).
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "q4_idx_select: the bitmap words are one wave32 ballot"
#endif
#define Q4_SEL_R 64
#define Q4_SEL_W (Q4_SEL_R * 1024 / 32)
// the 4 x 8-bit radix select of the topk-th largest bits (*prefix) and of how many pools equal to it to take (*kq)
template <int RB>
static __device__ __forceinline__ void sel_radix(const unsigned (&u)[RB], int nvis, int topk, unsigned * hist, unsigned * sh, int * wt,
        unsigned * prefix_o, unsigned * k_o) {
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
        // last run: one add per wave if every lane with a run ends in the same bin
        const unsigned cb0 = __builtin_amdgcn_readfirstlane(cc ? cb : 0xffffffffu);
        const bool same = (unsigned) __ballot(cc != 0 && cb != cb0) == 0u && cb0 != 0xffffffffu;
        if (same) {
            unsigned s = cc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 32);
            if (lane == 0 && s) atomicAdd(&hist[cb0], s);
        } else if (cc) atomicAdd(&hist[cb], cc);
        __syncthreads();
        // bins from the top: thread t < 256 looks at bin 255 - t; above = count in the higher bins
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
// bitmaps of the pools > T (gtb) and the first k pools == T in index order (added to gtb); u = the scores' bits of this thread
template <int RB>
static __device__ __forceinline__ void sel_tail(const unsigned (&u)[RB], int nvis, unsigned prefix, unsigned k, int * wt,
        unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x, lane = t & 31;
    const int R = (nvis + 1023) >> 10;
    // bitmaps: word (t >> 5) + 32 i of a wave = pools 1024 i + 32 (t >> 5) .. + 31 = the wave's 32 lanes
#pragma unroll
    for (int i = 0; i < RB; ++i) {
        if (i >= R) continue;                            // uniform
        const int j = t + 1024 * i;
        const unsigned g = (unsigned) __ballot(j < nvis && u[i] > prefix);
        const unsigned e = (unsigned) __ballot(j < nvis && u[i] == prefix);
        if (lane == 0) { gtb[j >> 5] = g; eqb[j >> 5] = e; }
    }
    __syncthreads();
    // the first k pools == T: thread t owns words 2t, 2t + 1 (index order), rank = equal pools in lower words
    const int nw = (nvis + 31) >> 5;
    const unsigned e0 = 2 * t < nw ? eqb[2 * t] : 0u, e1 = 2 * t + 1 < nw ? eqb[2 * t + 1] : 0u;
    int tot;
    const int r0 = blk_excl_scan(__popc(e0) + __popc(e1), wt, &tot);
    auto take = [&](unsigned e, int r) -> unsigned {     // the lowest max(0, k - r) set bits of e
        unsigned o = 0;
        for (int m = (int) k - r; m > 0 && e; --m) { const unsigned b = e & (0u - e); o |= b; e ^= b; }
        return o;
    };
    if (2 * t < nw) gtb[2 * t] |= take(e0, r0);
    if (2 * t + 1 < nw) gtb[2 * t + 1] |= take(e1, r0 + __popc(e0));
    __syncthreads();
}
template <int RB>
static __device__ __forceinline__ void sel_bits(const float * __restrict__ src, int nvis, int topk, unsigned * hist,
        unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(src[j]) : 0u; }
    unsigned prefix, k;
    sel_radix<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
    sel_tail<RB>(u, nvis, prefix, k, wt, gtb, eqb);
}
// OPT-06 (XTX_Q4_SEL2): the same selection with one pass over the scores for a 12-bit histogram (bits >> 20), the candidates
// = the pools in the threshold bin and above (<= Q4_SEL2_CAP, else the 4 x 8-bit passes above), and two 10-bit radix passes over
// the threshold bin's candidates only; the bitmaps / the first-k-equal rule are those of sel_bits (index order), so the
// selection is the same set of pools. LDS: hist 4096 words (the 8-bit passes use the first 256), cand aliases gtb / eqb.
#define Q4_SEL2_CAP 4096
template <int RB>
static __device__ __forceinline__ void sel_bits2(const float * __restrict__ src, int nvis, int topk, unsigned * hist,
        unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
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
    // threshold bin: thread t owns the 4 bins 4095 - 4t .. 4092 - 4t (descending); above = pools in the higher bins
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
        sel_radix<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
        sel_tail<RB>(u, nvis, prefix, k, wt, gtb, eqb);
        return;
    }
    unsigned * cand = gtb;                                   // gtb + eqb are contiguous (one array in the caller)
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
    // two 10-bit passes over the candidates of the threshold bin: bits 19..10, then 9..0
    unsigned want = (unsigned) topk - nabove;                // the want-th largest of the threshold bin
    unsigned pre = t12;                                      // value >> 20, then >> 10, then the full bits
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
    sel_tail<RB>(u, nvis, pre, want, wt, gtb, eqb);
}
// OPT-06 (XTX_Q4_SEL3): the 4 x 8-bit radix select of sel_radix as 3 passes of 11 / 11 / 10 bits (bits 31..21, 20..10, 9..0; LDS
// hist 2048 words): one pass (histogram, two block syncs, scan) fewer for the long-context rows (> 8192 pools) where sel_bits2 loses.
// The selected bits T and k are the same as of sel_radix (the radix of the top-k-th value is unique), so the selection is the same.
template <int RB>
static __device__ __forceinline__ void sel_radix3(const unsigned (&u)[RB], int nvis, int topk, unsigned * hist, unsigned * sh, int * wt,
        unsigned * prefix_o, unsigned * k_o) {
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
        // bins from the top: thread t owns bins nbins - 1 - PB t - q (q < PB = nbins / 1024)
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
template <int RB>
static __device__ __forceinline__ void sel_list3(const float * __restrict__ scores, int nvis, int topk, int * __restrict__ sel,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(scores[j]) : 0u; }
    unsigned prefix, k;
    sel_radix3<RB>(u, nvis, topk, hist, sh, wt, &prefix, &k);
    sel_tail<RB>(u, nvis, prefix, k, wt, gtb, eqb);
    const int nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = 64 * t + __ffs(w) - 1;
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = 64 * t + 32 + __ffs(w) - 1;
}
template <int RB>
static __device__ __forceinline__ void sel_list2(const float * __restrict__ scores, int nvis, int topk, int * __restrict__ sel,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    sel_bits2<RB>(scores, nvis, topk, hist, sh, wt, gtb, eqb);
    const int t = threadIdx.x, nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = 64 * t + __ffs(w) - 1;
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = 64 * t + 32 + __ffs(w) - 1;
}
template <int RB>
static __device__ __forceinline__ void sel_list(const float * __restrict__ scores, int nvis, int topk, int * __restrict__ sel,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    sel_bits<RB>(scores, nvis, topk, hist, sh, wt, gtb, eqb);
    const int t = threadIdx.x, nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = 64 * t + __ffs(w) - 1;
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = 64 * t + 32 + __ffs(w) - 1;
}
// sel[0] = number of 4-cell groups, sel[1] = position of the last selected key in the compact scratch (the attention
// "pos"), sel[2..] = group indices in increasing order (the tail group last). One workgroup; n_vis <= topk: every pool.
static __device__ __forceinline__ void idx_select_impl(const float * __restrict__ scores, const int pos, int topk, int * __restrict__ sel) {
    __shared__ unsigned hist[256];
    __shared__ unsigned sh[2];
    __shared__ int wt[32];
    __shared__ unsigned gtb[Q4_SEL_W], eqb[Q4_SEL_W];
    const int t = threadIdx.x;
    const int nvis = (pos + 1) >> 2, ntail = (pos + 1) & 3;
    const int ntop = min(nvis, topk);
    if (t == 0) { sel[0] = ntop + (ntail > 0); sel[1] = 4 * ntop + ntail - 1; if (ntail) sel[2 + ntop] = nvis; }
    if (nvis <= topk) {
        for (int g = t; g < nvis; g += 1024) sel[2 + g] = g;
        return;
    }
    const int R = (nvis + 1023) >> 10;                   // uniform; nvis <= 65536 (host check: ctx <= 262144)
    if (R <= 2) sel_list<2>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 4) sel_list<4>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 8) sel_list<8>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 16) sel_list<16>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 32) sel_list<32>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else sel_list<64>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
}
static __device__ __forceinline__ void idx_select_impl2(const float * __restrict__ scores, const int pos, int topk, int * __restrict__ sel) {
    __shared__ unsigned hist[4096];
    __shared__ unsigned sh[4];
    __shared__ int wt[32];
    __shared__ unsigned bm[2 * Q4_SEL_W];                // gtb = bm, eqb = bm + Q4_SEL_W (the 4096 candidates alias them)
    unsigned * gtb = bm, * eqb = bm + Q4_SEL_W;
    const int t = threadIdx.x;
    const int nvis = (pos + 1) >> 2, ntail = (pos + 1) & 3;
    const int ntop = min(nvis, topk);
    if (t == 0) { sel[0] = ntop + (ntail > 0); sel[1] = 4 * ntop + ntail - 1; if (ntail) sel[2 + ntop] = nvis; }
    if (nvis <= topk) {
        for (int g = t; g < nvis; g += 1024) sel[2 + g] = g;
        return;
    }
    const int R = (nvis + 1023) >> 10;
    if (R <= 2) sel_list<2>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 4) sel_list2<4>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 8) sel_list2<8>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    // R > 8 (more than 8192 pools = 32k context): the 4 x 8-bit version, measured faster in the model there (OPT-06, us per MTP2 round of
    // 10 layers, 4 x 8-bit vs 12-bit + candidates: 32k 207 vs 179.5, 48k 187.7 vs 183.9, 64k 220.4 vs 227.6, 127k 235 vs 264)
    else if (R <= 16) sel_list<16>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 32) sel_list<32>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else sel_list<64>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
}
static __device__ __forceinline__ void idx_select_impl3(const float * __restrict__ scores, const int pos, int topk, int * __restrict__ sel) {
    __shared__ unsigned hist[4096];
    __shared__ unsigned sh[4];
    __shared__ int wt[32];
    __shared__ unsigned bm[2 * Q4_SEL_W];
    unsigned * gtb = bm, * eqb = bm + Q4_SEL_W;
    const int t = threadIdx.x;
    const int nvis = (pos + 1) >> 2, ntail = (pos + 1) & 3;
    const int ntop = min(nvis, topk);
    if (t == 0) { sel[0] = ntop + (ntail > 0); sel[1] = 4 * ntop + ntail - 1; if (ntail) sel[2 + ntop] = nvis; }
    if (nvis <= topk) {
        for (int g = t; g < nvis; g += 1024) sel[2 + g] = g;
        return;
    }
    const int R = (nvis + 1023) >> 10;
    if (R <= 2) sel_list<2>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 4) sel_list2<4>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 8) sel_list2<8>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 16) sel_list3<16>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else if (R <= 32) sel_list3<32>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
    else sel_list3<64>(scores, nvis, topk, sel, hist, sh, wt, gtb, eqb);
}
extern "C" __global__ void __launch_bounds__(1024) q4_idx_select3(const float * __restrict__ scores, const int * __restrict__ posp,
        int topk, int * __restrict__ sel) {
    idx_select_impl3(scores, posp[0], topk, sel);
}
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_select3(const float * __restrict__ scores, int lds, const int * __restrict__ posp,
        int topk, int * __restrict__ sel, int sels) {
    const int tk = blockIdx.x;
    idx_select_impl3(scores + (long long) tk * lds, posp[0] + tk, topk, sel + (long long) tk * sels);
}
extern "C" __global__ void __launch_bounds__(1024) q4_idx_select2(const float * __restrict__ scores, const int * __restrict__ posp,
        int topk, int * __restrict__ sel) {
    idx_select_impl2(scores, posp[0], topk, sel);
}
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_select2(const float * __restrict__ scores, int lds, const int * __restrict__ posp,
        int topk, int * __restrict__ sel, int sels) {
    const int tk = blockIdx.x;
    idx_select_impl2(scores + (long long) tk * lds, posp[0] + tk, topk, sel + (long long) tk * sels);
}
extern "C" __global__ void __launch_bounds__(1024) q4_idx_select(const float * __restrict__ scores, const int * __restrict__ posp,
        int topk, int * __restrict__ sel) {
    idx_select_impl(scores, posp[0], topk, sel);
}
// MTP verify: token t = blockIdx.x at posp[0] + t, scores + lds t, selection sel + sels t (sels >= topk + 3). grid B x 1024
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_select(const float * __restrict__ scores, int lds, const int * __restrict__ posp,
        int topk, int * __restrict__ sel, int sels) {
    const int tk = blockIdx.x;
    idx_select_impl(scores + (long long) tk * lds, posp[0] + tk, topk, sel + (long long) tk * sels);
}
// ---------------------------------------------------------------------------------------------------------------------------
// XTX_Q4_SCSEL (roadmap section 15 #3): indexer pool score + top-k select in ONE launch for the decode step, the MTP draft step and
// the verify (B tokens). Output = q4v_idx_score_b<B> + q4v_idx_select3 (same scores bit for bit, same selection):
//  - score phase: G persistent workgroups x 32 waves; wave w of the grid scores pools w + 32 G (it NP + p) with the arithmetic of
//    idx_score_b_impl (the NP pool keys of a wave are loaded before the first is scored: more bytes in flight). Each workgroup also
//    counts its scores per token in an LDS histogram of the top 11 bits (= pass 1 of sel_radix3) and adds the non-zero bins to
//    the token's global histogram gh[t][2048].
//  - ticket: after its scores and bins are stored (release fence) a workgroup takes a ticket cnt[0]; the workgroups with the last
//    B tickets become the selectors of tokens 0..B-1. A selector waits (bounded spin, s_sleep, err bit 0x100 on timeout) until all
//    G tickets are taken; the others exit at once, so no co-residency is needed. The selector runs sel_radix3 with pass 1 read
//    from gh (the counts of the same pools, so the same bins; then passes 2 and 3, the bitmaps and the list of sel_list3), and
//    zeroes its gh row; the last selector resets cnt[0..1]. gh and cnt are zero between launches (hipGraph safe).
// The radix of the topk-th largest bits is unique, so the selection equals idx_select_impl3's for every R (its R <= 8 paths use
// other passes for the same set). grid G x 1024 (G from the host, any value >= B).
#define SCSEL_NP 8
#define SCSEL_SPINS (1u << 22)
template <int RB>
static __device__ __forceinline__ void scsel_list(const float * __restrict__ scores, int nvis, int topk, int * __restrict__ sel,
        unsigned * hist, unsigned * sh, int * wt, unsigned * gtb, unsigned * eqb) {
    const int t = threadIdx.x;
    const int R = (nvis + 1023) >> 10;
    unsigned u[RB];
#pragma unroll
    for (int i = 0; i < RB; ++i) { const int j = t + 1024 * i; u[i] = (i < R && j < nvis) ? __float_as_uint(scores[j]) : 0u; }
    // sel_radix3 with the pass-1 histogram already in hist[0..2048)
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
    sel_tail<RB>(u, nvis, prefix, k, wt, gtb, eqb);
    const int nw = (nvis + 31) >> 5;
    const unsigned w0 = 2 * t < nw ? gtb[2 * t] : 0u, w1 = 2 * t + 1 < nw ? gtb[2 * t + 1] : 0u;
    int tot;
    int out = 2 + blk_excl_scan(__popc(w0) + __popc(w1), wt, &tot);
    for (unsigned w = w0; w; w &= w - 1) sel[out++] = 64 * t + __ffs(w) - 1;
    for (unsigned w = w1; w; w &= w - 1) sel[out++] = 64 * t + 32 + __ffs(w) - 1;
}
template <int B>
static __device__ __forceinline__ void idx_scsel_impl(const _Float16 * __restrict__ pool, const float * __restrict__ q, const int pos0,
        float * __restrict__ scores, const int lds, const int topk, int * __restrict__ sel, const int sels, unsigned * __restrict__ gh,
        unsigned * __restrict__ cnt, unsigned * __restrict__ err) {
    constexpr int SM = B * 2048 > 6144 ? B * 2048 : 6144;
    __shared__ unsigned sm[SM];                          // score phase: B x 2048 bins; select phase: hist 2048 | gtb 2048 | eqb 2048
    __shared__ unsigned sh[4];
    __shared__ int wt[32];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    for (int i = tid; i < B * 2048; i += 1024) sm[i] = 0;
    __syncthreads();
    // ---- score phase (idx_score_b_impl arithmetic per pool and token)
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
                kw[p] = j < nvis_max ? *(const uint2 *)(pool + (long long) j * IDX_D + lane * 4) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int p = 0; p < SCSEL_NP; ++p) {
                const int j = j0 + p * nwv;
                if (j >= nvis_max) break;                // wave-uniform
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
    // ---- ticket: the last B workgroups select (token = ticket - (G - B))
    __threadfence();
    __syncthreads();
    if (tid == 0) sh[0] = atomicAdd(cnt, 1u);
    __syncthreads();
    const int tk = (int) sh[0] - ((int) gridDim.x - B);
    if (tk < 0) return;                                  // uniform
    if (tid == 0) {
        unsigned spins = 0;
        while (__hip_atomic_load(cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {
            if (++spins > SCSEL_SPINS) { if (err) atomicOr(err, 0x100u); break; }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    // ---- select phase for token tk (idx_select_impl3's header, then sel_list3 with pass 1 from gh)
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
    if (tid == 0) { selt[0] = ntop + (ntail > 0); selt[1] = 4 * ntop + ntail - 1; if (ntail) selt[2 + ntop] = nvis; }
    if (nvis <= topk) {
        for (int g = tid; g < nvis; g += 1024) selt[2 + g] = g;
    } else {
        const int R = (nvis + 1023) >> 10;
        if (R <= 2) scsel_list<2>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
        else if (R <= 4) scsel_list<4>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
        else if (R <= 8) scsel_list<8>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
        else if (R <= 16) scsel_list<16>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
        else if (R <= 32) scsel_list<32>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
        else scsel_list<64>(sct, nvis, topk, selt, hist, sh, wt, gtb, eqb);
    }
    if (tid == 0 && atomicAdd(cnt + 1, 1u) == B - 1) { cnt[0] = 0; cnt[1] = 0; }
}
#define SCSEL_ARGS const _Float16 * __restrict__ pool, const float * __restrict__ q, const int * __restrict__ posp, float * __restrict__ scores, \
        int lds, int topk, int * __restrict__ sel, int sels, unsigned * __restrict__ gh, unsigned * __restrict__ cnt, unsigned * __restrict__ err
#define SCSEL_PASS pool, q, posp[0], scores, lds, topk, sel, sels, gh, cnt, err
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b1(SCSEL_ARGS) { idx_scsel_impl<1>(SCSEL_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b2(SCSEL_ARGS) { idx_scsel_impl<2>(SCSEL_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b3(SCSEL_ARGS) { idx_scsel_impl<3>(SCSEL_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b4(SCSEL_ARGS) { idx_scsel_impl<4>(SCSEL_PASS); }
extern "C" __global__ void __launch_bounds__(1024) q4v_idx_scsel_b5(SCSEL_ARGS) { idx_scsel_impl<5>(SCSEL_PASS); }
// copy the selected 4-cell groups of both kv heads (f16 tiled layout, k_off / v_off of prefill.hip) to the compact
// scratch caches: group i of the list -> scratch cells 4i..4i+3. grid (max groups, 2 kv heads) x 64
static __device__ __forceinline__ void kv_gather_impl(const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
        long long hsk, long long hsv, const int * __restrict__ sel, _Float16 * __restrict__ ks, _Float16 * __restrict__ vs,
        long long hsks, long long hsvs) {
    const int gi = blockIdx.x, kv = blockIdx.y, t = threadIdx.x;
    if (gi >= sel[0]) return;
    const int g = sel[2 + gi];
    const _Float16 * kh = (const _Float16 *)((const uint8_t *) kc + kv * hsk);
    const _Float16 * vh = (const _Float16 *)((const uint8_t *) vc + kv * hsv);
    _Float16 * ksh = (_Float16 *)((uint8_t *) ks + kv * hsks);
    _Float16 * vsh = (_Float16 *)((uint8_t *) vs + kv * hsvs);
    {
        const int kk = t >> 4, c = t & 15;
        const uint4 * src = (const uint4 *)(kh + q4_k_off(4 * g + kk, 16 * c));
        uint4 * dst = (uint4 *)(ksh + q4_k_off(4 * gi + kk, 16 * c));
        dst[0] = src[0]; dst[1] = src[1];
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int d = t + 64 * e;
        *(uint2 *)(vsh + q4_v_off(4 * gi, d)) = *(const uint2 *)(vh + q4_v_off(4 * g, d));
    }
}
extern "C" __global__ void __launch_bounds__(64) q4_kv_gather(const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
        long long hsk, long long hsv, const int * __restrict__ sel, _Float16 * __restrict__ ks, _Float16 * __restrict__ vs,
        long long hsks, long long hsvs) {
    kv_gather_impl(kc, vc, hsk, hsv, sel, ks, vs, hsks, hsvs);
}
// MTP verify: token t = blockIdx.z: selection sel + sels t, scratch ks + kts t / vs + vts t (bytes). grid (max groups, 2, B) x 64
extern "C" __global__ void __launch_bounds__(64) q4v_kv_gather(const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
        long long hsk, long long hsv, const int * __restrict__ sel, int sels, _Float16 * __restrict__ ks, _Float16 * __restrict__ vs,
        long long hsks, long long hsvs, long long kts, long long vts) {
    const int tk = blockIdx.z;
    kv_gather_impl(kc, vc, hsk, hsv, sel + (long long) tk * sels, (_Float16 *)((uint8_t *) ks + tk * kts),
                   (_Float16 *)((uint8_t *) vs + tk * vts), hsks, hsvs);
}
// MTP verify, one block per 16-cell scratch tile (4 groups of the list): the V rows of a tile are written as whole
// 32-byte pieces (16 cells x f16 of one dim) instead of four 8-byte pieces from four blocks, which with B per-token
// scratch caches (> L2) turned into partial-sector write traffic. Same bytes in every selected cell as q4_kv_gather;
// cells of groups >= sel[0] in the last tile get zeros (past the selection's last key: the attention masks them, as it
// masks the stale cells q4_kv_gather leaves there). grid (ceil((topk + 1) / 4), 2, B) x 256
extern "C" __global__ void __launch_bounds__(256) q4v_kv_gather16(const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc,
        long long hsk, long long hsv, const int * __restrict__ sel, int sels, _Float16 * __restrict__ ks, _Float16 * __restrict__ vs,
        long long hsks, long long hsvs, long long kts, long long vts) {
    const int bi = blockIdx.x, kv = blockIdx.y, tk = blockIdx.z, t = threadIdx.x;
    sel += (long long) tk * sels;
    const int ng = sel[0];
    if (4 * bi >= ng) return;                            // block-uniform
    const _Float16 * kh = (const _Float16 *)((const uint8_t *) kc + kv * hsk);
    const _Float16 * vh = (const _Float16 *)((const uint8_t *) vc + kv * hsv);
    _Float16 * ksh = (_Float16 *)((uint8_t *) ks + tk * kts + kv * hsks);
    _Float16 * vsh = (_Float16 *)((uint8_t *) vs + tk * vts + kv * hsvs);
    // K: 16 cells x 256 dims; thread t: cell 4 q + kk of group q = t >> 6, dims 16 c .. 16 c + 15 (as q4_kv_gather's lane t & 63)
    {
        const int q = t >> 6, kk = (t >> 4) & 3, c = t & 15, gi = 4 * bi + q;
        if (gi < ng) {
            const int g = sel[2 + gi];
            const uint4 * src = (const uint4 *)(kh + q4_k_off(4 * g + kk, 16 * c));
            uint4 * dst = (uint4 *)(ksh + q4_k_off(4 * gi + kk, 16 * c));
            dst[0] = src[0]; dst[1] = src[1];
        }
    }
    // V: thread t = dim d: the 4 groups' 8-byte pieces -> one 32-byte row of the tile
    {
        const int d = t;
        uint2 pc[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gi = 4 * bi + q;
            pc[q] = gi < ng ? *(const uint2 *)(vh + q4_v_off(4 * sel[2 + gi], d)) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) *(uint2 *)(vsh + q4_v_off(16 * bi + 4 * q, d)) = pc[q];
    }
}

// ---------------------------------------------------------------- small helpers
// *dst = *src (token id to host-mapped memory at the end of a decode step; position copies of the layer-major prefill)
extern "C" __global__ void q4_copy_i32(const int * __restrict__ src, int * __restrict__ dst) { if (threadIdx.x == 0) dst[0] = src[0]; }

// ================================================================ batched prefill kernels (phase 3b, Q5)
// Layer-major prefill over a ubatch of T tokens (rows t = 0..T-1 at positions pos0 + t, pos0 = posp[0]). The GEMMs are
// the shared WMMA kernels (f16 activations, f32 outputs); these kernels are the hyper-connection / PLE / QSA glue. Not
// bit-identical to the decode kernels (f16 GEMM activations instead of q8, different summation orders): the prefill
// vs decode tolerance of Qwen3.6 applies.
#define Q4B_LI 384                         // row stride of the down(+inject) GEMM output (260 rows padded to 3 x 128)

// R[t] = 4 copies of token_embd[tok[t]]. grid T x 64
extern "C" __global__ void __launch_bounds__(64) q4b_embed(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        float * __restrict__ R, int nv, unsigned * err) {
    const int g = threadIdx.x, t = blockIdx.x;
    const uint8_t * row = W + (long long) q4_tok(tok[t], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
    float o[32];
    T_IQ4_NL::deq(row + g * T_IQ4_NL::BYTES, 0, o);
    float * Rt = R + (long long) t * HC_D;
#pragma unroll
    for (int s = 0; s < HC; ++s)
#pragma unroll
        for (int i = 0; i < 32; ++i) Rt[s * D_EMBD + g * 32 + i] = o[i];
}

// combine of the pending block output + per-stream RMS of R. grid (T, HC) x 256.
//   mode 1: out = ya[t] (token-mixer output [T][2048]); mode 9: out = sum_k wts[t][k] yd[pos_of[8t + k]] + wts[t][8] ysh[t]
//   (MoE, as rn_b); mode 0: none. R_s += 2 sigmoid(li[t][256 + s] / 4) * out (li = null: weight 1).
//   then sc = 1 / sqrt(mean(R_s^2) + eps) -> scs[t][s]; xn16[t][s][i] = R_s * sc * nw_s (f16, input of the down GEMM;
//   optional).
extern "C" __global__ void __launch_bounds__(256) q4b_hc_pre(float * __restrict__ R, int mode, const float * __restrict__ ya,
        const float * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float * Rs = R + (long long) t * HC_D + s * D_EMBD;
    int po[8]; float wk[9];
    if (mode == 9) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { po[k] = pos_of[t * 8 + k]; wk[k] = wts[t * 9 + k]; }
        wk[8] = wts[t * 9 + 8];
    }
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * Q4B_LI + 256 + s] * (1.f / HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (mode == 1) a += ya[(long long) t * D_EMBD + i] * ws;
        else if (mode == 9) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) o += wk[k] * yd[(long long) po[k] * D_EMBD + i];
            o += wk[8] * ysh[(long long) t * D_EMBD + i];
            a += o * ws;
        }
        v[r] = a;
        ss += a * a;
    }
    if (mode != 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) Rs[tid + 256 * r] = v[r];
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / D_EMBD + eps);
    if (tid == 0) scs[t * HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        xn16[(long long) t * HC_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}
// lo16[t][i] = silu(li[t][i] / 4), i < 256. grid T x 256
extern "C" __global__ void __launch_bounds__(256) q4b_lo(const float * __restrict__ li, _Float16 * __restrict__ lo16) {
    const int t = blockIdx.x, i = threadIdx.x;
    lo16[t * 256 + i] = (_Float16) silu(li[(long long) t * Q4B_LI + i] * (1.f / HC));
}
// mixed[t][d] = (1/4) sum_s R_s[d] sc_s nw_s[d] sigmoid(gate[t][s][d]) -> mf (f32) and m16 (f16). grid (T, 8) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_mix(const float * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const float * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    const int t = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x;
    const float * Rt = R + (long long) t * HC_D;
    const float * gt = gate + (long long) t * HC_D;
    float m = Rt[d] * scs[t * HC] * nw[d] * sigm(gt[d]);
#pragma unroll
    for (int s = 1; s < HC; ++s) m += Rt[s * D_EMBD + d] * scs[t * HC + s] * nw[s * D_EMBD + d] * sigm(gt[s * D_EMBD + d]);
    m *= 1.f / HC;
    mf[(long long) t * D_EMBD + d] = m;
    m16[(long long) t * D_EMBD + d] = (_Float16) m;
}

// ---------------------------------------------------------------- prefill hc mixers, token-major (docs/QWEN4.md 21)
// q4b_hc_pre4w: q4b_hc_pre with the 4 stream workgroups of a token merged into one of 1024 threads (group g = tid / 256 =
// stream s runs q4b_hc_pre's workgroup (t, s) element for element: bit-identical). q4b_hc_pre's grid runs all tokens of
// stream 0, then of stream 1, ...: in mode 9 every stream re-reads the token's 8 routed MoE rows + the shared row from
// DRAM (4 x 72 KB per token); here the 4 groups read them together, so the repeats hit the caches.
// Group-local sum: warp_sum, then the 8 wave sums of the group in wave order (= block_sum<256>). grid T x 1024. Accesses: the index sets of q4b_hc_pre.
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4w(float * __restrict__ R, int mode, const float * __restrict__ ya,
        const float * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    float * Rs = R + (long long) t * HC_D + s * D_EMBD;
    int po[8]; float wk[9];
    if (mode == 9) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { po[k] = pos_of[t * 8 + k]; wk[k] = wts[t * 9 + k]; }
        wk[8] = wts[t * 9 + 8];
    }
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * Q4B_LI + 256 + s] * (1.f / HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (mode == 1) a += ya[(long long) t * D_EMBD + i] * ws;
        else if (mode == 9) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) o += wk[k] * yd[(long long) po[k] * D_EMBD + i];
            o += wk[8] * ysh[(long long) t * D_EMBD + i];
            a += o * ws;
        }
        v[r] = a;
        ss += a * a;
    }
    if (mode != 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) Rs[tid + 256 * r] = v[r];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[8 * s + i];
    const float sc = 1.f / sqrtf(sum / D_EMBD + eps);
    if (tid == 0) scs[t * HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        xn16[(long long) t * HC_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}

// q4b_mix with one workgroup per token (q4b_mix: 8 workgroups of 256 positions, launched token-fastest, so the running
// workgroups each touch 8 separate 1 KB pieces of R / gate); thread tid computes d = tid + 256 j, j < 8, with q4b_mix's
// expression (bit-identical). grid T x 256. Accesses: R / gate [t][0..8192), nw [0..8192), scs [t][0..4), mf / m16
// [t][0..2048).
extern "C" __global__ void __launch_bounds__(256) q4b_mix4(const float * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const float * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    const int t = blockIdx.x;
    const float * Rt = R + (long long) t * HC_D;
    const float * gt = gate + (long long) t * HC_D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 256 + threadIdx.x;
        float m = Rt[d] * scs[t * HC] * nw[d] * sigm(gt[d]);
#pragma unroll
        for (int s = 1; s < HC; ++s) m += Rt[s * D_EMBD + d] * scs[t * HC + s] * nw[s * D_EMBD + d] * sigm(gt[s * D_EMBD + d]);
        m *= 1.f / HC;
        mf[(long long) t * D_EMBD + d] = m;
        m16[(long long) t * D_EMBD + d] = (_Float16) m;
    }
}

// ---------------------------------------------------------------- PLE, batched
// rows [T][16 x 72 B] -> e [T][2048]. grid T x 64
extern "C" __global__ void __launch_bounds__(64) q4b_ple_deq(const uint8_t * __restrict__ rows, float * __restrict__ e) {
    const int g = threadIdx.x, t = blockIdx.x;
    float o[32];
    T_IQ4_NL::deq(rows + (long long) t * 16 * 72 + g * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
    for (int i = 0; i < 32; ++i) e[(long long) t * D_EMBD + g * 32 + i] = o[i];
}
// gate and gated value per (token, stream) as q4_ple_block; kv rows [T][10240] (key 8192 | value 2048):
// xs[t][s][i] = rms(gated) * nc (the conv input), R_s += gated. grid (T, HC) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_ple_a(float * __restrict__ R, const float * __restrict__ kv,
        const float * __restrict__ nk, const float * __restrict__ nq, const float * __restrict__ nc, float * __restrict__ xs, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    float * Rs = R + (long long) t * HC_D + s * D_EMBD;
    const float * kvt = kv + (long long) t * (HC_D + D_EMBD);
    float k[8], q[8];
    float kss = 0.f, qss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        k[r] = kvt[s * D_EMBD + i]; q[r] = Rs[i];
        kss += k[r] * k[r]; qss += q[r] * q[r];
    }
    kss = block_sum<256>(kss, red);
    qss = block_sum<256>(qss, red);
    const float ks = 1.f / sqrtf(kss / D_EMBD + eps), qs = 1.f / sqrtf(qss / D_EMBD + eps);
    float dot = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        dot += (k[r] * ks * nk[i]) * (q[r] * qs * nq[i]);
    }
    dot = block_sum<256>(dot, red);
    const float sc = dot * (1.f / sqrtf((float) D_EMBD));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : sc < 0.f ? -1.f : 0.f;
    const float g = sigm(sg * mag);
    float gv[8];
    float gss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) { gv[r] = kvt[HC_D + tid + 256 * r] * g; gss += gv[r] * gv[r]; }
    gss = block_sum<256>(gss, red);
    const float gs = 1.f / sqrtf(gss / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        xs[(long long) t * HC_D + i] = gv[r] * gs * nc[i];
        Rs[tid + 256 * r] += gv[r];
    }
}
// conv (kernel 4, dilation 3) over the batch: x(p) = xs[p - pos0] inside the batch, else the ring slot p & 15;
// R += silu(w0 x(p-9) + w1 x(p-6) + w2 x(p-3) + w3 x(p)). grid (T, 32) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_ple_conv(float * __restrict__ R, const float * __restrict__ xs,
        const float * __restrict__ ring, const __half * __restrict__ cw, const int * __restrict__ posp) {
    const int t = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = posp[0];
    const __half * w = cw + 4 * i;
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 9 + 3 * d;
        const float x = tt >= 0 ? xs[(long long) tt * HC_D + i] : ring[(long long)((pos0 + tt) & 15) * HC_D + i];
        acc += __half2float(w[d]) * x;
    }
    R[(long long) t * HC_D + i] += silu(acc);
}
// the last min(T, 16) conv inputs of the batch into the ring (after q4b_ple_conv). grid 32 x 256
extern "C" __global__ void __launch_bounds__(256) q4b_ple_ring(const float * __restrict__ xs, float * __restrict__ ring,
        const int * __restrict__ posp, int T) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int pos0 = posp[0];
    for (int d = 1; d <= 16 && d <= T; ++d) ring[(long long)((pos0 + T - d) & 15) * HC_D + i] = xs[(long long)(T - d) * HC_D + i];
}

// ---------------------------------------------------------------- GDN output, batched (sigmoid gate)
// y = o / rms(o) * normw * sigmoid(z) -> f16 [T][4096], one wave per (token, v head). grid ceil(T*32/8) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_gdn_out(const float * __restrict__ o, const float * __restrict__ qkvz, int ld,
        const float * __restrict__ normw, _Float16 * __restrict__ out, float eps, int T) {
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= T * 32) return;
    const int t = u >> 5, h = u & 31;
    const float4 ov = *(const float4 *)(o + (long long) u * 128 + lane * 4);
    const float ss = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float r = 1.f / sqrtf(ss / 128 + eps);
    const float4 z = *(const float4 *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4);
    const float4 nw = *(const float4 *)(normw + lane * 4);
    _Float16 * dst = out + (long long) t * 4096 + h * 128 + lane * 4;
    dst[0] = (_Float16)(ov.x * r * nw.x * sigm(z.x)); dst[1] = (_Float16)(ov.y * r * nw.y * sigm(z.y));
    dst[2] = (_Float16)(ov.z * r * nw.z * sigm(z.z)); dst[3] = (_Float16)(ov.w * r * nw.w * sigm(z.w));
}

// ---------------------------------------------------------------- QSA, batched
// roped indexer query qout[t][512] of token t, plus trailing raw indexer keys (final incomplete pool pos >= (end & ~3))
// into the 8-slot raw ring. Must run AFTER q4b_idx_pool so prior tail slots (< pos0) are read before overwrite. grid T x 512
extern "C" __global__ void __launch_bounds__(512) q4b_idx_raw(const float * __restrict__ proj, int ld, const float * __restrict__ qn,
        _Float16 * __restrict__ raw, const int * __restrict__ posp, float * __restrict__ qout, float eps, float theta_scale, int n_rot) {
    __shared__ float red[IDX_H][4];
    __shared__ float sx[IDX_H][IDX_D];
    const int t = blockIdx.x, tid = threadIdx.x, h = tid >> 7, d = tid & 127;
    const int pos0 = posp[0], pos = pos0 + t, tail0 = (pos0 + (int) gridDim.x) & ~3;
    const float * pr = proj + (long long) t * ld;
    if (h == 0 && pos >= tail0) raw[(long long)(pos & IDXR_MASK) * IDX_D + d] = (_Float16) pr[d];
    const float x = pr[IDX_D + tid];
    const float ss = group128_sum(x * x, red[h]);
    const float y = x / sqrtf(ss / IDX_D + eps) * qn[d];
    qout[(long long) t * 512 + tid] = idx_rope(y, sx[h], d, pos, theta_scale, n_rot);
}
// pooled keys of the pools completed by the batch (token t with (pos0 + t) % 4 == 3), as q4_idx_prep: cells >= pos0 come
// directly from proj (as _Float16, bit-identical), cells < pos0 from the 8-slot raw ring. Must run BEFORE q4b_idx_raw. grid T x 128
extern "C" __global__ void __launch_bounds__(128) q4b_idx_pool(const float * __restrict__ proj, int ld, const float * __restrict__ kn,
        const _Float16 * __restrict__ raw, _Float16 * __restrict__ pool, const int * __restrict__ posp, float eps, float theta_scale, int n_rot) {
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
    const float pr = idx_rope(py, sx, d, pos - 3, theta_scale, n_rot);
    pool[(long long)(pos >> 2) * IDX_D + d] = (_Float16) pr;
}
// scores[t][j] = sum_h relu(q[t0 + t]_h . pool_j) / sqrt(128) for j < npool (tile: 64 pools x 16 tokens).
// grid (ceil(npool / 64), ceil(nt / 16)) x 256; q rows from token t0
extern "C" __global__ void __launch_bounds__(256) q4b_idx_score(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    __shared__ _Float16 ks[64][IDX_D + 8];
    __shared__ float qs[16][512 + 4];
    const int tid = threadIdx.x, j0 = blockIdx.x * 64, tb = blockIdx.y * 16;
    for (int e = tid; e < 64 * IDX_D; e += 256) {
        const int j = e / IDX_D, d = e % IDX_D;
        ks[j][d] = j0 + j < npool ? pool[(long long)(j0 + j) * IDX_D + d] : (_Float16) 0.f;
    }
    for (int e = tid; e < 16 * 512; e += 256) {
        const int tt = e / 512, d = e % 512;
        qs[tt][d] = tb + tt < nt ? q[(long long)(t0 + tb + tt) * 512 + d] : 0.f;
    }
    __syncthreads();
    const int j = tid & 63, tq = tid >> 6;   // 4 tokens per thread: tq, tq + 4, tq + 8, tq + 12
    const float w = 1.f / sqrtf((float) IDX_D);
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int hh = 0; hh < IDX_H; ++hh) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < IDX_D; ++d) {
            const float k = (float) ks[j][d];
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] += qs[tq + 4 * r][hh * IDX_D + d] * k;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) sc[r] += fmaxf(a[r], 0.f) * w;
    }
    if (j0 + j >= npool) return;
#pragma unroll
    for (int r = 0; r < 4; ++r) if (tb + tq + 4 * r < nt) scores[(long long)(tb + tq + 4 * r) * lds + j0 + j] = sc[r];
}
// Same scores as q4b_idx_score, bit for bit (same sequential-d f32 FMA chain per output, same head order), with a larger
// register tile: tile 96 pools x 32 tokens, 256 threads = 32 pool lanes x 8 token rows, each thread 3 pools x 4 tokens (12
// accumulators), the query staged one head at a time (LDS 41 KB). 2.4x faster than q4b_idx_score on gfx1100 (isolated
// kernel, npool 8192 / 32768, 2048 tokens). Bounds: ks rows j < 96 (j0 + j < npool else 0), qs rows tt < 32 (tb + tt < nt else 0),
// stores only for pool < npool and token < nt. grid (ceil(npool / 96), ceil(nt / 32)) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_idx_score3(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    constexpr int NP = 3, NT = 4, TP = 32 * NP, TT = 8 * NT;
    __shared__ _Float16 ks[TP][IDX_D + 2];
    __shared__ float qs[TT][IDX_D];
    const int tid = threadIdx.x, j0 = blockIdx.x * TP, tb = blockIdx.y * TT;
    for (int e = tid; e < TP * IDX_D; e += 256) {
        const int j = e / IDX_D, d = e % IDX_D;
        ks[j][d] = j0 + j < npool ? pool[(long long)(j0 + j) * IDX_D + d] : (_Float16) 0.f;
    }
    const int j2 = tid & 31, tq = tid >> 5;
    const float w = 1.f / sqrtf((float) IDX_D);
    float sc[NP][NT] = {};
    for (int hh = 0; hh < IDX_H; ++hh) {
        __syncthreads();
        for (int e = tid; e < TT * IDX_D; e += 256) {
            const int tt = e / IDX_D, d = e % IDX_D;
            qs[tt][d] = tb + tt < nt ? q[(long long)(t0 + tb + tt) * 512 + hh * IDX_D + d] : 0.f;
        }
        __syncthreads();
        float a[NP][NT] = {};
#pragma unroll 4
        for (int d = 0; d < IDX_D; ++d) {
            float k[NP];
#pragma unroll
            for (int p = 0; p < NP; ++p) k[p] = (float) ks[j2 + 32 * p][d];
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                const float qv = qs[tq + 8 * r][d];
#pragma unroll
                for (int p = 0; p < NP; ++p) a[p][r] += qv * k[p];
            }
        }
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
            for (int r = 0; r < NT; ++r) sc[p][r] += fmaxf(a[p][r], 0.f) * w;
    }
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (j0 + j2 + 32 * p >= npool) continue;
#pragma unroll
        for (int r = 0; r < NT; ++r)
            if (tb + tq + 8 * r < nt) scores[(long long)(tb + tq + 8 * r) * lds + j0 + j2 + 32 * p] = sc[p][r];
    }
}
// q4b_idx_score3 with vectorised LDS reads: the same tile and the same sequential-d f32 FMA chain per output (bit for bit), but 4
// consecutive d of a pool (one 8-byte read) and of a token row (one 16-byte read) per LDS instruction instead of one 2- or 4-byte read
// per value. ks rows are padded to IDX_D + 4 halves (8-byte aligned)
extern "C" __global__ void __launch_bounds__(256) q4b_idx_score4(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    constexpr int NP = 3, NT = 4, TP = 32 * NP, TT = 8 * NT;
    __shared__ __attribute__((aligned(16))) _Float16 ks[TP][IDX_D + 4];
    __shared__ __attribute__((aligned(16))) float qs[TT][IDX_D];
    const int tid = threadIdx.x, j0 = blockIdx.x * TP, tb = blockIdx.y * TT;
    for (int e = tid; e < TP * IDX_D; e += 256) {
        const int j = e / IDX_D, d = e % IDX_D;
        ks[j][d] = j0 + j < npool ? pool[(long long)(j0 + j) * IDX_D + d] : (_Float16) 0.f;
    }
    const int j2 = tid & 31, tq = tid >> 5;
    const float w = 1.f / sqrtf((float) IDX_D);
    float sc[NP][NT] = {};
    // the query of the next head is read from global memory into registers while the current head is computed
    constexpr int NQ = TT * IDX_D / 256;
    float qn[NQ];
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
        const int e = tid + 256 * i, tt = e / IDX_D, d = e % IDX_D;
        qn[i] = tb + tt < nt ? q[(long long)(t0 + tb + tt) * 512 + d] : 0.f;
    }
    for (int hh = 0; hh < IDX_H; ++hh) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NQ; ++i) qs[(tid + 256 * i) / IDX_D][(tid + 256 * i) % IDX_D] = qn[i];
        __syncthreads();
        if (hh + 1 < IDX_H) {
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const int e = tid + 256 * i, tt = e / IDX_D, d = e % IDX_D;
                qn[i] = tb + tt < nt ? q[(long long)(t0 + tb + tt) * 512 + (hh + 1) * IDX_D + d] : 0.f;
            }
        }
        float a[NP][NT] = {};
#pragma unroll 2
        for (int d = 0; d < IDX_D; d += 4) {
            float k[NP][4];
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const uint2 kv = *(const uint2 *) &ks[j2 + 32 * p][d];
                const _Float16 * kh = (const _Float16 *) &kv;
#pragma unroll
                for (int e = 0; e < 4; ++e) k[p][e] = (float) kh[e];
            }
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                const float4 qv = *(const float4 *) &qs[tq + 8 * r][d];
#pragma unroll
                for (int e = 0; e < 4; ++e)
#pragma unroll
                    for (int p = 0; p < NP; ++p) a[p][r] += (&qv.x)[e] * k[p][e];
            }
        }
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
            for (int r = 0; r < NT; ++r) sc[p][r] += fmaxf(a[p][r], 0.f) * w;
    }
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (j0 + j2 + 32 * p >= npool) continue;
#pragma unroll
        for (int r = 0; r < NT; ++r)
            if (tb + tq + 8 * r < nt) scores[(long long)(tb + tq + 8 * r) * lds + j0 + j2 + 32 * p] = sc[p][r];
    }
}
// per-token top-k pool selection as q4_idx_select, written as a bitmask over the pools: mask[t][w] bit b = pool 32w + b
// selected (n_vis <= topk: all). grid nt x 1024; token t of the call = batch row t0 + t at position pos0 + t0 + t
extern "C" __global__ void __launch_bounds__(1024) q4b_idx_select(const float * __restrict__ scores, int lds,
        const int * __restrict__ posp, int t0, int topk, unsigned * __restrict__ mask, int nw) {
    __shared__ unsigned hist[256];
    __shared__ unsigned sh[2];
    __shared__ int wt[32];
    __shared__ unsigned gtb[Q4_SEL_W], eqb[Q4_SEL_W];
    const int t = threadIdx.x, tk = blockIdx.x;
    const int pos = posp[0] + t0 + tk, nvis = (pos + 1) >> 2;
    unsigned * mrow = mask + (long long)(t0 + tk) * nw;
    if (nvis <= topk) {
        for (int w = t; w < nw; w += 1024) mrow[w] = 0xffffffffu;
        return;
    }
    const float * srow = scores + (long long) tk * lds;
    const int R = (nvis + 1023) >> 10;
    if (R <= 2) sel_bits<2>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    else if (R <= 4) sel_bits<4>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    else if (R <= 8) sel_bits<8>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    else if (R <= 16) sel_bits<16>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    else if (R <= 32) sel_bits<32>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    else sel_bits<64>(srow, nvis, topk, hist, sh, wt, gtb, eqb);
    // words past the visible pools: 0 (the earlier version zeroed its LDS bitmap over all nw words)
    const int nwv = (nvis + 31) >> 5;
    for (int w = t; w < nw; w += 1024) mrow[w] = w < nwv ? gtb[w] : 0u;
}

// prefill over per-token selection lists (XTX_Q4_PFSEL): the list rows of the decode / verify select (q4_idx_select3: sel[0] = compact key
// groups, sel[1] = compact position, sel[2..] = pool ids, the incomplete tail pool last) for the nt tokens t0.. of a sub-batch; score row tk
extern "C" __global__ void __launch_bounds__(1024) q4b_idx_sel_list(const float * __restrict__ scores, int lds, const int * __restrict__ posp,
        int t0, int topk, int * __restrict__ sel, int sels) {
    const int tk = blockIdx.x;
    idx_select_impl3(scores + (long long) tk * lds, posp[0] + t0 + tk, topk, sel + (long long) tk * sels);
}

// ================================================================ MTP verify / draft kernels (phase 3b, Q6)
// Verify runs B <= 5 tokens through the trunk with kernels whose per-token arithmetic is that of the batch-1 decode
// kernels above (same impl functions / same operation order), so every verify row is bit-identical to a decode step.
// Token t of a launch: blockIdx.y (grid.y = B); per-token operands at fixed strides.
//
// posv[t] = pos[0] + t for t <= B (per-token positions of a verify batch / of an ingest; posv[1..=B] = the positions of
// the tokens sampled from verify rows 0..B-1, the RNG positions of the sampled serving path). B <= 15 (posv: 16 ints)
extern "C" __global__ void q4_posv(const int * __restrict__ pos, int * __restrict__ posv, int B) {
    if (threadIdx.x <= B && threadIdx.x < 16) posv[threadIdx.x] = pos[0] + threadIdx.x;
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
// OPT-08: q4_argmax_rows over G workgroups per row (grid G x B, 256 threads): per-workgroup partial (value, index) in part (B x G floats,
// then B x G ints), the last workgroup of a row (ticket cnt[r], reset by it) reduces the G partials. The same result as
// q4_argmax_rows: the maximum, ties to the lower index (the combine rule is order-free), and the no-maximum sentinel 0x7fffffff
// for an all-NaN / all -inf row.
extern "C" __global__ void __launch_bounds__(256) q4_argmax_rows_mb(const float * __restrict__ x, int n, int * __restrict__ out,
        float * part, unsigned * cnt) {
    __shared__ float bv[8];
    __shared__ int bi[8];
    __shared__ bool last;
    const int r = blockIdx.y, G = gridDim.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float * xr = x + (long long) r * n;
    float v = -INFINITY; int idx = 0x7fffffff;
    for (int i = blockIdx.x * 256 + t; i < n; i += G * 256) { const float a = xr[i]; if (a > v) { v = a; idx = i; } }
    auto red = [&](float & v, int & idx) {
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, 32); const int oi = __shfl_xor(idx, o, 32);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { bv[w] = v; bi[w] = idx; }
        __syncthreads();
        if (t < 32) {
            v = t < 8 ? bv[t] : -INFINITY; idx = t < 8 ? bi[t] : 0x7fffffff;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(v, o, 32); const int oi = __shfl_xor(idx, o, 32);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
        }
    };
    red(v, idx);
    float * pv = part + r * G;
    int * pi = (int *) (part + gridDim.y * G) + r * G;
    if (t == 0) {
        pv[blockIdx.x] = v; pi[blockIdx.x] = idx;
        __threadfence();
        last = atomicAdd(cnt + r, 1u) == (unsigned) (G - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    v = t < G ? ld_dev(pv + t) : -INFINITY;
    idx = t < G ? ld_dev(pi + t) : 0x7fffffff;
    __syncthreads();
    red(v, idx);
    if (t == 0) { out[r] = idx; cnt[r] = 0; }
}
// end of a Qwen4 round (grid 1 x 256): pend = th[n] (trunk residual rows of the verify, 8192 floats each), vt[0] = st[n],
// pos += n + 1, dpos = pos, par ^= 1; hvt (host-mapped, optional) = the round result for the host
extern "C" __global__ void __launch_bounds__(256) q4_spec_finish(const float * __restrict__ th, float * __restrict__ pend,
        int * __restrict__ vt, const int * __restrict__ st, const int * __restrict__ nacc, int * __restrict__ pos,
        int * __restrict__ dpos, int * __restrict__ par) {
    const int n = nacc[0];
    for (int i = threadIdx.x; i < HC_D; i += 256) pend[i] = th[(long long) n * HC_D + i];
    __syncthreads();
    if (threadIdx.x == 0) {
        vt[0] = st[n];
        pos[0] += n + 1;
        dpos[0] = pos[0];
        par[0] ^= 1;
    }
}
// q4_spec_finish + the copy of the round result res[0..nres) to host-mapped hres (the q4_copy_n launch after it; W8, XTX_Q4_COPYFOLD)
extern "C" __global__ void __launch_bounds__(256) q4_spec_finish_h(const float * __restrict__ th, float * __restrict__ pend,
        int * __restrict__ vt, const int * __restrict__ st, const int * __restrict__ nacc, int * __restrict__ pos,
        int * __restrict__ dpos, int * __restrict__ par, const int * __restrict__ res, int * __restrict__ hres, int nres) {
    const int n = nacc[0];
    for (int i = threadIdx.x; i < HC_D; i += 256) pend[i] = th[(long long) n * HC_D + i];
    if ((int) threadIdx.x < nres) hres[threadIdx.x] = res[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) {
        vt[0] = st[n];
        pos[0] += n + 1;
        dpos[0] = pos[0];
        par[0] ^= 1;
    }
}
// argmax_mb (kernels/model.hip, the same reduction) + the copy of the token to host-mapped htok (the q4_copy_i32 launch after the
// decode step's argmax; W8, XTX_Q4_COPYFOLD). map: as argmax_mb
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
// start of speculative decoding (W6, XTX_Q4_HOST_FAST): vt[0] = tok, dpos = pos, par = 0, stats[0..4) = 0 on the stream (the host path
// synchronised the device twice and made 4 synchronous copies + 2 memsets). grid 1 x 32
extern "C" __global__ void q4_spec_start(const int * __restrict__ tok, const int * __restrict__ pos, int * __restrict__ vt, int * __restrict__ dpos,
        int * __restrict__ par, int * __restrict__ stats) {
    if (threadIdx.x == 0) { vt[0] = tok[0]; dpos[0] = pos[0]; par[0] = 0; }
    if (threadIdx.x < 4) stats[threadIdx.x] = 0;
}
// MTP input of nt tokens (draft: nt = 1; ingest: nt = B): token tok[t], hidden h_t = hrow(t) (8192: t = 0 -> h0, else
// hrows + (t - 1) * 8192). e = rms(embd(tok)) * enorm (2048), hn = rms(h) * hnorm over the whole 8192 (llama.cpp #33778:
// one RMS over hc * n_embd), per stream s the eh_proj input row [e | hn_s] (4096) -> q8 (xq / xd, row 4t + s).
// grid (nt, 2 * HC) x 256: workgroup (t, 2s + half) writes half 0 (e) or 1 (hn_s) of row 4t + s. Every workgroup
// computes its sum of squares with the same per-thread partials and reduction as the former one-workgroup-per-token
// kernel, so the values are bit-identical; 8 workgroups per token instead of one (~29 -> a few us per draft step)
extern "C" __global__ void __launch_bounds__(256) q4_mtp_in(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        const float * __restrict__ h0, const float * __restrict__ hrows, const float * __restrict__ enorm, const float * __restrict__ hnorm,
        float eps, int8_t * __restrict__ xq, float * __restrict__ xd, int nv, unsigned * err) {
    __shared__ float red[32];
    __shared__ float e[D_EMBD];
    const int t = blockIdx.x, tid = threadIdx.x, s = blockIdx.y >> 1, half = blockIdx.y & 1;
    const long long base = ((long long) t * HC + s) * 2 * D_EMBD + half * D_EMBD;
    if (half == 0) {
        const uint8_t * row = W + (long long) q4_tok(tok[t], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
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
        for (int i = tid; i < D_EMBD; i += 256) wave_quant(e[i] * es * enorm[i], xq, xd, (int)(base + i));
    } else {
        const float * hr = t == 0 ? h0 : hrows + (long long)(t - 1) * HC_D;
        float hss = 0.f;
        for (int i = tid; i < HC_D; i += 256) hss += hr[i] * hr[i];
        hss = block_sum<256>(hss, red);
        const float hs = 1.f / sqrtf(hss / HC_D + eps);
        for (int i = tid; i < D_EMBD; i += 256) wave_quant(hr[s * D_EMBD + i] * hs * hnorm[s * D_EMBD + i], xq, xd, (int)(base + i));
    }
}
// batched prefill form: f16 rows [T][4][4096] for the eh_proj GEMM; h of token t = R row t - 1 of the batch (t = 0: h0)
extern "C" __global__ void __launch_bounds__(256) q4b_mtp_in(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        const float * __restrict__ h0, const float * __restrict__ R, const float * __restrict__ enorm, const float * __restrict__ hnorm,
        float eps, _Float16 * __restrict__ x16, int nv, unsigned * err) {
    __shared__ float red[32];
    __shared__ float e[D_EMBD];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float * hr = t == 0 ? h0 : R + (long long)(t - 1) * HC_D;
    const uint8_t * row = W + (long long) q4_tok(tok[t], nv, err) * (D_EMBD / 32) * T_IQ4_NL::BYTES;
    if (tid < 64) {
        float o[32];
        T_IQ4_NL::deq(row + tid * T_IQ4_NL::BYTES, 0, o);
#pragma unroll
        for (int i = 0; i < 32; ++i) e[tid * 32 + i] = o[i];
    }
    __syncthreads();
    float ess = 0.f, hss = 0.f;
    for (int i = tid; i < D_EMBD; i += 256) ess += e[i] * e[i];
    for (int i = tid; i < HC_D; i += 256) hss += hr[i] * hr[i];
    ess = block_sum<256>(ess, red);
    hss = block_sum<256>(hss, red);
    const float es = 1.f / sqrtf(ess / D_EMBD + eps), hs = 1.f / sqrtf(hss / HC_D + eps);
    for (int s = 0; s < HC; ++s) {
        _Float16 * dst = x16 + ((long long) t * HC + s) * 2 * D_EMBD;
        for (int i = tid; i < 2 * D_EMBD; i += 256)
            dst[i] = (_Float16)(i < D_EMBD ? e[i] * es * enorm[i] : hr[s * D_EMBD + i - D_EMBD] * hs * hnorm[s * D_EMBD + i - D_EMBD]);
    }
}
// copy n ints (device -> host-mapped round result / vt)
extern "C" __global__ void q4_copy_n(const int * __restrict__ src, int * __restrict__ dst, int n) {
    if ((int) threadIdx.x < n) dst[threadIdx.x] = src[threadIdx.x];
}
// ssm_beta_alpha GEMV of B tokens with the lane mapping / order of gdn_bw_q4_ab (bit-identical to the decode step):
// row r of token t -> ab[64 t + r]; x of token t at xq + 2048 t, xd + 64 t. grid (64, B) x 32
extern "C" __global__ void __launch_bounds__(32) q4v_ab(const uint8_t * __restrict__ Wab, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ ab) {
    const int lane = threadIdx.x, row = blockIdx.x, tk = blockIdx.y;
    xq += (long long) tk * D_EMBD; xd += tk * (D_EMBD / 32);
    const uint8_t * wr = Wab + (long long) row * (D_EMBD / 32) * T_Q8_0::BYTES;
    float acc = 0.f;
    acc += dot<T_Q8_0>(wr + lane * T_Q8_0::BYTES, 0, xq + lane * 32, xd + lane, nullptr);
    acc += dot<T_Q8_0>(wr + (lane + 32) * T_Q8_0::BYTES, 0, xq + (lane + 32) * 32, xd + lane + 32, nullptr);
    acc += xshf<16>(acc); acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);
    if (lane == 0) ab[tk * 64 + row] = acc;
}

// ================================================================ prefill non-GEMM kernels, pass 2026-12-14 (XTX_Q4_HCDEFER,
// XTX_Q4_HCPRE_LDS, XTX_Q4_MIX4V, XTX_Q4_IDXS5, XTX_Q4_GDNPRE8; all bit-identical to the kernels they replace, checked by `xtx pfx-test`)
//
// Deferred token-mixer residual add (XTX_Q4_HCDEFER). The FFN mixer's hc_pre (mode 1) computes R1 = R + ya * ws1 per
// stream, writes R1 (67 MB per ubatch of 2048) and the next hc_pre (mode 9) reads it again. Here the mode-1 hc_pre keeps
// everything but the R store (q4b_hc_pre1n); the FFN mixer's mix (q4b_mix4v with ya1) and the next mode-9 hc_pre
// (q4b_hc_pre4d / q4b_hc_pre4o with ya1) rebuild R1 in registers with the same expression `a = R; a += ya * ws1` (same FMA,
// same rounding), so every value is the same bit for bit. Net DRAM traffic per layer: -67 MB (R store) + 2 x 17 MB (ya
// re-read) = -34 MB. ws1 = 2 sigm(li1[t][256 + s] / 4) as in q4b_hc_pre (li1 = the attention mixer's li of the layer).
static __device__ __forceinline__ float q4b_hc_ws(const float * __restrict__ li, int t, int s) {
    return li ? 2.f * sigm(li[(long long) t * Q4B_LI + 256 + s] * (1.f / HC)) : 1.f;
}
// q4b_hc_pre for mode 1 (or 0) without the R store (the rest is q4b_hc_pre's code, the same per-element values, scs and xn16).
// grid (T, HC) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_hc_pre1n(const float * __restrict__ R, int mode, const float * __restrict__ ya,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    const float * Rs = R + (long long) t * HC_D + s * D_EMBD;
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * Q4B_LI + 256 + s] * (1.f / HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (mode == 1) a += ya[(long long) t * D_EMBD + i] * ws;
        v[r] = a;
        ss += a * a;
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / D_EMBD + eps);
    if (tid == 0) scs[t * HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        xn16[(long long) t * HC_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}
// Mode-9 hc_pre (MoE output), token-major, 1024 threads (group g = tid / 256 = stream s, as q4b_hc_pre4w), with an optional
// pending mode-1 add (ya1 != null: a = R; a += ya1 * ws1 first, then q4b_hc_pre's mode-9 step; R stores the result).
// OLDS = false: every group forms o itself (q4b_hc_pre4w's loads: 4 x 9 rows per token through the caches).
// OLDS = true (XTX_Q4_HCPRE_LDS, roadmap NEW-4): the 1024 threads form the token's o[2048] once (2 consecutive elements per
// thread, 8-byte loads; the same expression per element: o = 0; o += wk[k] * yd[..] for k = 0..7; o += wk[8] * ysh[..]) into
// LDS, and ya1 too; the groups then read o / ya1 from LDS. Per element and per group the arithmetic, the element-to-thread map
// (i = tid + 256 r) and the sum of squares order (warp_sum, the 8 wave sums of the group in wave order) are q4b_hc_pre4w's.
// grid T x 1024
template <bool OLDS>
static __device__ __forceinline__ void hc_pre9_impl(float * __restrict__ R, const float * __restrict__ yd, const int * __restrict__ pos_of,
        const float * __restrict__ wts, const float * __restrict__ ysh, const float * __restrict__ li, const float * __restrict__ nw,
        float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps, const float * __restrict__ ya1, const float * __restrict__ li1) {
    __shared__ float red[32];
    __shared__ __attribute__((aligned(16))) float so[OLDS ? D_EMBD : 1];
    __shared__ __attribute__((aligned(16))) float sy[OLDS ? D_EMBD : 1];
    const int t = blockIdx.x, s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    float * Rs = R + (long long) t * HC_D + s * D_EMBD;
    int po[8]; float wk[9];
#pragma unroll
    for (int k = 0; k < 8; ++k) { po[k] = pos_of[t * 8 + k]; wk[k] = wts[t * 9 + k]; }
    wk[8] = wts[t * 9 + 8];
    if constexpr (OLDS) {
        const int i2 = 2 * threadIdx.x;
        float2 o2 = make_float2(0.f, 0.f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 y = *(const float2 *)(yd + (long long) po[k] * D_EMBD + i2);
            o2.x += wk[k] * y.x;
            o2.y += wk[k] * y.y;
        }
        const float2 yh = *(const float2 *)(ysh + (long long) t * D_EMBD + i2);
        o2.x += wk[8] * yh.x;
        o2.y += wk[8] * yh.y;
        *(float2 *) &so[i2] = o2;
        if (ya1) *(float2 *) &sy[i2] = *(const float2 *)(ya1 + (long long) t * D_EMBD + i2);
        __syncthreads();
    }
    const float ws = q4b_hc_ws(li, t, s);
    const float ws1 = q4b_hc_ws(li1, t, s);
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (ya1) {
            if constexpr (OLDS) a += sy[i] * ws1;
            else a += ya1[(long long) t * D_EMBD + i] * ws1;
        }
        float o;
        if constexpr (OLDS) o = so[i];
        else {
            o = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) o += wk[k] * yd[(long long) po[k] * D_EMBD + i];
            o += wk[8] * ysh[(long long) t * D_EMBD + i];
        }
        a += o * ws;
        v[r] = a;
        ss += a * a;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) Rs[tid + 256 * r] = v[r];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += red[8 * s + i];
    const float sc = 1.f / sqrtf(sum / D_EMBD + eps);
    if (tid == 0) scs[t * HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * D_EMBD + tid + 256 * r;
        xn16[(long long) t * HC_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4d(float * __restrict__ R, const float * __restrict__ yd,
        const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh, const float * __restrict__ li,
        const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps, const float * __restrict__ ya1,
        const float * __restrict__ li1) {
    hc_pre9_impl<false>(R, yd, pos_of, wts, ysh, li, nw, scs, xn16, eps, ya1, li1);
}
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4o(float * __restrict__ R, const float * __restrict__ yd,
        const int * __restrict__ pos_of, const float * __restrict__ wts, const float * __restrict__ ysh, const float * __restrict__ li,
        const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps, const float * __restrict__ ya1,
        const float * __restrict__ li1) {
    hc_pre9_impl<true>(R, yd, pos_of, wts, ysh, li, nw, scs, xn16, eps, ya1, li1);
}
// q4b_mix4 with 16-byte loads / stores (XTX_Q4_MIX4V): thread tid computes d = 4 tid + 1024 j + e (j < 2, e < 4) with q4b_mix's
// expression per element (every output is independent: bit-identical for any element-to-thread map), and the optional
// pending mode-1 add (ya1 != null: r = R; r += ya1 * ws1 per stream, the expression of q4b_hc_pre; XTX_Q4_HCDEFER).
// grid T x 256. Accesses: R / gate [t][0..8192), nw [0..8192), ya1 [t][0..2048), mf / m16 [t][0..2048).
extern "C" __global__ void __launch_bounds__(256) q4b_mix4v(const float * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const float * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16,
        const float * __restrict__ ya1, const float * __restrict__ li1) {
    const int t = blockIdx.x;
    const float * Rt = R + (long long) t * HC_D;
    const float * gt = gate + (long long) t * HC_D;
    float sc[HC], ws1[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) { sc[s] = scs[t * HC + s]; ws1[s] = q4b_hc_ws(li1, t, s); }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int d = 1024 * j + 4 * threadIdx.x;
        float4 r[HC], g[HC], w[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            r[s] = *(const float4 *)(Rt + s * D_EMBD + d);
            g[s] = *(const float4 *)(gt + s * D_EMBD + d);
            w[s] = *(const float4 *)(nw + s * D_EMBD + d);
        }
        if (ya1) {
            const float4 y = *(const float4 *)(ya1 + (long long) t * D_EMBD + d);
#pragma unroll
            for (int s = 0; s < HC; ++s) {
#pragma unroll
                for (int e = 0; e < 4; ++e) { float a = (&r[s].x)[e]; a += (&y.x)[e] * ws1[s]; (&r[s].x)[e] = a; }
            }
        }
        float4 mo;
        _Float16 mh[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float m = (&r[0].x)[e] * sc[0] * (&w[0].x)[e] * sigm((&g[0].x)[e]);
#pragma unroll
            for (int s = 1; s < HC; ++s) m += (&r[s].x)[e] * sc[s] * (&w[s].x)[e] * sigm((&g[s].x)[e]);
            m *= 1.f / HC;
            (&mo.x)[e] = m;
            mh[e] = (_Float16) m;
        }
        *(float4 *)(mf + (long long) t * D_EMBD + d) = mo;
        *(uint2 *)(m16 + (long long) t * D_EMBD + d) = *(const uint2 *) mh;
    }
}

// q4b_idx_score4 with the query in scalar registers (XTX_Q4_IDXS5). In q4b_idx_score4 the 32 lanes of a wave hold 32 pools and
// share the same 4 token rows (wave tq = tid / 32), so every query value is wave-uniform; score4 broadcasts it from LDS
// (8 x 16-byte LDS reads per 8 d next to 3 pool reads: LDS return bandwidth ~1.8 B per FMA, near the 128 B / clk of a CU).
// Here the query rows are read with scalar loads (uniform addresses: s_load) and enter the FMAs as SGPR operands; LDS holds
// only the pool tile (25 KB instead of 41 KB: more workgroups per WGP), staged with 16-byte global loads. Same tile (96 pools x
// 32 tokens), same per-output chain (sequential d f32 FMA per head, head order, relu * w): bit-identical to score3 / score4.
// Token rows past nt read row nt - 1 (inside the buffer; their scores are not stored, score4 used zeros there).
extern "C" __global__ void __launch_bounds__(256) q4b_idx_score5(const _Float16 * __restrict__ pool, const float * __restrict__ q,
        int t0, int nt, int npool, int lds, float * __restrict__ scores) {
    constexpr int NP = 3, NT = 4, TP = 32 * NP, TT = 8 * NT;
    __shared__ __attribute__((aligned(16))) _Float16 ks[TP][IDX_D + 4];
    const int tid = threadIdx.x, j0 = blockIdx.x * TP, tb = blockIdx.y * TT;
    for (int e = tid; e < TP * (IDX_D / 8); e += 256) {
        const int j = e / (IDX_D / 8), c = e % (IDX_D / 8);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (j0 + j < npool) v = *(const uint4 *)(pool + (long long)(j0 + j) * IDX_D + 8 * c);
        *(uint2 *) &ks[j][8 * c] = make_uint2(v.x, v.y);
        *(uint2 *) &ks[j][8 * c + 4] = make_uint2(v.z, v.w);
    }
    const int j2 = tid & 31;
    const int tq = __builtin_amdgcn_readfirstlane(tid >> 5);
    const float * qr[NT];
#pragma unroll
    for (int r = 0; r < NT; ++r) qr[r] = q + (long long)(t0 + min(tb + tq + 8 * r, nt - 1)) * 512;
    const float w = 1.f / sqrtf((float) IDX_D);
    float sc[NP][NT] = {};
    __syncthreads();
    // software pipeline over (head, 4 d): the pool values (LDS) and the query values (SMEM) of step i + 1 are issued before the
    // FMAs of step i (LDS and scalar loads share lgkmcnt and scalar loads return out of order, so the wait for any of them
    // waits for all: issuing one step ahead lets the wait of step i + 1 cover loads issued one step earlier)
    // (the pool values stay packed f16 in the pipeline registers and are converted where they are used: a conversion at the
    // load would force the wait there)
    constexpr int NS = IDX_H * IDX_D / 4;
    uint2 kc[NP]; float4 qc[NT];
    auto ld = [&](int i, uint2 (&kk)[NP], float4 (&qq)[NT]) {
        const int hh = i / (IDX_D / 4), d = 4 * (i % (IDX_D / 4));
#pragma unroll
        for (int p = 0; p < NP; ++p) kk[p] = *(const uint2 *) &ks[j2 + 32 * p][d];
#pragma unroll
        for (int r = 0; r < NT; ++r) qq[r] = *(const float4 *)(qr[r] + hh * IDX_D + d);
    };
    ld(0, kc, qc);
    for (int hh = 0; hh < IDX_H; ++hh) {
        float a[NP][NT] = {};
#pragma unroll 2
        for (int i = 0; i < IDX_D / 4; ++i) {
            uint2 kn[NP]; float4 qn[NT];
            ld(min(hh * (IDX_D / 4) + i + 1, NS - 1), kn, qn);   // the last step reloads itself (unused)
            float k[NP][4];
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                const _Float16 * kh = (const _Float16 *) &kc[p];
#pragma unroll
                for (int e = 0; e < 4; ++e) k[p][e] = (float) kh[e];
            }
#pragma unroll
            for (int r = 0; r < NT; ++r)
#pragma unroll
                for (int e = 0; e < 4; ++e)
#pragma unroll
                    for (int p = 0; p < NP; ++p) a[p][r] += (&qc[r].x)[e] * k[p][e];
#pragma unroll
            for (int p = 0; p < NP; ++p) kc[p] = kn[p];
#pragma unroll
            for (int r = 0; r < NT; ++r) qc[r] = qn[r];
        }
#pragma unroll
        for (int p = 0; p < NP; ++p)
#pragma unroll
            for (int r = 0; r < NT; ++r) sc[p][r] += fmaxf(a[p][r], 0.f) * w;
    }
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        if (j0 + j2 + 32 * p >= npool) continue;
#pragma unroll
        for (int r = 0; r < NT; ++r)
            if (tb + tq + 8 * r < nt) scores[(long long)(tb + tq + 8 * r) * lds + j0 + j2 + 32 * p] = sc[p][r];
    }
}
// GDN prefill preparation over Q4B_GPRE_TT tokens per workgroup (XTX_Q4_GDNPRE8): gdn_pre_b (prefill.hip) runs one token per
// workgroup, so every qkv channel of the causal conv (4 taps: rows t - 3 .. t) is read 4 times (3 of them from L2); here the
// workgroup keeps the window of each of its channels in registers and reads TT + 3 rows. Per token and channel the arithmetic is
// gdn_pre_b's (conv4: acc = 0, acc += x[t - 3 + d] * w[d] for d = 0..3, silu; ring rows for t - 3 + d < 0), and so are the q / k
// L2 norms (warp kh = k head, lane channels lane + 32 i, the same sums in the same order), k.q, eg and beta. The v channels
// (independent outputs) are spread over 16 waves (gdn_pre_b: 4 waves of 1024 channels): 1024 threads. grid ceil(T / TT) x 1024.
#define Q4B_GPRE_TT 8
static __device__ __forceinline__ float q4b_gx(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring, int pos0, int tt, int c) {
    return tt >= 0 ? qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c];
}
static __device__ __forceinline__ float q4b_conv4(const float (&x)[4], const float4 w) {
    const float wv[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) acc += x[d] * wv[d];
    return silu(acc);
}
extern "C" __global__ void __launch_bounds__(1024) q4b_gdn_pre8(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta, float eps, int T) {
    const int tb = blockIdx.x * Q4B_GPRE_TT, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int te = min(tb + Q4B_GPRE_TT, T);
    const int pos0 = posp[0];
    if (w < 16) {
        const int kh = w;
        float4 wq[4], wk[4];
        float xq[4][4], xk[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cq = kh * 128 + lane + 32 * i, ck = 2048 + cq;
            wq[i] = *(const float4 *)(convw + cq * 4);
            wk[i] = *(const float4 *)(convw + ck * 4);
#pragma unroll
            for (int d = 0; d < 3; ++d) { xq[i][d] = q4b_gx(qkvz, ld, ring, pos0, tb - 3 + d, cq); xk[i][d] = q4b_gx(qkvz, ld, ring, pos0, tb - 3 + d, ck); }
        }
        for (int t = tb; t < te; ++t) {
            float qv[4], kv[4];
            float qs = 0.f, ks = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int cq = kh * 128 + lane + 32 * i;
                xq[i][3] = qkvz[(long long) t * ld + cq];
                xk[i][3] = qkvz[(long long) t * ld + 2048 + cq];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = q4b_conv4(xq[i], wq[i]);
                kv[i] = q4b_conv4(xk[i], wk[i]);
                qs += qv[i] * qv[i]; ks += kv[i] * kv[i];
            }
            qs = warp_sum(qs); ks = warp_sum(ks);
            const float qr = 1.f / sqrtf(qs + eps), kr = 1.f / sqrtf(ks + eps);
            float dqk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane + 32 * i;
                const float a = qv[i] * qr, b = kv[i] * kr;
                qn[((long long) t * 16 + kh) * 128 + d] = a;
                kn[((long long) t * 16 + kh) * 128 + d] = b;
                dqk += a * b;
            }
            dqk = warp_sum(dqk);
            if (lane == 0) kq[t * 16 + kh] = dqk;
            if (lane < 2) {
                const int h = kh + 16 * lane;
                const float al = ab[(long long) t * ldab + h] + dt_bias[h];
                const float sp = al > 20.f ? al : log1pf(expf(al));
                eg[t * 32 + h] = expf(sp * ssm_a[h]);
                beta[t * 32 + h] = sigm(ab[(long long) t * ldab + 32 + h]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int d = 0; d < 3; ++d) { xq[i][d] = xq[i][d + 1]; xk[i][d] = xk[i][d + 1]; }
        }
    } else {
        // v: wave w - 16 owns channels 4096 + 256 (w - 16) + lane + 32 j, j < 8
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int c = 4096 + 256 * (w - 16) + lane + 32 * j;
            const float4 wv = *(const float4 *)(convw + c * 4);
            float x[4];
#pragma unroll
            for (int d = 0; d < 3; ++d) x[d] = q4b_gx(qkvz, ld, ring, pos0, tb - 3 + d, c);
            for (int t = tb; t < te; ++t) {
                x[3] = qkvz[(long long) t * ld + c];
                vout[(long long) t * 4096 + c - 4096] = q4b_conv4(x, wv);
                x[0] = x[1]; x[1] = x[2]; x[2] = x[3];
            }
        }
    }
}
// ================================================================ end of the 2026-12-14 prefill non-GEMM block
