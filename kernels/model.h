// Qwen3.6 (qwen35moe) decode kernels for batch 1: everything except the weight GEMVs (kernels/gemv.hip).
// Semantics follow llama.cpp src/models/qwen35moe.cpp + delta-net-base.cpp and the ggml CPU ops (MIT, (c) the ggml
// authors): rms_norm, ssm_conv, gated_delta_net, rope (IMRoPE with text positions [p,p,p,0] == NEOX rope on the first
// n_rot dims), soft_max + argsort_top_k MoE routing with weight normalisation, swiglu, sigmoid gates.
// All per-token scalars that change between tokens (position, token id) are read from device memory, so one decode
// step is a fixed launch sequence that can be captured once into a hipGraph and replayed.
#include "qtypes.h"

#define D_EMBD 2048

// Lane exchange lane <-> lane ^ O inside a wave32 without LDS (Opt 2): DPP row_xmask for O < 16 (xor inside a row of
// 16 lanes), v_permlanex16 for O = 16 (lane i of one row <-> lane i of the other). Exactly the values __shfl_xor(v, O, 32)
// returns (ds_bpermute, ~LDS latency per step), so every reduction below gives the same bits as before.
template <int O> static __device__ __forceinline__ int xshf(int v) {
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(v, v, 0x160 + O, 0xf, 0xf, false);
}
template <int O> static __device__ __forceinline__ float xshf(float v) { return __int_as_float(xshf<O>(__float_as_int(v))); }
// lane 0's value broadcast (all lanes active)
static __device__ __forceinline__ float lane0(float v) { return __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(v))); }
static __device__ __forceinline__ float warp_sum(float v) {
    v += xshf<16>(v); v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
static __device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
    return v;
}
// (value, index) maximum, ties -> lower index: merge with lane ^ O
template <int O> static __device__ __forceinline__ void amax_xor(float & v, int & idx) {
    const float v2 = xshf<O>(v); const int i2 = xshf<O>(idx);
    const bool take = (v2 > v) | ((v2 == v) & (i2 < idx));
    v = take ? v2 : v; idx = take ? i2 : idx;
}
static __device__ __forceinline__ void warp_amax(float & v, int & idx) {
    amax_xor<16>(v, idx); amax_xor<8>(v, idx); amax_xor<4>(v, idx); amax_xor<2>(v, idx); amax_xor<1>(v, idx);
}
// block-wide sum over NT threads (NT/32 waves), result broadcast to all threads; `red` is LDS of >= 32 floats
template <int NT>
static __device__ __forceinline__ float block_sum(float v, float * red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) s += red[i];
    return s;
}
static __device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
static __device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

// one wave quantises its 32 consecutive values (llama.cpp q8_1 rounding, same as quantize_q8 in gemv.hip)
static __device__ __forceinline__ void wave_quant(float v, int8_t * q, float * d, int i) {
    const float amax = warp_max(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
}

// ---------------------------------------------------------------- token embedding (get_rows of a quantised matrix)
template <class T>
static __device__ __forceinline__ void embed_impl(const uint8_t * W, const int * tok, float * x) {
    const int g = threadIdx.x;                     // group of 32 elements, D_EMBD/32 threads
    const uint8_t * row = W + (long long) tok[0] * (D_EMBD / T::QK) * T::BYTES;
    float o[32];
    T::deq(row + (g * 32 / T::QK) * T::BYTES, (g * 32 % T::QK) / 32, o);
#pragma unroll
    for (int i = 0; i < 32; ++i) x[g * 32 + i] = o[i];
}
extern "C" __global__ void __launch_bounds__(64) embed_q6_k(const uint8_t * W, const int * tok, float * x) { embed_impl<T_Q6_K>(W, tok, x); }
extern "C" __global__ void __launch_bounds__(64) embed_q8_0(const uint8_t * W, const int * tok, float * x) { embed_impl<T_Q8_0>(W, tok, x); }

// ---------------------------------------------------------------- residual add + RMSNorm + q8 quantisation
// x += sum_{k<na} (wts ? wts[k] : 1) * ya[k*D_EMBD + i]  (na = 0: no add), then
// hf = x / sqrt(mean(x^2) + eps) * nw, hq/hd = q8(hf). One workgroup of 256 threads, 8 values each.
template <int NA>
static __device__ __forceinline__ void resid_norm_impl(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ wts, const float * __restrict__ nw, float * __restrict__ hf,
        int8_t * __restrict__ hq, float * __restrict__ hd, float eps, float * red) {
    const int t = threadIdx.x;
    float w[NA > 0 ? NA : 1];
#pragma unroll
    for (int k = 0; k < NA; ++k) w[k] = wts ? wts[k] : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float a = x[i];
#pragma unroll
        for (int k = 0; k < NA; ++k) a += w[k] * ya[k * D_EMBD + i];
        v[r] = a;
        ss += a * a;
    }
    if (NA > 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) x[t + 256 * r] = v[r];
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        const float y = v[r] * sc * nw[i];
        hf[i] = y;
        wave_quant(y, hq, hd, i);
    }
}
extern "C" __global__ void __launch_bounds__(256) resid_norm(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ wts, int na, const float * __restrict__ nw, float * __restrict__ hf,
        int8_t * __restrict__ hq, float * __restrict__ hd, float eps) {
    __shared__ float red[32];
    if (na == 9) resid_norm_impl<9>(x, ya, wts, nw, hf, hq, hd, eps, red);
    else if (na == 1) resid_norm_impl<1>(x, ya, wts, nw, hf, hq, hd, eps, red);
    else resid_norm_impl<0>(x, ya, wts, nw, hf, hq, hd, eps, red);
}

// ---------------------------------------------------------------- Gated DeltaNet decode step (one layer)
// qkvz: [q 16x128 | k 16x128 | v 32x128 | z 32x128] (attn_qkv rows then attn_gate rows), ab: [alpha 32 | beta 32].
// Conv state: a ring of 8 columns per channel (conv[slot][8192], slot = position & 7); token at position p uses slots
// p-3..p-1 and writes its input to slot p&7, which no workgroup of this step reads, so the 32 workgroups need no
// ordering. 8 slots (not 4) so that a speculative verify batch of up to 5 tokens can be rolled back by position alone.
// State: two slots per layer (state + par*slot_stride is the current one), see gdn_b / gdn_replay (MTP verify).
// State: state[h][j][i] = S[i][j] (llama.cpp layout: row j = column j of S). v head h uses q/k head h % 16.
// Output: gated RMSNorm(o_h) * silu(z_h) -> f32 out and q8 (4 groups of 32 per head).
extern "C" __global__ void __launch_bounds__(256) gdn_step(const float * __restrict__ qkvz, const float * __restrict__ ab,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float eps) {
    constexpr int S = 128, HK = 16, CH = 8192;
    __shared__ float sq[S], sk[S], sv[S], so[S];
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x;
    const int kh = h % HK;
    const int pos = posp[0];
    state += par[0] * slot_stride;
    const int r0 = (pos - 3) & 15, r1 = (pos - 2) & 15, r2 = (pos - 1) & 15, rc = pos & 15; // p-3, p-2, p-1, p (ring of 16)
    // conv + silu for this head's 384 channels
    for (int c3 = t; c3 < 3 * S; c3 += 256) {
        const int part = c3 / S, d = c3 % S;
        const int c = part == 0 ? kh * S + d : part == 1 ? HK * S + kh * S + d : 2 * HK * S + h * S + d;
        const float xin = qkvz[c];
        const float * w = convw + c * 4;
        float acc = 0.f;
        acc += conv[r0 * CH + c] * w[0];
        acc += conv[r1 * CH + c] * w[1];
        acc += conv[r2 * CH + c] * w[2];
        acc += xin * w[3];
        if (part == 2 || h < HK) conv[rc * CH + c] = xin;
        const float y = silu(acc);
        if (part == 0) sq[d] = y; else if (part == 1) sk[d] = y; else sv[d] = y;
    }
    __syncthreads();
    // L2 norm of q and k (llama: rms_norm(eps/n) * 1/sqrt(n) == x / sqrt(sum x^2 + eps))
    float a = t < S ? sq[t] * sq[t] : 0.f, b = t < S ? sk[t] * sk[t] : 0.f;
    const float qss = block_sum<256>(a, red);
    const float kss = block_sum<256>(b, red);
    const float qs = 1.f / sqrtf(qss + eps), ks = 1.f / sqrtf(kss + eps);
    __syncthreads();
    if (t < S) { sq[t] *= qs; sk[t] *= ks; }
    __syncthreads();
    const float kq = block_sum<256>(t < S ? sq[t] * sk[t] : 0.f, red);
    // gate = softplus(alpha + dt_bias) * ssm_a (ssm_a = -exp(A_log)), decay = exp(gate); beta = sigmoid(beta_raw)
    const float al = ab[h] + dt_bias[h];
    const float sp = al > 20.f ? al : log1pf(expf(al));
    const float eg = expf(sp * ssm_a[h]);
    const float beta = sigm(ab[32 + h]);
    const float scale = 1.f / sqrtf((float) S);
    // delta rule: for each row j (column j of S): dk = S_j.k, dq = S_j.q (old state),
    // delta = (v_j - eg*dk) * beta, S_j = eg*S_j + delta*k, o_j = (eg*dq + delta*(k.q)) * scale
    const int lane = t & 31, w = t >> 5;
    float * st = state + (long long) h * S * S;
    const float4 k4 = *(const float4 *)(sk + lane * 4), q4 = *(const float4 *)(sq + lane * 4);
    float4 m[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) m[r] = *(const float4 *)(st + (w * 16 + r) * S + lane * 4);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int j = w * 16 + r;
        const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
        const float dq = warp_sum(m[r].x * q4.x + m[r].y * q4.y + m[r].z * q4.z + m[r].w * q4.w);
        const float delta = (sv[j] - eg * dk) * beta;
        float4 n;
        n.x = eg * m[r].x + k4.x * delta; n.y = eg * m[r].y + k4.y * delta;
        n.z = eg * m[r].z + k4.z * delta; n.w = eg * m[r].w + k4.w * delta;
        *(float4 *)(st + j * S + lane * 4) = n;
        if (lane == 0) so[j] = (eg * dq + delta * kq) * scale;
    }
    __syncthreads();
    // gated RMSNorm over the head
    const float ov = t < S ? so[t] : 0.f;
    const float oss = block_sum<256>(ov * ov, red);
    if (t < S) {
        const float y = ov / sqrtf(oss / S + eps) * normw[t] * silu(qkvz[2 * HK * S + 32 * S + h * S + t]);
        outf[h * S + t] = y;
        wave_quant(y, outq, outd, h * S + t);
    }
}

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

// reference copy of the pre-Opt-2 routing (ds_bpermute butterflies) for xtx route-bench: R rows of 257 logits
static __device__ __forceinline__ void route_wave_ref(const float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts) {
    const int lane = threadIdx.x & 31;
    float x[8], p[8];
#pragma unroll
    for (int w = 0; w < 8; ++w) x[w] = logits[32 * w + lane];
    float mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) { float m = x[w];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
        mx = w == 0 ? m : fmaxf(mx, m); }
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) { p[w] = expf(x[w] - mx); float q = p[w];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor(q, o, 32);
        s += __shfl(q, 0, 32); }
#pragma unroll
    for (int w = 0; w < 8; ++w) p[w] = p[w] / s;
    float svk[8]; int sik[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = p[0]; int idx = lane;
#pragma unroll
        for (int w = 1; w < 8; ++w) if (p[w] > v) { v = p[w]; idx = 32 * w + lane; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor(v, o, 32); const int i2 = __shfl_xor(idx, o, 32);
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
        }
        svk[k] = v; sik[k] = idx;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (32 * w + lane == idx) p[w] = -INFINITY;
    }
    if (lane == 0) {
        float ssum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ssum += svk[k];
        ssum = fmaxf(ssum, 6.103515625e-5f);
#pragma unroll
        for (int k = 0; k < 8; ++k) { ids[k] = sik[k]; wts[k] = svk[k] / ssum; }
        wts[8] = sigm(logits[256]);
    }
}
// route-bench: one wave per row; which = 0: route_wave (current), 1: reference, 3: launch + load/store floor
extern "C" __global__ void __launch_bounds__(32) route_rows(const float * __restrict__ logits, int * __restrict__ ids,
        float * __restrict__ wts, int which) {
    const int r = blockIdx.x;
    if (which == 1) route_wave_ref(logits + r * 257, ids + r * 8, wts + r * 9);
    else if (which == 3) { if (threadIdx.x < 8) { ids[r * 8 + threadIdx.x] = (int) logits[r * 257 + threadIdx.x]; } }   // floor
    else route_wave(logits + r * 257, ids + r * 8, wts + r * 9);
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
// argmax over the logits (ties -> lower index) -> tok[0]; pos[0] += 1. One workgroup of 1024 threads; last kernel of
// a decode step.
extern "C" __global__ void __launch_bounds__(1024) argmax_step(const float * __restrict__ x, int n, int * __restrict__ tok,
        int * __restrict__ pos) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float v = -INFINITY; int idx = 0x7fffffff;
    for (int i = t; i < n; i += 1024) { const float a = x[i]; if (a > v) { v = a; idx = i; } }
    warp_amax(v, idx);
    if (lane == 0) { bv[w] = v; bi[w] = idx; }
    __syncthreads();
    if (t == 0) {
        float bb = bv[0]; int ii = bi[0];
        for (int i = 1; i < 32; ++i) if (bv[i] > bb || (bv[i] == bb && bi[i] < ii)) { bb = bv[i]; ii = bi[i]; }
        tok[0] = ii;
        pos[0] += 1;
    }
}

// Multi-workgroup argmax (Opt 2), same result as argmax_step (the (value, lower index) maximum is order-independent):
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

// residual + RMSNorm + q8 per token (grid B). na = 1: x += ya[t] (wts == null -> weight 1); na = 9: MoE combine with
// routed rows ya[(t*8+k)] (k < 8) and the shared expert row ysh[t] (k = 8), weights wts[t*9+k] (order as resid_norm).
template <int NA>
static __device__ __forceinline__ void resid_norm_b_impl(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ ysh, const float * __restrict__ wts, const float * __restrict__ nw,
        float * __restrict__ hf, int8_t * __restrict__ hq, float * __restrict__ hd, float eps, float * red) {
    const int t = threadIdx.x, tk = blockIdx.x;
    x += (long long) tk * D_EMBD;
    float w[NA > 0 ? NA : 1];
    const float * src[NA > 0 ? NA : 1];
#pragma unroll
    for (int k = 0; k < NA; ++k) {
        w[k] = wts ? wts[tk * 9 + k] : 1.f;
        src[k] = NA == 9 ? (k < 8 ? ya + ((long long) tk * 8 + k) * D_EMBD : ysh + (long long) tk * D_EMBD) : ya + (long long) tk * D_EMBD;
    }
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float a = x[i];
#pragma unroll
        for (int k = 0; k < NA; ++k) a += w[k] * src[k][i];
        v[r] = a;
        ss += a * a;
    }
    if (NA > 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) x[t + 256 * r] = v[r];
    }
    ss = block_sum<256>(ss, red);
    const float sc = 1.f / sqrtf(ss / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        const float y = v[r] * sc * nw[i];
        hf[(long long) tk * D_EMBD + i] = y;
        wave_quant(y, hq, hd, tk * D_EMBD + i);
    }
}
// (na is a compile-time constant inside: the 8 x na loads of a thread issue together instead of a runtime-bound loop)
extern "C" __global__ void __launch_bounds__(256) resid_norm_b(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ ysh, const float * __restrict__ wts, int na, const float * __restrict__ nw,
        float * __restrict__ hf, int8_t * __restrict__ hq, float * __restrict__ hd, float eps) {
    __shared__ float red[32];
    if (na == 9) resid_norm_b_impl<9>(x, ya, ysh, wts, nw, hf, hq, hd, eps, red);
    else if (na == 1) resid_norm_b_impl<1>(x, ya, ysh, wts, nw, hf, hq, hd, eps, red);
    else resid_norm_b_impl<0>(x, ya, ysh, wts, nw, hf, hq, hd, eps, red);
}

// Gated DeltaNet over a verify batch of B tokens at positions pos0.. (one layer, grid 32 heads x 256): per token the
// arithmetic of gdn_step; conv inputs inside the batch come from the batch rows (qkvz stride 12288, ab stride 64),
// older ones from the ring (8 slots), and each token's input is stored to ring slot (pos0+t)&7 (B + 3 <= 8, so no
// slot read by this launch is written). The state stays in registers across the tokens: read from slot par, the
// state after the last token written to slot 1-par (the base slot is kept for gdn_replay). sav[(t*32+h)*258 ..] =
// normalised k (128), v (128), decay, beta of each token: the operands of the state update, for the replay.
extern "C" __global__ void __launch_bounds__(256) gdn_b(const float * __restrict__ qkvz, const float * __restrict__ ab,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps) {
    constexpr int S = 128, HK = 16, CH = 8192, LD = 12288;
    __shared__ float sq[S], sk[S], sv[S], so[S];
    __shared__ float red[32];
    const int h = blockIdx.x, t = threadIdx.x;
    const int kh = h % HK;
    const int pos0 = posp[0];
    const int lane = t & 31, w = t >> 5;
    const float * st_in = state + par[0] * slot_stride + (long long) h * S * S;
    float * st_out = state + (1 - par[0]) * slot_stride + (long long) h * S * S;
    float4 m[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) m[r] = SLD(st_in + (w * 16 + r) * S + lane * 4);
    for (int tk = 0; tk < B; ++tk) {
        const int pos = pos0 + tk;
        const float * row = qkvz + (long long) tk * LD;
        for (int c3 = t; c3 < 3 * S; c3 += 256) {
            const int part = c3 / S, d = c3 % S;
            const int c = part == 0 ? kh * S + d : part == 1 ? HK * S + kh * S + d : 2 * HK * S + h * S + d;
            const float xin = row[c];
            const float * wc = convw + c * 4;
            float in3[3];
#pragma unroll
            for (int e = 0; e < 3; ++e) {
                const int p = pos - 3 + e;
                in3[e] = p >= pos0 ? qkvz[(long long)(p - pos0) * LD + c] : conv[(p & 15) * CH + c];
            }
            float acc = 0.f;
            acc += in3[0] * wc[0];
            acc += in3[1] * wc[1];
            acc += in3[2] * wc[2];
            acc += xin * wc[3];
            if (part == 2 || h < HK) conv[(pos & 15) * CH + c] = xin;
            const float y = silu(acc);
            if (part == 0) sq[d] = y; else if (part == 1) sk[d] = y; else sv[d] = y;
        }
        __syncthreads();
        float a = t < S ? sq[t] * sq[t] : 0.f, b = t < S ? sk[t] * sk[t] : 0.f;
        const float qss = block_sum<256>(a, red);
        const float kss = block_sum<256>(b, red);
        const float qs = 1.f / sqrtf(qss + eps), ks = 1.f / sqrtf(kss + eps);
        __syncthreads();
        if (t < S) { sq[t] *= qs; sk[t] *= ks; }
        __syncthreads();
        const float kq = block_sum<256>(t < S ? sq[t] * sk[t] : 0.f, red);
        const float * abr = ab + tk * 64;
        const float al = abr[h] + dt_bias[h];
        const float sp = al > 20.f ? al : log1pf(expf(al));
        const float eg = expf(sp * ssm_a[h]);
        const float beta = sigm(abr[32 + h]);
        const float scale = 1.f / sqrtf((float) S);
        float * sv_out = sav + ((long long) tk * 32 + h) * 258;
        if (t < S) { sv_out[t] = sk[t]; sv_out[128 + t] = sv[t]; }
        if (t == 0) { sv_out[256] = eg; sv_out[257] = beta; }
        const float4 k4 = *(const float4 *)(sk + lane * 4), q4 = *(const float4 *)(sq + lane * 4);
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = w * 16 + r;
            const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
            const float dq = warp_sum(m[r].x * q4.x + m[r].y * q4.y + m[r].z * q4.z + m[r].w * q4.w);
            const float delta = (sv[j] - eg * dk) * beta;
            float4 n;
            n.x = eg * m[r].x + k4.x * delta; n.y = eg * m[r].y + k4.y * delta;
            n.z = eg * m[r].z + k4.z * delta; n.w = eg * m[r].w + k4.w * delta;
            m[r] = n;
            if (lane == 0) so[j] = (eg * dq + delta * kq) * scale;
        }
        __syncthreads();
        const float ov = t < S ? so[t] : 0.f;
        const float oss = block_sum<256>(ov * ov, red);
        if (t < S) {
            const float y = ov / sqrtf(oss / S + eps) * normw[t] * silu(row[2 * HK * S + 32 * S + h * S + t]);
            outf[(long long) tk * 4096 + h * S + t] = y;
            wave_quant(y, outq, outd, tk * 4096 + h * S + t);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) SST(st_out + (w * 16 + r) * S + lane * 4, m[r]);
}

// After a verify with n accepted drafts (*nacc) of B tokens: if n < B-1, recompute the state after token n from the
// base slot (par) with the saved operands of tokens 0..n into slot 1-par (same update as gdn_b), for all GDN layers at
// once: grid (32 heads, n_gdn layers) x 256. state: layer l at state + l*layer_stride; sav: layer l at sav + l*sav_stride.
extern "C" __global__ void __launch_bounds__(256) gdn_replay(float * __restrict__ state, long long layer_stride,
        long long slot_stride, const int * __restrict__ par, const int * __restrict__ nacc, int B,
        const float * __restrict__ sav, long long sav_stride) {
    constexpr int S = 128;
    const int n = nacc[0];
    if (n >= B - 1) return;
    __shared__ float sv[S];
    const int h = blockIdx.x, l = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5;
    const float * st_in = state + l * layer_stride + par[0] * slot_stride + (long long) h * S * S;
    float * st_out = state + l * layer_stride + (1 - par[0]) * slot_stride + (long long) h * S * S;
    sav += l * sav_stride;
    float4 m[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) m[r] = SLD(st_in + (w * 16 + r) * S + lane * 4);
    for (int tk = 0; tk <= n; ++tk) {
        const float * sp = sav + ((long long) tk * 32 + h) * 258;
        __syncthreads();
        if (t < S) sv[t] = sp[128 + t];
        __syncthreads();
        const float4 k4 = *(const float4 *)(sp + lane * 4);
        const float eg = sp[256], beta = sp[257];
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int j = w * 16 + r;
            const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
            const float delta = (sv[j] - eg * dk) * beta;
            float4 nn;
            nn.x = eg * m[r].x + k4.x * delta; nn.y = eg * m[r].y + k4.y * delta;
            nn.z = eg * m[r].z + k4.z * delta; nn.w = eg * m[r].w + k4.w * delta;
            m[r] = nn;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) SST(st_out + (w * 16 + r) * S + lane * 4, m[r]);
}

// ---------------------------------------------------------------- Opt 3: Gated DeltaNet verify kernel (gdn_bw)
// Same results as gdn_b (and, for B = 1 in place, gdn_step) bit for bit, fewer barriers and more waves:
// one workgroup of 32 waves per head, wave w owns rows 4w..4w+3 of the head's state (registers, loaded first).
//   phase 1: the workgroup's 1024 threads compute conv + silu of the 384 channels (q, k of k head h%16, v of head h) of
//            all B tokens into LDS, with gdn_step's per-channel arithmetic; one barrier.
//   phase 2: wave tk computes token tk's L2 norms, k.q and gates. q/k sit 4 consecutive channels per lane (the k4/q4
//            operand layout of the row dot products); the sums use block_sum<256>'s addition tree over gdn_step's
//            thread layout (gdn_sum128). One barrier.
//   phase 3: the rows, token by token (per-row arithmetic unchanged); o to LDS; one barrier; wave tk applies the gated
//            RMSNorm of token tk (gdn_step's arithmetic and FMA contraction, see warp_sumsq_f / gdn_o).
// The gate inputs and the output-norm operands are loaded at kernel start (they overlap the state stream).
// inplace = 1: state updated in slot par (gdn_step semantics), else read from slot par, written to slot 1-par (gdn_b).
// sav == null: operands not saved. Bit identity vs gdn_step / gdn_b: `xtx gdn-bench` (all B, positions, outputs).
static __device__ __forceinline__ float gdn_conv1(const float * __restrict__ row, const float * __restrict__ qkvz,
        float * __restrict__ conv, const float * __restrict__ convw, int pos, int pos0, int c, bool wr) {
    constexpr int CH = 8192, LD = 12288;
    const float xin = row[c];
    const float * wc = convw + c * 4;
    float in3[3];
#pragma unroll
    for (int e = 0; e < 3; ++e) {
        const int p = pos - 3 + e;
        in3[e] = p >= pos0 ? qkvz[(long long)(p - pos0) * LD + c] : conv[(p & 15) * CH + c];
    }
    float acc = 0.f;
    acc += in3[0] * wc[0];
    acc += in3[1] * wc[1];
    acc += in3[2] * wc[2];
    acc += xin * wc[3];
    if (wr) conv[(pos & 15) * CH + c] = xin;
    return silu(acc);
}
// Sum of 128 values held 4 consecutive per lane (element 32i+l of gdn_step's wave i sits in lane 8i + l/4, component
// l%4) with the tree of block_sum<256>: xor butterfly over lane bits 2,1,0 (= element bits 4,3,2), then components
// (0,2),(1,3), then the halves; the 8 wave sums added in order (waves 4..7 of gdn_step hold +0). contract(off): the
// products passed in stay rounded, as in gdn_step (the compiler would fuse q*q + dpp(q*q) here).
static __device__ __forceinline__ float gdn_sum128(float v0, float v1, float v2, float v3) {
#pragma clang fp contract(off)
    v0 += xshf<4>(v0); v1 += xshf<4>(v1); v2 += xshf<4>(v2); v3 += xshf<4>(v3);
    v0 += xshf<2>(v0); v1 += xshf<2>(v1); v2 += xshf<2>(v2); v3 += xshf<2>(v3);
    v0 += xshf<1>(v0); v1 += xshf<1>(v1); v2 += xshf<1>(v2); v3 += xshf<1>(v3);
    const int u = __float_as_int((v0 + v2) + (v1 + v3));
    float s = 0.f;
    s += __int_as_float(__builtin_amdgcn_readlane(u, 0));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 8));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 16));
    s += __int_as_float(__builtin_amdgcn_readlane(u, 24));
    s += 0.f; s += 0.f; s += 0.f; s += 0.f;
    return s;
}
// warp sum of x*x as compiled in gdn_step's output norm: the first butterfly step is fused, fma(x, x, partner's x*x)
// (so lanes 16..31 end with other bits than lane 0; block_sum uses lane 0's value)
static __device__ __forceinline__ float warp_sumsq_f(float x) {
#pragma clang fp contract(off)
    const float sq = x * x;
    float v = __builtin_fmaf(x, x, xshf<16>(sq));
    v += xshf<8>(v); v += xshf<4>(v); v += xshf<2>(v); v += xshf<1>(v);
    return v;
}
// o_j = (eg*dq + delta*kq) * scale with gdn_step's contraction: fma(eg, dq, round(delta*kq))
static __device__ __forceinline__ float gdn_o(float eg, float dq, float delta, float kq, float scale) {
#pragma clang fp contract(off)
    return __builtin_fmaf(eg, dq, delta * kq) * scale;
}
// Q4 = false: Qwen3.6 (ab = [alpha 32 | beta 32], output gate silu(z)); Q4 = true: Qwen4 / qwen4exp (ab = [beta 32 |
// alpha 32] as ssm_beta_alpha, output gate sigmoid(z)); everything else is shared.
template <bool Q4>
static __device__ __forceinline__ void gdn_bw_impl(const float * __restrict__ qkvz, const float * __restrict__ ab,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps, int inplace) {
    constexpr int S = 128, HK = 16, LD = 12288, BM = 8, R = 4, NW = 32, CHN = 3 * S, NT = NW * 32;
    __shared__ __attribute__((aligned(16))) float lq[BM][S], lk[BM][S];
    __shared__ float lv[BM][S], lg[BM][4], lo[BM][S];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int h = blockIdx.x, kh = h % HK;
    const int j0 = w * R;
    const int pos0 = posp[0];
    const int pin = par[0];
    const float * st_in = state + pin * slot_stride + (long long) h * S * S;
    float * st_out = state + (inplace ? pin : 1 - pin) * slot_stride + (long long) h * S * S;
    float4 m[R];
#pragma unroll
    for (int r = 0; r < R; ++r) m[r] = SLD(st_in + (j0 + r) * S + lane * 4);
    // early loads: gate inputs of token `lane`, output-norm operands of token `w`
    float pa = 0.f, pb = 0.f;
    if (lane < B) { pa = ab[lane * 64 + (Q4 ? 32 : 0) + h]; pb = ab[lane * 64 + (Q4 ? 0 : 32) + h]; }
    const float pdt = dt_bias[h], psa = ssm_a[h];
    float pz[4] = {}, pn[4] = {};
    if (w < B) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { pz[i] = qkvz[(long long) w * LD + 2 * HK * S + 32 * S + h * S + 32 * i + lane]; pn[i] = normw[32 * i + lane]; }
    }
    // phase 1: conv + silu of the B tokens' channels (ring: q/k written by heads < 16, v by every head)
    for (int idx = t; idx < B * CHN; idx += NT) {
        const int tk = idx / CHN, c = idx % CHN;
        const int ch = c < S ? kh * S + c : c < 2 * S ? HK * S + kh * S + (c - S) : 2 * HK * S + h * S + (c - 2 * S);
        const float y = gdn_conv1(qkvz + (long long) tk * LD, qkvz, conv, convw, pos0 + tk, pos0, ch, c >= 2 * S || h < HK);
        if (c < S) lq[tk][c] = y; else if (c < 2 * S) lk[tk][c - S] = y;
        else {
            lv[tk][c - 2 * S] = y;
            if (sav) sav[((long long) tk * 32 + h) * 258 + 128 + (c - 2 * S)] = y;
        }
    }
    __syncthreads();
    // phase 2: L2 norms, k.q, gates (wave tk)
    if (w < B) {
        const int tk = w;
        const float4 qv = *(const float4 *)(&lq[tk][lane * 4]), kv = *(const float4 *)(&lk[tk][lane * 4]);
        const float qss = gdn_sum128(qv.x * qv.x, qv.y * qv.y, qv.z * qv.z, qv.w * qv.w);
        const float kss = gdn_sum128(kv.x * kv.x, kv.y * kv.y, kv.z * kv.z, kv.w * kv.w);
        const float qs = 1.f / sqrtf(qss + eps), ks = 1.f / sqrtf(kss + eps);
        float4 q4, k4;
        q4.x = qv.x * qs; q4.y = qv.y * qs; q4.z = qv.z * qs; q4.w = qv.w * qs;
        k4.x = kv.x * ks; k4.y = kv.y * ks; k4.z = kv.z * ks; k4.w = kv.w * ks;
        const float kq = gdn_sum128(q4.x * k4.x, q4.y * k4.y, q4.z * k4.z, q4.w * k4.w);
        const float al = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(pa), tk)) + pdt;
        const float sp = al > 20.f ? al : log1pf(expf(al));
        const float eg = expf(sp * psa);
        const float beta = sigm(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(pb), tk)));
        *(float4 *)(&lq[tk][lane * 4]) = q4; *(float4 *)(&lk[tk][lane * 4]) = k4;
        if (lane == 0) { lg[tk][0] = eg; lg[tk][1] = beta; lg[tk][2] = kq; }
        if (sav) {
            float * sv_out = sav + ((long long) tk * 32 + h) * 258;
            *(float4 *)(sv_out + lane * 4) = k4;
            if (lane == 0) { sv_out[256] = eg; sv_out[257] = beta; }
        }
    }
    __syncthreads();
    // phase 3: delta rule on the wave's rows, token by token
    const float scale = 1.f / sqrtf((float) S);
    for (int tk = 0; tk < B; ++tk) {
        const float4 q4 = *(const float4 *)(&lq[tk][lane * 4]), k4 = *(const float4 *)(&lk[tk][lane * 4]);
        const float eg = lg[tk][0], beta = lg[tk][1], kq = lg[tk][2];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int j = j0 + r;
            const float dk = warp_sum(m[r].x * k4.x + m[r].y * k4.y + m[r].z * k4.z + m[r].w * k4.w);
            const float dq = warp_sum(m[r].x * q4.x + m[r].y * q4.y + m[r].z * q4.z + m[r].w * q4.w);
            const float delta = (lv[tk][j] - eg * dk) * beta;
            float4 n;
            n.x = eg * m[r].x + k4.x * delta; n.y = eg * m[r].y + k4.y * delta;
            n.z = eg * m[r].z + k4.z * delta; n.w = eg * m[r].w + k4.w * delta;
            m[r] = n;
            const float o = gdn_o(eg, dq, delta, kq, scale);
            if (lane == 0) lo[tk][j] = o;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) SST(st_out + (j0 + r) * S + lane * 4, m[r]);
    __syncthreads();
    // gated RMSNorm (wave tk)
    if (w < B) {
        const int tk = w;
        float ov[4], ws[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { ov[i] = lo[tk][32 * i + lane]; ws[i] = warp_sumsq_f(ov[i]); }
        float oss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) oss += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ws[i]), 0));
        oss += 0.f; oss += 0.f; oss += 0.f; oss += 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = 32 * i + lane;
            const float y = ov[i] / sqrtf(oss / S + eps) * pn[i] * (Q4 ? sigm(pz[i]) : silu(pz[i]));
            if (outf) outf[(long long) tk * 4096 + h * S + e] = y;
            wave_quant(y, outq, outd, tk * 4096 + h * S + e);
        }
    }
}
extern "C" __global__ void __launch_bounds__(1024) gdn_bw(const float * __restrict__ qkvz, const float * __restrict__ ab,
        const float * __restrict__ convw, const float * __restrict__ dt_bias, const float * __restrict__ ssm_a,
        const float * __restrict__ normw, float * __restrict__ conv, float * __restrict__ state, const int * __restrict__ par,
        long long slot_stride, const int * __restrict__ posp, int B, float * __restrict__ outf, int8_t * __restrict__ outq,
        float * __restrict__ outd, float * __restrict__ sav, float eps, int inplace) {
    gdn_bw_impl<false>(qkvz, ab, convw, dt_bias, ssm_a, normw, conv, state, par, slot_stride, posp, B, outf, outq, outd, sav, eps, inplace);
}
// streaming floor for gdn-bench: copy a layer's state slot par -> 1-par (2 MB read + 2 MB written)
extern "C" __global__ void __launch_bounds__(256) gdn_floor(float * __restrict__ state, long long slot_stride, const int * __restrict__ par) {
    const float4 * in = (const float4 *)(state + par[0] * slot_stride);
    float4 * out = (float4 *)(state + (1 - par[0]) * slot_stride);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < 32 * 128 * 32; i += gridDim.x * 256) out[i] = in[i];
}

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

// ---------------------------------------------------------------- Opt 2: post-attention norm + MoE router + routing
// ONE launch replaces resid_norm(_b) (na = 1) + the F32/BF16 router GEMV (gemvf_t16 / gemvfb) + moe_route(_b), for NB
// tokens (rows of D_EMBD; router logits stride 257: 256 experts + the shared-expert gate row).
// Every workgroup recomputes the residual + RMSNorm of the NB tokens into LDS (the exact arithmetic of
// resid_norm_impl<1>: the 256 "virtual threads" of resid_norm are mapped onto the NW*32 threads, per-virtual-thread
// sums of squares in the same order, block_sum's lane-0 wave sums added in wave order), then computes its router rows
// with the per-row lane mapping / accumulation order of gemv_f32_impl (16 lanes per row) reading x from LDS.
// The last workgroup to finish (ticket counter, reset by it) routes every token (route_wave) and writes the residual x,
// hf and the q8 hq/hd (x is written only then: every workgroup has read the old x before taking its ticket).
#define NR_ROUTER 257
static __device__ __forceinline__ int lds_pad(int i) { return i + (i >> 5) * 4; }   // conflict-free float4 groups
template <class T, int NB, int NW>
static __device__ __forceinline__ void norm_router_impl(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ nw, float * __restrict__ hf, int8_t * __restrict__ hq, float * __restrict__ hd, float eps,
        const uint8_t * __restrict__ W, float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ wts,
        unsigned * cnt) {
    constexpr int NT = NW * 32, V = 256 / NT, ST = D_EMBD + D_EMBD / 8;
    __shared__ __attribute__((aligned(16))) float hs[NB * ST];
    __shared__ float red[NB][8];
    __shared__ float lg[NB][NR_ROUTER];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t & 31;
    float sc[NB];
#pragma unroll
    for (int tk = 0; tk < NB; ++tk) {
        const float * xt = x + tk * D_EMBD, * yt = ya + tk * D_EMBD;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            const int vt = t + NT * j;
            float ss = 0.f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = vt + 256 * r;
                float a = xt[i];
                a += 1.f * yt[i];
                hs[tk * ST + lds_pad(i)] = a;
                ss += a * a;
            }
            ss = warp_sum(ss);
            if (lane == 0) red[tk][vt >> 5] = ss;
        }
    }
    __syncthreads();
#pragma unroll
    for (int tk = 0; tk < NB; ++tk) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[tk][i];
        sc[tk] = 1.f / sqrtf(s / D_EMBD + eps);
#pragma unroll
        for (int j = 0; j < V; ++j)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int i = t + NT * j + 256 * r;
                hs[tk * ST + lds_pad(i)] = hs[tk * ST + lds_pad(i)] * sc[tk] * nw[i];
            }
    }
    __syncthreads();
    // router rows (gemv_f32_impl<T, 16, NW> per token)
    {
        constexpr int TPR = 16;
        const int wave = t >> 5;
        const int row = (blockIdx.x * NW + wave) * (32 / TPR) + lane / TPR;
        const int sub = lane % TPR;
        const uint8_t * w = W + (long long) row * (D_EMBD / T::QK) * T::BYTES;
        float acc[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = 0.f;
        if (row < NR_ROUTER) {
            for (int g = sub; g < D_EMBD / 32; g += TPR) {
                float o[32];
                T::deq(w + g * T::BYTES, 0, o);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const float4 * x4 = (const float4 *)(hs + b * ST + lds_pad(32 * g));
                    float a = acc[b];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float4 v = x4[i];
                        a += o[4*i] * v.x + o[4*i + 1] * v.y + o[4*i + 2] * v.z + o[4*i + 3] * v.w;
                    }
                    acc[b] = a;
                }
            }
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float a = acc[b];
            a += xshf<8>(a); a += xshf<4>(a); a += xshf<2>(a); a += xshf<1>(a);   // reduce_row<16>
            if (sub == 0 && row < NR_ROUTER) logits[b * NR_ROUTER + row] = a;
        }
    }
    // hf / hq / hd: units of 32 values (one wave each), spread over all workgroups (nobody reads them in this launch)
    {
        const int wave = t >> 5, G = gridDim.x;
        for (int u = blockIdx.x * NW + wave; u < NB * (D_EMBD / 32); u += G * NW) {
            const int tk = u / (D_EMBD / 32), i = (u % (D_EMBD / 32)) * 32 + lane;
            const float y = hs[tk * ST + lds_pad(i)];
            hf[tk * D_EMBD + i] = y;
            wave_quant(y, hq, hd, tk * D_EMBD + i);
        }
    }
    __syncthreads();
    if (t == 0) { __threadfence(); last = atomicAdd(cnt, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = t; i < NB * NR_ROUTER; i += NT) lg[i / NR_ROUTER][i % NR_ROUTER] = ld_dev(logits + i);
    __syncthreads();
    // waves < NB route one token each; the residual x is written by the other waves (all waves if NB >= NW)
    const int wave = t >> 5;
#ifndef NR_NOROUTE
    if (wave < NB) for (int tk = wave; tk < NB; tk += NW) route_wave(lg[tk], ids + tk * 8, wts + tk * 9);
#endif
    constexpr int XW0 = NB < NW ? NB : 0, XWN = NW - XW0;
    if (wave >= XW0) {
        constexpr int NV4 = NB * D_EMBD / 4, STEP = XWN * 32;
        const int tt = t - XW0 * 32;
#pragma unroll
        for (int k = 0; k < (NV4 + STEP - 1) / STEP; ++k) {
            const int q = tt + k * STEP;
            if (q < NV4) {
                float4 a = ((const float4 *) x)[q];
                const float4 b = ((const float4 *) ya)[q];
                a.x += 1.f * b.x; a.y += 1.f * b.y; a.z += 1.f * b.z; a.w += 1.f * b.w;
                ((float4 *) x)[q] = a;
            }
        }
    }
    if (t == 0) cnt[0] = 0;
}
#define NORM_ROUTER_ONE(name, T, NB, NW) \
    extern "C" __global__ void __launch_bounds__(NW * 32) norm_router_##name##_b##NB##_w##NW(float * x, const float * ya, \
        const float * nw, float * hf, int8_t * hq, float * hd, float eps, const uint8_t * W, float * logits, int * ids, \
        float * wts, unsigned * cnt) { norm_router_impl<T, NB, NW>(x, ya, nw, hf, hq, hd, eps, W, logits, ids, wts, cnt); }
#define NORM_ROUTER(name, T) \
    NORM_ROUTER_ONE(name, T, 1, 4) NORM_ROUTER_ONE(name, T, 2, 4) NORM_ROUTER_ONE(name, T, 3, 4) NORM_ROUTER_ONE(name, T, 4, 4) \
    NORM_ROUTER_ONE(name, T, 5, 4) NORM_ROUTER_ONE(name, T, 1, 8) NORM_ROUTER_ONE(name, T, 2, 8) NORM_ROUTER_ONE(name, T, 3, 8) \
    NORM_ROUTER_ONE(name, T, 4, 8) NORM_ROUTER_ONE(name, T, 5, 8)
XTX_FOR_FLOAT_TYPES(NORM_ROUTER)

// ---------------------------------------------------------------- Opt 2: end-of-layer MoE combine + next norm + ab GEMV
// ONE launch replaces resid_norm(_b) (na = 9: x += sum_k wts[k] * y_k over the 8 routed rows and the shared-expert row)
// + the next GDN layer's F32/BF16 ssm_alpha/ssm_beta GEMV (NROWS = 64 rows x 2048, input = the normed hf).
// grid (NROWS / 16, B) x 256: blockIdx.y = token (each token is exactly the batch-1 arithmetic of resid_norm_impl<9> /
// resid_norm_b_impl<9> and gemv_f32_impl<T, 16, 4>), x read by every workgroup of the token and written by the last
// one to finish (ticket counter cnt[token], reset by it); hf/hq/hd slices written by all workgroups.
// Routed rows of token t: ya + (t*8 + k)*D (k < 8), shared row ysh + t*D, weights wts + t*9.
template <class T, int NROWS>
static __device__ __forceinline__ void norm9_gemv_impl(float * __restrict__ x, const float * __restrict__ ya,
        const float * __restrict__ ysh, const float * __restrict__ wts, const float * __restrict__ nw, float * __restrict__ hf,
        int8_t * __restrict__ hq, float * __restrict__ hd, float eps, const uint8_t * __restrict__ W, float * __restrict__ out,
        unsigned * cnt) {
    constexpr int NW = 8, ST = D_EMBD + D_EMBD / 8;
    __shared__ __attribute__((aligned(16))) float hs[ST];
    __shared__ float red[8];
    __shared__ bool last;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5, tk = blockIdx.y;
    x += (long long) tk * D_EMBD;
    float w[9];
    const float * src[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        w[k] = wts[tk * 9 + k];
        src[k] = k < 8 ? ya + ((long long) tk * 8 + k) * D_EMBD : ysh + (long long) tk * D_EMBD;
    }
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        float a = x[i];
#pragma unroll
        for (int k = 0; k < 9; ++k) a += w[k] * src[k][i];
        v[r] = a;
        ss += a * a;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    float sm = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sm += red[i];
    const float sc = 1.f / sqrtf(sm / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 8; ++r) { const int i = t + 256 * r; hs[lds_pad(i)] = v[r] * sc * nw[i]; }
    __syncthreads();
    {   // f32-activation GEMV rows (gemv_f32_impl<T, 16, 4> lane mapping and order)
        const int row = (blockIdx.x * NW + wave) * 2 + lane / 16, sub = lane % 16;
        const uint8_t * wr = W + (long long) row * (D_EMBD / T::QK) * T::BYTES;
        float acc = 0.f;
        if (row < NROWS) {
            for (int g = sub; g < D_EMBD / 32; g += 16) {
                float o[32];
                T::deq(wr + g * T::BYTES, 0, o);
                const float4 * x4 = (const float4 *)(hs + lds_pad(32 * g));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 q = x4[i];
                    acc += o[4*i] * q.x + o[4*i + 1] * q.y + o[4*i + 2] * q.z + o[4*i + 3] * q.w;
                }
            }
        }
        acc += xshf<8>(acc); acc += xshf<4>(acc); acc += xshf<2>(acc); acc += xshf<1>(acc);   // reduce_row<16>
        if (sub == 0 && row < NROWS) out[tk * NROWS + row] = acc;
    }
    // hf / hq / hd of this token: units of 32 values spread over the workgroups of the token
    for (int u = blockIdx.x * NW + wave; u < D_EMBD / 32; u += gridDim.x * NW) {
        const int i = u * 32 + lane;
        const float y = hs[lds_pad(i)];
        hf[(long long) tk * D_EMBD + i] = y;
        wave_quant(y, hq, hd, tk * D_EMBD + i);
    }
    __syncthreads();
    if (t == 0) { __threadfence(); last = atomicAdd(cnt + tk, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!last) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) x[t + 256 * r] = v[r];   // v = the residual (this workgroup's own copy, same bits)
    if (t == 0) cnt[tk] = 0;
}
#define NORM9_GEMV(name, T) \
    extern "C" __global__ void __launch_bounds__(256) norm9_ab_##name(float * x, const float * ya, const float * ysh, \
        const float * wts, const float * nw, float * hf, int8_t * hq, float * hd, float eps, const uint8_t * W, float * out, \
        unsigned * cnt) { norm9_gemv_impl<T, 64>(x, ya, ysh, wts, nw, hf, hq, hd, eps, W, out, cnt); }
XTX_FOR_FLOAT_TYPES(NORM9_GEMV)

// MTP input of B rows (grid B x 256): e = token_embd row of tok[t]; h = (t == 0 ? h0 : hrows[t-1]) (h0 == null: zeros);
// x = [rmsnorm(e) * enorm | rmsnorm(h) * hnorm] (4096) -> q8 (xq/xd, row stride 4096) and/or f16 (x16), as the
// concat input of nextn.eh_proj (llama.cpp qwen35moe graph_mtp).
template <class T>
static __device__ __forceinline__ void mtp_in_impl(const uint8_t * W, const int * tok, const float * h0, const float * hrows,
        const float * enw, const float * hnw, float eps, int8_t * xq, float * xd, _Float16 * x16) {
    __shared__ float se[D_EMBD];
    __shared__ float red[16];
    const int t = threadIdx.x, tk = blockIdx.x, lane = t & 31, wave = t >> 5;
    // Opt 2: the h row is loaded before the embedding row is decoded (independent), and both block sums share one
    // barrier round (same lane-0 wave sums, added in wave order as block_sum: bit-identical)
    const float * hp = tk == 0 ? h0 : hrows + (long long)(tk - 1) * D_EMBD;
    float ev[8], hv[8], se2 = 0.f, sh2 = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) hv[r] = hp ? hp[t + 256 * r] : 0.f;
    if (t < 64) {
        const uint8_t * row = W + (long long) tok[tk] * (D_EMBD / T::QK) * T::BYTES;
        float o[32];
        T::deq(row + (t * 32 / T::QK) * T::BYTES, (t * 32 % T::QK) / 32, o);
#pragma unroll
        for (int i = 0; i < 32; ++i) se[t * 32 + i] = o[i];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = t + 256 * r;
        ev[r] = se[i];
        se2 += ev[r] * ev[r]; sh2 += hv[r] * hv[r];
    }
    se2 = warp_sum(se2); sh2 = warp_sum(sh2);
    if (lane == 0) { red[wave] = se2; red[8 + wave] = sh2; }
    __syncthreads();
    se2 = 0.f; sh2 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { se2 += red[i]; sh2 += red[8 + i]; }
    const float es = 1.f / sqrtf(se2 / D_EMBD + eps), hs = 1.f / sqrtf(sh2 / D_EMBD + eps);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int i = t + 256 * r;
        const float y = r < 8 ? ev[r] * es * enw[i] : hv[r - 8] * hs * hnw[i - D_EMBD];
        const long long o = (long long) tk * 2 * D_EMBD + i;
        if (x16) x16[o] = (_Float16) y;
        if (xq) wave_quant(y, xq, xd, (int) o);
    }
}
extern "C" __global__ void __launch_bounds__(256) mtp_in_q6_k(const uint8_t * W, const int * tok, const float * h0, const float * hrows,
        const float * enw, const float * hnw, float eps, int8_t * xq, float * xd, _Float16 * x16) { mtp_in_impl<T_Q6_K>(W, tok, h0, hrows, enw, hnw, eps, xq, xd, x16); }
extern "C" __global__ void __launch_bounds__(256) mtp_in_q8_0(const uint8_t * W, const int * tok, const float * h0, const float * hrows,
        const float * enw, const float * hnw, float eps, int8_t * xq, float * xd, _Float16 * x16) { mtp_in_impl<T_Q8_0>(W, tok, h0, hrows, enw, hnw, eps, xq, xd, x16); }

// copy n floats (grid 1 x 256); optional i32 scalar copy (*di = *si)
extern "C" __global__ void __launch_bounds__(256) copy_f(const float * __restrict__ src, float * __restrict__ dst, int n,
        const int * __restrict__ si, int * __restrict__ di) {
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = src[i];
    if (threadIdx.x == 0 && si) di[0] = si[0];
}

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

// end of a speculative round (grid 1 x 256): pending_h = h rows[n]; history += vt[0..n]; vt[0] = st[n];
// pos += n+1, dpos = pos (draft position), par ^= 1
extern "C" __global__ void __launch_bounds__(256) spec_finish(const float * __restrict__ hrows, float * __restrict__ pend,
        int * __restrict__ vt, const int * __restrict__ st, const int * __restrict__ nacc, int * __restrict__ pos,
        int * __restrict__ dpos, int * __restrict__ par, int * __restrict__ hist, int hmask) {
    const int n = nacc[0];
    for (int i = threadIdx.x; i < D_EMBD; i += 256) pend[i] = hrows[(long long) n * D_EMBD + i];
    __syncthreads();
    if (threadIdx.x == 0) {
        int hc = hist[hmask + 1];
        for (int i = 0; i <= n; ++i) { hist[hc & hmask] = vt[i]; ++hc; }
        hist[hmask + 1] = hc;
        vt[0] = st[n];
        pos[0] += n + 1;
        dpos[0] = pos[0];
        par[0] ^= 1;
    }
}

// grammar mask (tool-call grammar, rare path): logits of tokens whose bit is clear -> -inf. grid ceil(n/256) x 256
extern "C" __global__ void __launch_bounds__(256) mask_logits(float * __restrict__ x, const unsigned * __restrict__ bits, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n && !((bits[i >> 5] >> (i & 31)) & 1u)) x[i] = -INFINITY;
}

// forced continuation (acceptance measurement on a given text, e.g. llama.cpp's own greedy output): the target samples of
// a round are replaced by the given tokens, st[r] = fseq[pos + r + 1 - fbase] (clamped to the last one), so the drafts
// are scored against that text and the sequence follows it. 1 thread.
extern "C" __global__ void force_st(int * __restrict__ st, int B, const int * __restrict__ fseq, int nf, int fbase,
        const int * __restrict__ pos) {
    if (threadIdx.x != 0) return;
    for (int r = 0; r < B; ++r) { const int i = pos[0] + r + 1 - fbase; st[r] = fseq[i < 0 ? 0 : (i >= nf ? nf - 1 : i)]; }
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

// Opt 9 pf-bench: one workgroup busy for `ticks` of wall_clock64 (100 MHz) (a latency-bound kernel that leaves
// DRAM and the other CUs idle)
extern "C" __global__ void xtx_spin(long long ticks, int * out) {
    const long long t0 = wall_clock64();
    long long t = t0;
    while (t - t0 < ticks) t = wall_clock64();
    if (threadIdx.x == 0 && t == 0) out[0] = 1;
}
