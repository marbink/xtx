// Qwen4-35B-A3B (GGUF arch qwen4exp) decode kernels: hyper-connection residual streams + mixers, PLE block, the
// sigmoid-gated Gated DeltaNet variant. Everything else (GEMVs, attention, MoE routing / activation, argmax) is shared
// with Qwen3.6 (kernels/model.hip, prefill.hip, gemv.hip). Semantics: llama.cpp src/models/qwen4exp.cpp (MIT, (c) the
// ggml authors), see docs/QWEN4.md section 2. One token per launch (the layer-major prefill calls these per token too).
// Layouts: residual R = [4 streams][2048] f32; norm weights [4][2048] (gamma already folded to 1 + w by the converter).
#include "model.hip"

#define HC 4
#define HC_D (HC * D_EMBD)

// ---------------------------------------------------------------- embedding: R = 4 copies of token_embd[tok] (IQ4_NL)
extern "C" __global__ void __launch_bounds__(64) q4_embed(const uint8_t * __restrict__ W, const int * __restrict__ tok,
        float * __restrict__ R) {
    const int g = threadIdx.x;
    const uint8_t * row = W + (long long) tok[0] * (D_EMBD / 32) * T_IQ4_NL::BYTES;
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

// ---------------------------------------------------------------- small helpers
// *dst = *src (token id to host-mapped memory at the end of a decode step; position copies of the layer-major prefill)
extern "C" __global__ void q4_copy_i32(const int * __restrict__ src, int * __restrict__ dst) { if (threadIdx.x == 0) dst[0] = src[0]; }
