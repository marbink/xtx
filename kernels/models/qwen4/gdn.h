// Gated DeltaNet verify / replay of the decode path (moved from kernels/model.h in P1 step 1.2, unchanged): gdn_replay and
// gdn_bw_impl (instantiated by gdn_bw_q4* in q4.hip). Needs kernels/lib/wave.h and D_EMBD; included by kernels/model.h.
#pragma once

// ---------------------------------------------------------------- Gated DeltaNet layout (gdn_bw_impl, gdn_replay)
// qkvz: [q 16x128 | k 16x128 | v 32x128 | z 32x128] (attn_qkv rows then attn_gate rows), ab: [alpha 32 | beta 32].
// Conv state: a ring of 8 columns per channel (conv[slot][8192], slot = position & 7); token at position p uses slots
// p-3..p-1 and writes its input to slot p&7, which no workgroup of this step reads, so the 32 workgroups need no
// ordering. 8 slots (not 4) so that a speculative verify batch of up to 5 tokens can be rolled back by position alone.
// State: two slots per layer (state + par*slot_stride is the current one), see gdn_bw_impl / gdn_replay (MTP verify).
// State: state[h][j][i] = S[i][j] (llama.cpp layout: row j = column j of S). v head h uses q/k head h % 16.
// Output: gated RMSNorm(o_h) * silu(z_h) -> f32 out and q8 (4 groups of 32 per head).

// Gated DeltaNet over a verify batch of B tokens (semantics of gdn_bw_impl; the Qwen3.6 kernels gdn_step / gdn_b are
// removed): per token the batch-1 arithmetic; conv inputs inside the batch come from the batch rows (qkvz stride 12288, ab stride 64),
// older ones from the ring (8 slots), and each token's input is stored to ring slot (pos0+t)&7 (B + 3 <= 8, so no
// slot read by this launch is written). The state stays in registers across the tokens: read from slot par, the
// state after the last token written to slot 1-par (the base slot is kept for gdn_replay). sav[(t*32+h)*258 ..] =
// normalised k (128), v (128), decay, beta of each token: the operands of the state update, for the replay.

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
