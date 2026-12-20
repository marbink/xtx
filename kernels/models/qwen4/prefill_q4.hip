// Qwen4 prefill kernels (gfx1100) that are not GEMM and not attention: the hc mixer up GEMM + mix, swiglu, MoE routing and
// token grouping, Gated DeltaNet prefill, and the f16-input copies (XTX_Q4_F16EPI). Semantics follow llama.cpp
// src/models/qwen35moe.cpp + delta-net-base.cpp (MIT, (c) the ggml authors) like the decode kernels in model.h; the Gated
// DeltaNet prefill is the exact sequential recurrence of the decode step (not llama.cpp's chunked form), parallel over heads
// and state rows. Built with -mllvm -amdgpu-use-amdgpu-trackers (kernels/build.list), as prefill.hip before P5 step 5.3.
#include "lib/gemm.h"

// Qwen4 prefill hc mixer, up GEMM + mix in one kernel (docs/QWEN4.md 21): the up GEMM of gemm_impl<T_Q8_0, 64> over the
// weight rows s * 2048 + d0 + j (stream s = N column group wn of the tile, d0 = blockIdx.y * 32, j < 32) instead of 128
// consecutive rows, so a tile holds the 4 streams' gates of 32 positions; same per-output WMMA chain over K = 256 (the
// row choice only selects B columns), i.e. the gates of q4b_mix bit for bit, kept in LDS instead of the f32 gate buffer.
// Epilogue = q4b_mix's expression per (token, d): mixed = (1/4) sum_s R_s[d] sc_s nw_s[d] sigmoid(gate_s[d]) -> mf / m16.
// W: Q8_0 [8192][256]; X = lo16 [M][256] f16; R [M][8192]; scs [M][4]; nw [8192]; mf [M][2048]; m16 [M][2048].
// grid (ceil(M / 64), 2048 / 32) x 256. Accesses: W rows < 8192, X rows < M (others zero), R / scs / mf / m16 rows
// r0 + t < M only, d < 2048; LDS Ws 128 x GLDK, Xs 64 x GLDK, G 64 x 129.
extern "C" __global__ void __launch_bounds__(256) q4b_up_mix(const uint8_t * __restrict__ W, const _Float16 * __restrict__ X,
        const float * __restrict__ R, const float * __restrict__ scs, const float * __restrict__ nw, float * __restrict__ mf,
        _Float16 * __restrict__ m16, int M) {
    typedef T_Q8_0 T;
    constexpr int BM = 64, BN = 128, TM = BM / 32, K = 256, DE = 2048, NS = 4, GLD = BN + 1;
    __shared__ __attribute__((aligned(16))) _Float16 Ws[BN * GLDK];
    __shared__ __attribute__((aligned(16))) _Float16 Xs[BM * GLDK];
    __shared__ float G[BM * GLD];
    const int r0 = blockIdx.x * BM, nr = min(BM, M - r0);
    const int d0 = blockIdx.y * 32;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    constexpr long long rowbytes = (long long)(K / T::QK) * T::BYTES;
    constexpr int GPB = T::QK / 32;
    const int wr = tid >> 1, wg = tid & 1;
    const uint8_t * wrow = W + (long long)((wr >> 5) * DE + d0 + (wr & 31)) * rowbytes;
    constexpr int XV = BM * 8 / 256;
    const _Float16 * xp[XV];
    int xo[XV];
#pragma unroll
    for (int v = 0; v < XV; ++v) {
        const int idx = tid * XV + v, r = idx >> 3, c = idx & 7;
        xo[v] = r * GLDK + c * 8;
        xp[v] = r < nr ? X + (long long)(r0 + r) * K + c * 8 : nullptr;
    }
    const int wm = wave >> 2, wn = wave & 3;
    f32x8 acc[TM][2];
#pragma unroll
    for (int i = 0; i < TM; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }
    for (int k0 = 0; k0 < K; k0 += GBK) {
        float o[32];
        const int kg = k0 / 32 + wg;
        T::deq(wrow + (kg / GPB) * T::BYTES, kg % GPB, o);
        uint4 xv[XV];
#pragma unroll
        for (int v = 0; v < XV; ++v) xv[v] = xp[v] ? *(const uint4 *)(xp[v] + k0) : make_uint4(0, 0, 0, 0);
        __syncthreads();
        {
            _Float16 * dst = Ws + wr * GLDK + wg * 32;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                h16x8 hv;
#pragma unroll
                for (int i = 0; i < 8; ++i) hv[i] = (_Float16) o[8 * j + i];
                *(h16x8 *)(dst + 8 * j) = hv;
            }
        }
#pragma unroll
        for (int v = 0; v < XV; ++v) *(uint4 *)(Xs + xo[v]) = xv[v];
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < GBK; kk += 16) {
            h16x16 a[TM], b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) b[j] = *(const h16x16 *)(Ws + (wn * 32 + j * 16 + (lane & 15)) * GLDK + kk);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if ((wm * TM + i) * 16 >= nr) break;
                a[i] = *(const h16x16 *)(Xs + (wm * TM * 16 + i * 16 + (lane & 15)) * GLDK + kk);
#pragma unroll
                for (int j = 0; j < 2; ++j) acc[i][j] = wmma(a[i], b[j], acc[i][j]);
            }
        }
    }
    // gates -> LDS: G[t][s * 32 + j] = gate of token r0 + t, stream s, position d0 + j
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v)
                G[(wm * TM * 16 + i * 16 + 2 * v + (lane >> 4)) * GLD + wn * 32 + j * 16 + (lane & 15)] = acc[i][j][v];
    __syncthreads();
    for (int e = tid; e < BM * 32; e += 256) {
        const int tl = e >> 5, dl = e & 31;
        if (tl >= nr) break;
        const long long t = r0 + tl;
        const int d = d0 + dl;
        const float * Rt = R + t * (NS * DE);
        const float * gt = G + tl * GLD + dl;
        float m = Rt[d] * scs[t * NS] * nw[d] * sigm(gt[0]);
#pragma unroll
        for (int s = 1; s < NS; ++s) m += Rt[s * DE + d] * scs[t * NS + s] * nw[s * DE + d] * sigm(gt[s * 32]);
        m *= 1.f / NS;
        mf[t * DE + d] = m;
        m16[t * DE + d] = (_Float16) m;
    }
}

// ---------------------------------------------------------------- batched elementwise

// swiglu: rows of [gate 512 | up 512] (f32) -> f16 [512]. grid (R, 2) x 256; nrows from *nrp if given (MoE: T*8)
extern "C" __global__ void __launch_bounds__(256) swiglu_b(const float * __restrict__ gu, _Float16 * __restrict__ out) {
    const int r = blockIdx.x, i = blockIdx.y * 256 + threadIdx.x;
    const float * src = gu + (long long) r * 1024;
    out[(long long) r * 512 + i] = (_Float16)(silu(src[i]) * src[512 + i]);
}

// ---------------------------------------------------------------- MoE routing and token grouping
// per token: softmax over 256 router logits, top-8 (ties: lower index), weights / sum (clamped like llama.cpp);
// wts[t][8] = sigmoid(shared gate logit). Router rows have 257 logits (stride ld). grid T x 256.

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
        for (int w = 1; w < 8; ++w) if (p[w] > v) { v = p[w]; idx = 32 * w + lane; }   // ties: lower index (w ascending)
        amax_xor<16>(v, idx); amax_xor<8>(v, idx); amax_xor<4>(v, idx); amax_xor<2>(v, idx); amax_xor<1>(v, idx);
        svk[k] = v; sik[k] = idx;
#pragma unroll
        for (int w = 0; w < 8; ++w) if (32 * w + lane == idx) p[w] = -INFINITY;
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
// T tokens (router rows stride ld), one wave per token, 8 per workgroup: grid ceil(T/8) x 256
extern "C" __global__ void __launch_bounds__(256) moe_route_b(const float * __restrict__ logits, int ld, int * __restrict__ ids,
        float * __restrict__ wts, int T) {
    const int tk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (tk >= T) return;
    route_wave(logits + (long long) tk * ld, ids + tk * 8, wts + tk * 9);
}

// grouping: counts[256] (zeroed by the host) <- number of (token, slot) pairs per expert
extern "C" __global__ void __launch_bounds__(256) moe_count(const int * __restrict__ ids, int n, int * __restrict__ counts) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&counts[ids[i]], 1);
}
// one workgroup: exclusive scan of counts -> cursor (start row of each expert), and the GEMM tile list:
// tiles[3i..] = (expert, first row, rows) for row tiles of bm rows, ntiles[0] = number of tiles
// (counts are reset to 0 for the next use, so the host zeroes them only once)
extern "C" __global__ void __launch_bounds__(256) moe_scan(int * __restrict__ counts, int * __restrict__ cursor,
        int * __restrict__ tiles, int * __restrict__ ntiles, int bm) {
    __shared__ int sc[256], st[256];
    const int e = threadIdx.x;
    const int c = counts[e];
    counts[e] = 0;
    sc[e] = c; st[e] = (c + bm - 1) / bm;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {   // inclusive Hillis-Steele scans
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a; st[e] += b;
        __syncthreads();
    }
    const int row0 = sc[e] - c, nt = (c + bm - 1) / bm, t0 = st[e] - nt;
    cursor[e] = row0;
    for (int i = 0; i < nt; ++i) {
        tiles[3 * (t0 + i)] = e; tiles[3 * (t0 + i) + 1] = row0 + i * bm; tiles[3 * (t0 + i) + 2] = min(bm, c - i * bm);
    }
    if (e == 255) ntiles[0] = st[255];
}
// scatter: pair i = (token i/8, slot i%8) gets a row of its expert's group; sorted_tok[row] = token, pos_of[i] = row
extern "C" __global__ void __launch_bounds__(256) moe_scatter(const int * __restrict__ ids, int n, int * __restrict__ cursor,
        int * __restrict__ sorted_tok, int * __restrict__ pos_of) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const int r = atomicAdd(&cursor[ids[i]], 1);
    sorted_tok[r] = i >> 3;
    pos_of[i] = r;
}

// ---------------------------------------------------------------- Gated DeltaNet prefill
// store the last (up to 3) inputs of the batch into the conv ring (after the batch conv). grid 32 x 256
extern "C" __global__ void __launch_bounds__(256) gdn_ring_b(const float * __restrict__ qkvz, int ld, float * __restrict__ ring,
        const int * __restrict__ posp, int T) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int pos0 = posp[0];
    for (int d = 1; d <= 3 && d <= T; ++d) ring[((pos0 + T - d) & 15) * 8192 + c] = qkvz[(long long)(T - d) * ld + c];
}
// gdn_ring_b over an f16 qkvz (XTX_Q4_F16EPI bit 1): the ring keeps f32 (the f16 values, exactly)
extern "C" __global__ void __launch_bounds__(256) gdn_ring_b_h(const _Float16 * __restrict__ qkvz, int ld, float * __restrict__ ring,
        const int * __restrict__ posp, int T) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int pos0 = posp[0];
    for (int d = 1; d <= 3 && d <= T; ++d) ring[((pos0 + T - d) & 15) * 8192 + c] = (float) qkvz[(long long)(T - d) * ld + c];
}
// fused conv + silu + L2 norm + gates, one wave per task. Per token 20 waves (block of 640 threads): waves 0..15 =
// k head kh (q and k channels, 4 each per lane: conv, silu, L2-normalise, k.q; lanes 0/1 also compute decay and beta of
// v heads kh and kh+16); waves 16..19 = 1024 v channels each (conv + silu). Outputs qn/kn [T][16][128], kq [T][16],
// v [T][4096], eg/beta [T][32]. Conv inputs before the batch come from the ring (slot = position & 7).
static __device__ __forceinline__ float conv4(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, int pos0, int t, int c) {
    const float4 w = *(const float4 *)(convw + c * 4);
    const float wv[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 3 + d;
        acc += (tt >= 0 ? qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c]) * wv[d];
    }
    return silu(acc);
}
extern "C" __global__ void __launch_bounds__(640) gdn_pre_b(const float * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta, float eps) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = posp[0];
    if (w < 16) {
        const int kh = w;
        float qv[4], kv[4];
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            qv[i] = conv4(qkvz, ld, ring, convw, pos0, t, kh * 128 + d);
            kv[i] = conv4(qkvz, ld, ring, convw, pos0, t, 2048 + kh * 128 + d);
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
    } else {
        const int c0 = (w - 16) * 1024;
        for (int i = lane; i < 1024; i += 32) vout[(long long) t * 4096 + c0 + i] = conv4(qkvz, ld, ring, convw, pos0, t, 4096 + c0 + i);
    }
}
// gdn_pre_b over an f16 qkvz (XTX_Q4_F16EPI bit 1): a copy with the f16 values widened to f32 (same arithmetic)
static __device__ __forceinline__ float conv4h(const _Float16 * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, int pos0, int t, int c) {
    const float4 w = *(const float4 *)(convw + c * 4);
    const float wv[4] = {w.x, w.y, w.z, w.w};
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const int tt = t - 3 + d;
        acc += (tt >= 0 ? (float) qkvz[(long long) tt * ld + c] : ring[((pos0 + tt) & 15) * 8192 + c]) * wv[d];
    }
    return silu(acc);
}
extern "C" __global__ void __launch_bounds__(640) gdn_pre_b_h(const _Float16 * __restrict__ qkvz, int ld, const float * __restrict__ ring,
        const float * __restrict__ convw, const int * __restrict__ posp, const float * __restrict__ ab, int ldab,
        const float * __restrict__ dt_bias, const float * __restrict__ ssm_a, float * __restrict__ qn, float * __restrict__ kn,
        float * __restrict__ kq, float * __restrict__ vout, float * __restrict__ eg, float * __restrict__ beta, float eps) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = posp[0];
    if (w < 16) {
        const int kh = w;
        float qv[4], kv[4];
        float qs = 0.f, ks = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + 32 * i;
            qv[i] = conv4h(qkvz, ld, ring, convw, pos0, t, kh * 128 + d);
            kv[i] = conv4h(qkvz, ld, ring, convw, pos0, t, 2048 + kh * 128 + d);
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
    } else {
        const int c0 = (w - 16) * 1024;
        for (int i = lane; i < 1024; i += 32) vout[(long long) t * 4096 + c0 + i] = conv4h(qkvz, ld, ring, convw, pos0, t, 4096 + c0 + i);
    }
}
// sequential delta rule over the batch. grid (32 v heads, 4 row blocks) x 256: thread -> state row j = 32*blockIdx.y +
// tid/8 (column j of S), 16 consecutive i values (tid%8). state[h][j][i] f32 as in the decode kernel.
// o[t][h][j] = (eg*S_j.q + delta*(k.q)) / sqrt(128) with delta = (v_j - eg*S_j.k) * beta, S_j <- eg*S_j + delta*k.
// Software pipelined: the operands of token t+1 are loaded (second register set, loop unrolled by 2) while token t
// is computed, so the per-token latency is the arithmetic, not the L2 round trip.
struct GOps { float4 k[4], q[4]; float v, g, b, kq; };
static __device__ __forceinline__ void gdn_ld(GOps & r, const float * qn, const float * kn, const float * kq, const float * v,
        const float * eg, const float * beta, int t, int h, int kh, int j, int sub) {
    const float4 * kp = (const float4 *)(kn + ((long long) t * 16 + kh) * 128 + sub * 16);
    const float4 * qp = (const float4 *)(qn + ((long long) t * 16 + kh) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) { r.k[i] = kp[i]; r.q[i] = qp[i]; }
    r.v = v[(long long) t * 4096 + h * 128 + j];
    r.g = eg[t * 32 + h]; r.b = beta[t * 32 + h]; r.kq = kq[t * 16 + kh];
}
static __device__ __forceinline__ float gdn_tok(const GOps & r, float * s) {
    const float * k = (const float *) r.k; const float * q = (const float *) r.q;
    float pk[4] = {}, pq[4] = {};   // 4 independent partial sums: shorter dependency chain
#pragma unroll
    for (int i = 0; i < 16; ++i) { pk[i & 3] += s[i] * k[i]; pq[i & 3] += s[i] * q[i]; }
    float dk = (pk[0] + pk[1]) + (pk[2] + pk[3]), dq = (pq[0] + pq[1]) + (pq[2] + pq[3]);
    dk += xshf<1>(dk); dq += xshf<1>(dq); dk += xshf<2>(dk); dq += xshf<2>(dq); dk += xshf<4>(dk); dq += xshf<4>(dq);
    const float delta = (r.v - r.g * dk) * r.b;
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = r.g * s[i] + k[i] * delta;
    return (r.g * dq + delta * r.kq) * 0.08838834764831845f; // 1/sqrt(128)
}
extern "C" __global__ void __launch_bounds__(256) gdn_scan_b(const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ kq, const float * __restrict__ v, const float * __restrict__ eg, const float * __restrict__ beta,
        float * __restrict__ state, const int * __restrict__ par, long long slot_stride, int T, float * __restrict__ o) {
    const int h = blockIdx.x, kh = h % 16, tid = threadIdx.x;
    state += par[0] * slot_stride;
    const int j = blockIdx.y * 32 + (tid >> 3), sub = tid & 7;
    float * st = state + ((long long) h * 128 + j) * 128 + sub * 16;
    float s[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const float4 x = ((const float4 *) st)[i]; s[4*i] = x.x; s[4*i+1] = x.y; s[4*i+2] = x.z; s[4*i+3] = x.w; }
    GOps ra, rb;
    gdn_ld(ra, qn, kn, kq, v, eg, beta, 0, h, kh, j, sub);
    for (int t = 0; t < T; t += 2) {
        if (t + 1 < T) gdn_ld(rb, qn, kn, kq, v, eg, beta, t + 1, h, kh, j, sub);
        const float oa = gdn_tok(ra, s);
        if (sub == 0) o[((long long) t * 32 + h) * 128 + j] = oa;
        if (t + 1 >= T) break;
        if (t + 2 < T) gdn_ld(ra, qn, kn, kq, v, eg, beta, t + 2, h, kh, j, sub);
        const float ob = gdn_tok(rb, s);
        if (sub == 0) o[((long long)(t + 1) * 32 + h) * 128 + j] = ob;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) ((float4 *) st)[i] = make_float4(s[4*i], s[4*i+1], s[4*i+2], s[4*i+3]);
}
// ---------------------------------------------------------------------------------------------------------------
// Chunked ("WY") gated delta rule on WMMA f16 (default for batches of >= 64 tokens, XTX_GDN_CHUNK=0 selects gdn_scan_b; NOT bit-identical to gdn_scan_b: f16 operands,
// another summation order). Same arguments and launch as gdn_scan_b (grid 32 x 4, 256 threads).
// Chunk of C = 32 tokens, g_t decay, gam_t = prod_{s<=t} g_s (cum = log gam), beta_t, S0 = state at the chunk start:
//   (I + L) D = diag(beta) (V - diag(gam) K S0^T),  L[s][r] = beta_s (gam_s/gam_r) (k_s.k_r)  (r < s)   [d'_s = D row s]
//   O = diag(gam) Q S0^T + M D,                      M[t][s] = (gam_t/gam_s) (q_t.k_s)          (s <= t)
//   S_new = gam_C S0 + sum_s (gam_C/gam_s) d'_s k_s^T
// All ratios are <= 1 (computed as exp(cum_t - cum_s)), so nothing under- or overflows. The block (head h, 32 state rows
// j) keeps its f32 state as WMMA accumulators (wave w owns the 16 columns i of tile w) and a f16 copy in LDS for the two
// state products K S^T and Q S^T. The triangular solve is done in 16 x 16 blocks (f32 inverses of the two diagonal blocks, then WMMA). Tokens beyond T are
// padded with k = q = v = 0, g = 1, beta = 0 (no effect on the state).
#define GC 32
#define GKP 136   // halves per LDS row of K / Q / S (128 + 8: no bank conflicts for the b128 fragment loads)
#define GSP 40    // halves per LDS row of K^T / M / D (32 + 8)
#define GFP 36    // floats per LDS row of the 32 x 32 f32 tiles
extern "C" __global__ void __launch_bounds__(256) gdn_scan_c(const float * __restrict__ qn, const float * __restrict__ kn,
        const float * __restrict__ kq, const float * __restrict__ v, const float * __restrict__ eg, const float * __restrict__ beta,
        float * __restrict__ state, const int * __restrict__ par, long long slot_stride, int T, float * __restrict__ o) {
    __shared__ _Float16 Ks[GC * GKP], Qs[GC * GKP], S16[32 * GKP], M16[GC * GSP], D16[32 * GSP], Dc16[32 * GSP];
    __shared__ float Gk[GC * GFP], Pm[16 * GFP];
    __shared__ float cum[GC], gam[GC], bet[GC], kqs[GC];
    const int h = blockIdx.x, kh = h & 15, jb = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int lc = lane & 15, hf = lane >> 4;
    state += par[0] * slot_stride;
    float * sg = state + ((long long) h * 128 + jb * 32) * 128;      // [32 j][128 i]
    f32x8 as[2];
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            as[jt][e] = sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc];
            S16[(jt * 16 + 2 * e + hf) * GKP + w * 16 + lc] = (_Float16) as[jt][e];
        }
    // global loads of a chunk into registers (a version that issued them one chunk ahead spilled registers and was slower)
    float4 kv[4], qv[4];
    float sg_g = 1.f, sg_b = 0.f, sg_kq = 0.f;
    auto gload = [&](const int c0) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4, t = c0 + s;
            kv[r] = qv[r] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) { kv[r] = *(const float4 *)(kn + ((long long) t * 16 + kh) * 128 + c); qv[r] = *(const float4 *)(qn + ((long long) t * 16 + kh) * 128 + c); }
        }
        const int t = c0 + (tid & 31);
        sg_g = 1.f; sg_b = 0.f; sg_kq = 0.f;
        if (t < T) { sg_g = eg[t * 32 + h]; sg_b = beta[t * 32 + h]; sg_kq = kq[t * 16 + kh]; }
    };
    for (int c0 = 0; c0 < T; c0 += GC) {
        __syncthreads();   // S16 of the last chunk written; every reader of the last chunk's LDS tiles is done
        gload(c0);
        // ---- store the chunk (K, Q as f16, K also transposed, V, scalars, decay prefix sum)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int idx = tid + 256 * r, s = idx >> 5, c = (idx & 31) * 4;
            Ks[s * GKP + c] = (_Float16) kv[r].x; Ks[s * GKP + c + 1] = (_Float16) kv[r].y; Ks[s * GKP + c + 2] = (_Float16) kv[r].z; Ks[s * GKP + c + 3] = (_Float16) kv[r].w;
            Qs[s * GKP + c] = (_Float16) qv[r].x; Qs[s * GKP + c + 1] = (_Float16) qv[r].y; Qs[s * GKP + c + 2] = (_Float16) qv[r].z; Qs[s * GKP + c + 3] = (_Float16) qv[r].w;
        }
        if (tid < 32) {
            float l = logf(fmaxf(sg_g, 1e-30f));
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) { const float x = __shfl_up(l, off, 32); if (lane >= off) l += x; }
            cum[tid] = l; gam[tid] = expf(l); bet[tid] = sg_b; kqs[tid] = sg_kq;
        }
        __syncthreads();
        // ---- products with WMMA: jobs 0-3 K K^T (-> L, f32), 4-7 Q K^T (-> M, f16), 8-11 K S^T (-> rhs), 12-15 Q S^T (R, kept in
        // registers by waves 4-7). rhs[s][j] = beta_s (v_sj - gam_s (K S^T)[s][j]); the rows s < 16 also go to D16[j][s] (f16).
        f32x8 R = {};
        for (int job = w; job < 16; job += 8) {
            const int kind = job >> 2, tl = job & 3, tt = tl >> 1, tj = tl & 1;
            const _Float16 * Ap = ((kind & 1) ? Qs : Ks) + (tt * 16 + lc) * GKP;
            const _Float16 * Bp = (kind < 2 ? Ks : S16) + (tj * 16 + lc) * GKP;
            f32x8 acc = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) acc = wmma(frag_x16f(Ap + ks * 16), frag_x16f(Bp + ks * 16), acc);
            if (kind == 3) { R = acc; continue; }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = tt * 16 + 2 * e + hf, c = tj * 16 + lc;
                if (kind == 0) Gk[t * GFP + c] = c < t ? bet[t] * expf(cum[t] - cum[c]) * acc[e] : 0.f;
                else if (kind == 1) M16[t * GSP + c] = (_Float16)(c < t ? expf(cum[t] - cum[c]) * acc[e] : c == t ? kqs[t] : 0.f);
                else {
                    const float vx = c0 + t < T ? v[(long long)(c0 + t) * 4096 + h * 128 + jb * 32 + c] : 0.f;
                    const float rhs = bet[t] * (vx - gam[t] * acc[e]);
                    if (t >= 16) Pm[(t - 16) * GFP + c] = rhs;
                    if (t < 16) D16[c * GSP + t] = (_Float16) rhs;
                }
            }
        }
        __syncthreads();
        // ---- (I + L) D = rhs in 16 x 16 blocks: D1 = T11 rhs1, D2 = T22 (rhs2 - L21 D1), T = the inverses of the two diagonal
        // blocks (f32 forward substitution, wave 0: lane = (block, column)); Ln = -L21 as f16 (in the dead Ks tile), T in the dead Qs tile
        _Float16 * const Tm = Qs, * const Ln = Qs + GC * GSP;
        if (w == 0) {
            const int b0 = (lane >> 4) * 16, cc = lane & 15;
            float t[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float a0 = r == cc ? 1.f : 0.f, a1 = 0.f;
#pragma unroll
                for (int q = 0; q < r; q += 2) { a0 -= Gk[(b0 + r) * GFP + b0 + q] * t[q]; if (q + 1 < r) a1 -= Gk[(b0 + r) * GFP + b0 + q + 1] * t[q + 1]; }
                t[r] = a0 + a1;
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) Tm[(b0 + r) * GSP + b0 + cc] = (_Float16) t[r];
        } else {
            for (int idx = tid - 32; idx < 256; idx += 224) Ln[(16 + (idx >> 4)) * GSP + (idx & 15)] = (_Float16)(-Gk[(16 + (idx >> 4)) * GFP + (idx & 15)]);
        }
        __syncthreads();
        const float gC = cum[GC - 1];
        if (w < 2) {                                  // D1 = T11 rhs1
            f32x8 d = {};
            d = wmma(frag_x16f(Tm + lc * GSP), frag_x16f(D16 + (w * 16 + lc) * GSP), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int sr = 2 * e + hf, j = w * 16 + lc;
                D16[j * GSP + sr] = (_Float16) d[e];
                Dc16[j * GSP + sr] = (_Float16)(expf(gC - cum[sr]) * d[e]);
            }
        }
        __syncthreads();
        if (w >= 2 && w < 4) {                        // rhs2 - L21 D1
            const int jt = w - 2;
            f32x8 d;
#pragma unroll
            for (int e = 0; e < 8; ++e) d[e] = Pm[(2 * e + hf) * GFP + jt * 16 + lc];
            d = wmma(frag_x16f(Ln + (16 + lc) * GSP), frag_x16f(D16 + (jt * 16 + lc) * GSP), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) D16[(jt * 16 + lc) * GSP + 16 + 2 * e + hf] = (_Float16) d[e];
        }
        __syncthreads();
        if (w >= 2 && w < 4) {                        // D2 = T22 (rhs2 - L21 D1)
            const int jt = w - 2;
            f32x8 d = {};
            d = wmma(frag_x16f(Tm + (16 + lc) * GSP + 16), frag_x16f(D16 + (jt * 16 + lc) * GSP + 16), d);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int sr = 16 + 2 * e + hf, j = jt * 16 + lc;
                D16[j * GSP + sr] = (_Float16) d[e];
                Dc16[j * GSP + sr] = (_Float16)(expf(gC - cum[sr]) * d[e]);
            }
        }
        __syncthreads();
        // ---- outputs (waves 4-7: tile tl = w - 4) and the state update (every wave: columns i of tile w, both j tiles)
        if (w >= 4) {
            const int tl = w - 4, tt = tl >> 1, tj = tl & 1;
            f32x8 oo = R;
#pragma unroll
            for (int e = 0; e < 8; ++e) oo[e] = R[e] * gam[tt * 16 + 2 * e + hf];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                oo = wmma(frag_x16f(M16 + (tt * 16 + lc) * GSP + ks * 16), frag_x16f(D16 + (tj * 16 + lc) * GSP + ks * 16), oo);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = c0 + tt * 16 + 2 * e + hf;
                if (t < T) o[((long long) t * 32 + h) * 128 + jb * 32 + tj * 16 + lc] = oo[e] * 0.08838834764831845f;
            }
        }
        {
            const float gCm = gam[GC - 1];
            h16x16 kt[2];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int k = 0; k < 16; ++k) kt[ks][k] = Ks[(ks * 16 + k) * GKP + w * 16 + lc];
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                f32x8 a = as[jt];
#pragma unroll
                for (int e = 0; e < 8; ++e) a[e] *= gCm;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks)
                    a = wmma(frag_x16f(Dc16 + (jt * 16 + lc) * GSP + ks * 16), kt[ks], a);
                as[jt] = a;
#pragma unroll
                for (int e = 0; e < 8; ++e) S16[(jt * 16 + 2 * e + hf) * GKP + w * 16 + lc] = (_Float16) a[e];
            }
        }
    }
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int e = 0; e < 8; ++e) sg[(jt * 16 + 2 * e + hf) * 128 + w * 16 + lc] = as[jt][e];
}

// ==================================================================== f16 GEMM outputs for DRAM-bound consumers (XTX_Q4_F16EPI, opt-in, NOT bit-identical)
// Copies of the q4.hip prefill kernels (same expressions, same order) that read the GEMM output as f16 instead of f32:
//   bit 1: GDN qkvz projection [T][12288] -> gdn_pre_b_h / gdn_ring_b_h (above) + q4b_gdn_out_h (z)
//   bit 2: hc gate [T][8192] (hc up GEMM) -> q4b_mix4_h
//   bit 4: MoE routed down rows yd [T*8][2048] + shared down ysh [T][2048] -> q4b_hc_pre4w_h
// The only numerical change: each stored value is the f32 GEMM result rounded once to f16 (relative error <= 2^-11).
#define Q4P_D 2048
#define Q4P_HC 4
#define Q4P_LI 384
// = q4b_gdn_out with z from an f16 qkvz. grid ceil(T*32/8) x 256
extern "C" __global__ void __launch_bounds__(256) q4b_gdn_out_h(const float * __restrict__ o, const _Float16 * __restrict__ qkvz, int ld,
        const float * __restrict__ normw, _Float16 * __restrict__ out, float eps, int T) {
    const int u = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= T * 32) return;
    const int t = u >> 5, h = u & 31;
    const float4 ov = *(const float4 *)(o + (long long) u * 128 + lane * 4);
    const float ss = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float r = 1.f / sqrtf(ss / 128 + eps);
    const h2v z01 = *(const h2v *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4);
    const h2v z23 = *(const h2v *)(qkvz + (long long) t * ld + 8192 + h * 128 + lane * 4 + 2);
    const float4 z = make_float4((float) z01[0], (float) z01[1], (float) z23[0], (float) z23[1]);
    const float4 nw = *(const float4 *)(normw + lane * 4);
    _Float16 * dst = out + (long long) t * 4096 + h * 128 + lane * 4;
    dst[0] = (_Float16)(ov.x * r * nw.x * sigm(z.x)); dst[1] = (_Float16)(ov.y * r * nw.y * sigm(z.y));
    dst[2] = (_Float16)(ov.z * r * nw.z * sigm(z.z)); dst[3] = (_Float16)(ov.w * r * nw.w * sigm(z.w));
}
// = q4b_mix4 with an f16 gate. grid T x 256
extern "C" __global__ void __launch_bounds__(256) q4b_mix4_h(const float * __restrict__ R, const float * __restrict__ scs,
        const float * __restrict__ nw, const _Float16 * __restrict__ gate, float * __restrict__ mf, _Float16 * __restrict__ m16) {
    const int t = blockIdx.x;
    const float * Rt = R + (long long) t * Q4P_HC * Q4P_D;
    const _Float16 * gt = gate + (long long) t * Q4P_HC * Q4P_D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 256 + threadIdx.x;
        float m = Rt[d] * scs[t * Q4P_HC] * nw[d] * sigm((float) gt[d]);
#pragma unroll
        for (int s = 1; s < Q4P_HC; ++s) m += Rt[s * Q4P_D + d] * scs[t * Q4P_HC + s] * nw[s * Q4P_D + d] * sigm((float) gt[s * Q4P_D + d]);
        m *= 1.f / Q4P_HC;
        mf[(long long) t * Q4P_D + d] = m;
        m16[(long long) t * Q4P_D + d] = (_Float16) m;
    }
}
// = q4b_hc_pre4w with f16 yd / ysh (mode 9 reads them; modes 0 / 1 as q4b_hc_pre4w). grid T x 1024
extern "C" __global__ void __launch_bounds__(1024) q4b_hc_pre4w_h(float * __restrict__ R, int mode, const float * __restrict__ ya,
        const _Float16 * __restrict__ yd, const int * __restrict__ pos_of, const float * __restrict__ wts, const _Float16 * __restrict__ ysh,
        const float * __restrict__ li, const float * __restrict__ nw, float * __restrict__ scs, _Float16 * __restrict__ xn16, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, s = threadIdx.x >> 8, tid = threadIdx.x & 255;
    float * Rs = R + (long long) t * Q4P_HC * Q4P_D + s * Q4P_D;
    int po[8]; float wk[9];
    if (mode == 9) {
#pragma unroll
        for (int k = 0; k < 8; ++k) { po[k] = pos_of[t * 8 + k]; wk[k] = wts[t * 9 + k]; }
        wk[8] = wts[t * 9 + 8];
    }
    const float ws = mode != 0 && li ? 2.f * sigm(li[(long long) t * Q4P_LI + 256 + s] * (1.f / Q4P_HC)) : 1.f;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = tid + 256 * r;
        float a = Rs[i];
        if (mode == 1) a += ya[(long long) t * Q4P_D + i] * ws;
        else if (mode == 9) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) o += wk[k] * (float) yd[(long long) po[k] * Q4P_D + i];
            o += wk[8] * (float) ysh[(long long) t * Q4P_D + i];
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
    const float sc = 1.f / sqrtf(sum / Q4P_D + eps);
    if (tid == 0) scs[t * Q4P_HC + s] = sc;
    if (!xn16) return;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int i = s * Q4P_D + tid + 256 * r;
        xn16[(long long) t * Q4P_HC * Q4P_D + i] = (_Float16)(v[r] * sc * nw[i]);
    }
}
