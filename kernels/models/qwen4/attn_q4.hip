// Qwen4 attention kernels (gfx1100): the templates of lib/attn.h instantiated at head dim 256 and 16 query heads, under the
// names the host loads (fattn_*, fdw_*, fdx_*, fdxs_*, fdq_*, attn_merge*), plus the batched attention prep (Q/K RMSNorm, RoPE,
// KV store). Built with -mllvm -amdgpu-use-amdgpu-trackers (kernels/build.list), as prefill.hip before P5 step 5.3.
#include "lib/attn.h"

#define FATTN_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fattn_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
        int jlo, int jhi, int cont, float * plh) { \
        fattn_impl<KQ, VQ, false, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh); } \
    extern "C" __global__ void __launch_bounds__(128) fattn_##name##_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
        int jlo, int jhi, int cont, float * plh) { \
        fattn_impl<KQ, VQ, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh); }
FATTN_KERNEL(hh, false, false)
FATTN_KERNEL(qh, true, false)
FATTN_KERNEL(hq, false, true)
FATTN_KERNEL(qq, true, true)
FATTN_KERNEL(hp, false, 2)
FATTN_KERNEL(qp, true, 2)
// Qwen4 QSA prefill: f16 caches, the per-token pool bitmask (qmask rows of qnw words)
extern "C" __global__ void __launch_bounds__(128) fattn_qsa(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) {
    fattn_impl<false, false, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw);
}
// XTX_Q4_FATTN_PT variants of the hot pass (f16 caches): tile-outer QK loop, full-row fragment loads, both
#define FATTN_QSA_HOT(name, PTV, FRV) \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<false, false, false, false, true, PTV, FRV>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); }
FATTN_QSA_HOT(pt, true, false)
FATTN_QSA_HOT(fr, false, true)
FATTN_QSA_HOT(ptfr, true, true)
extern "C" __global__ void __launch_bounds__(128) fattn_qsa_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) {
    fattn_impl<false, false, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw);
}
// q8_0 K and / or V caches (OPT-14b): the same kernels over the q8_0 layout of the cache
#define FATTN_QSA_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<KQ, VQ, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); } \
    extern "C" __global__ void __launch_bounds__(128) fattn_qsa_t_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml, \
            int jlo, int jhi, int cont, float * plh, const unsigned * qmask, int qnw) { \
        fattn_impl<KQ, VQ, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh, qmask, qnw); }
FATTN_QSA_KERNEL(qh, true, false)
FATTN_QSA_KERNEL(hq, false, true)
FATTN_QSA_KERNEL(qq, true, true)
FATTN_QSA_KERNEL(hp, false, 2)
FATTN_QSA_KERNEL(qp, true, 2)
// chunked pass over f16 tiles (q8_0 prefill through the f16 scratch): key range [jlo, jhi) only (cont unused); the
// partial results of chunks > 0 are folded into the running ones by attn_acc
extern "C" __global__ void __launch_bounds__(128) fattn_chunk(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh) {
    fattn_impl<false, false, true, false>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh);
}
extern "C" __global__ void __launch_bounds__(128) fattn_chunk_t(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml,
        int jlo, int jhi, int cont, float * plh) {
    fattn_impl<false, false, true, true>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml, jlo, jhi, cont, plh);
}

// WMMA decode / verify attention (fdw): T (1..5) query tokens at positions pos0.., the fattn wave structure, but ONE token
// per wave: a wave owns the 8 q heads of one kv head for one token (WMMA columns 0..7; columns 8..15 unused) and one key
// split. Split semantics per token exactly as a 1-token call: span_t = fa_span(pos0+t+1, nsplit), split sp covers keys
// [sp*span_t, ..) up to the token's position; results in the per-token layout po + t*nsplit*16*256, pml + t*nsplit*16*2.
// With P = 0 the WMMA result still depended on the V values of masked keys (measured, as for v_dot2 in M4), so in the key
// tile holding the token's position the keys past it are zeroed in the V operand, and tiles entirely past it are skipped:
// a token's result never depends on cache contents past its position (stale entries in a 1-token call, the newer verify
// tokens in a batch), and every token's arithmetic is that of a 1-token call: batch-1 decode and the MTP verify batch are
// bit-identical (tools/check_kvq.py ident). Workgroup: 4 waves = cw tokens x (4/cw) splits; grid (ceil(T/cw), 2, nsplit*cw/4).
#define FDW_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdw_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int cw, int nsplit, float * po, float * pml) { \
        fdw_impl<KQ, VQ>(q, kc, vc, hsk, hsv, ctx, T, posp, cw, nsplit, po, pml); }
FDW_KERNEL(hh, false, false)
FDW_KERNEL(qh, true, false)
FDW_KERNEL(hq, false, true)
FDW_KERNEL(qq, true, true)
#define FDX_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdx_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, int T, const int * posp, int nsplit, float * po, float * pml, \
        const uint4 * pf, long long pf16) { \
        fdx_impl<KQ, VQ>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, 0, 0, 0, nullptr, 0, pf, pf16); }
FDX_KERNEL(hh, false, false)
// MTP verify, f16 caches: token t over its own scratch (kc + t kts, vc + t vts bytes) at position posp[t pst]. grid (T, 2, nsplit)
extern "C" __global__ void __launch_bounds__(128) fdxs_hh(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, long long kts, long long vts, int nsplit, float * po,
        float * pml, const uint4 * pf, long long pf16) {
    fdx_impl<false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, kts, vts, nullptr, 0, pf, pf16); }
// MTP verify straight over the layer's caches through the selection lists (no gather launch): grid (T, 2, nsplit)
extern "C" __global__ void __launch_bounds__(128) fdxs_sel_hh(const _Float16 * q, const uint8_t * kc, const uint8_t * vc,
        long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, const int * sel, int sels, int nsplit, float * po,
        float * pml, const uint4 * pf, long long pf16) {
    fdx_impl<false, false, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, 0, 0, sel, sels, pf, pf16); }
#define FDXS_SEL_KERNEL(name, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(128) fdxs_sel_##name(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
            long long hsk, long long hsv, int ctx, int T, const int * posp, int pst, const int * sel, int sels, int nsplit, float * po, \
            float * pml, const uint4 * pf, long long pf16) { \
        fdx_impl<KQ, VQ, false, true>(q, kc, vc, hsk, hsv, ctx, T, posp, nsplit, po, pml, pst, 0, 0, sel, sels, pf, pf16); }
FDXS_SEL_KERNEL(qh, true, false)
FDXS_SEL_KERNEL(hq, false, true)
FDXS_SEL_KERNEL(qq, true, true)
FDXS_SEL_KERNEL(hp, false, 2)
FDXS_SEL_KERNEL(qp, true, 2)
FDX_KERNEL(qh, true, false)
FDX_KERNEL(hq, false, true)
FDX_KERNEL(qq, true, true)
FDX_KERNEL(hp, false, 2)
FDX_KERNEL(qp, true, 2)
#define FDQ_KERNEL(name, NT, KQ, VQ) \
    extern "C" __global__ void __launch_bounds__(256) fdq_##name##_##NT(const _Float16 * q, const uint8_t * kc, const uint8_t * vc, \
        long long hsk, long long hsv, int ctx, const int * posp, int nsplit, float * po, float * pml) { \
        fdq_impl<NT, KQ, VQ>(q, kc, vc, hsk, hsv, ctx, posp, nsplit, po, pml); }
#define FDQ_ALL(NT) FDQ_KERNEL(hh, NT, false, false) FDQ_KERNEL(qh, NT, true, false) FDQ_KERNEL(hq, NT, false, true) FDQ_KERNEL(qq, NT, true, true)
FDQ_ALL(1) FDQ_ALL(2) FDQ_ALL(3) FDQ_ALL(4) FDQ_ALL(5)

extern "C" __global__ void __launch_bounds__(256) attn_merge2(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, int T, const int * __restrict__ posp, const float * __restrict__ gate, int ldg, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, int vrot) {
    const int t = blockIdx.y;
    merge_impl(po, pml, nsplit, T, t, posp[0] + T, gate, ldg, vrot, outf, out16, outq, outd, (long long) t * 4096 + blockIdx.x * 256 + threadIdx.x);
}
// verify batch over per-token QSA scratch (fdxs layout = fdq layout): token t = blockIdx.y, key count posp[t pst] + 1
// (pst = 0: posp[0] + t + 1, as attn_merge_b), gate row t (stride ldg), output row t
extern "C" __global__ void __launch_bounds__(256) attn_merge_bs(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, const int * __restrict__ posp, int pst, const float * __restrict__ gate, int ldg, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, int vrot) {
    const int t = blockIdx.y;
    const int total = pst ? posp[(long long) t * pst] + 1 : posp[0] + t + 1;
    merge_impl(po + (long long) t * nsplit * 16 * 256, pml + (long long) t * nsplit * 16 * 2, nsplit, 1, 0, total,
               gate + (long long) t * ldg, ldg, vrot, outf, out16, outq, outd, (long long) t * 4096 + blockIdx.x * 256 + threadIdx.x);
}

// ---------------------------------------------------------------- batched attention prep (Q/K RMSNorm, RoPE, KV store)
// qkv rows (stride ld): [Qfull 16 x (q 256 | gate 256) | K 2 x 256 | V 2 x 256]. grid (18, T) x 256: blocks 0..15 q heads
// -> q16 [t][h][256] scaled by qscale; 16..17 kv heads -> K / V caches at position pos0 + t (format flags kq8 / vq8,
// head strides hsk / hsv bytes). krot: K and q rotated by H_256 (only with kq8); vrot: V rotated by H_64 per 64 dims.
extern "C" __global__ void __launch_bounds__(256) attn_prep_b(const float * __restrict__ qkv, int ld, const float * __restrict__ qnw,
        const float * __restrict__ knw, uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, const int * __restrict__ posp,
        int ctx, _Float16 * __restrict__ q16, float qscale, float eps, float theta_scale, int n_rot, long long hsk, long long hsv,
        int kq8, int vq8, int krot, int vrot) {
    constexpr int D = 256, NH = 16;
    __shared__ float sx[D];
    __shared__ float red[32];
    __shared__ float shr[D];
    const int hb = blockIdx.x, tk = blockIdx.y, t = threadIdx.x;
    const int pos = posp[0] + tk;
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
    if (krot) r = fwht<256>(r, shr);
    if (isq) {
        q16[((long long) tk * NH + hb) * D + t] = (_Float16)(r * qscale);
    } else {
        const int kv = hb - NH;
        uint8_t * kh = kc + kv * hsk;
        if (kq8) q8_store(r, (int8_t *) kh + k_off(pos, t), (_Float16 *)(kh + (long long) ctx * 256) + pos * 8 + (t >> 5));
        else ((_Float16 *) kh)[k_off(pos, t)] = (_Float16) r;
        float v = row[NH * 2 * D + 2 * D + kv * D + t];
        if (vrot) v = fwht<64>(v, shr);
        uint8_t * vh = vc + kv * hsv;
        if (vq8 == 2) q4_store_v(v, vh, pos, t, ctx);
        else if (vq8) q8_store(v, (int8_t *) vh + v_off(pos, t), (_Float16 *)(vh + (long long) ctx * 256) + v_sc_off(pos, t));
        else ((_Float16 *) vh)[v_off(pos, t)] = (_Float16) v;
    }
}

