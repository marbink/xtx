// Flash attention templates (prefill and decode) and the KV cache helpers. Split out of prefill.hip in P5 step 5.3,
// unchanged. Templates and static device functions only (no kernel): models/<m>/attn_*.hip includes this header and
// instantiates the kernels under its own names.
// Shape assumption of these templates: head dim 256 and 16 query heads (GQA 8:1 over 2 kv heads) are literals in the code, as
// before the split. A model with other shapes needs these literals turned into template parameters (and the code hash of the
// first model checked again).
#pragma once
#include "lib/qtypes.h"
#include "lib/wmma.h"

// ---------------------------------------------------------------- flash attention (prefill and decode), GQA 8:1, D = 256
// KV cache formats (per layer, per kv head; K and V buffers are separate and each has its own format):
//  f16 : 16x16 tiles of f16, tile (key/16, dim/16) at ((key/16)*16 + dim/16) * 256 elements; K tiles row = key,
//        column = dim; V tiles transposed (row = dim, column = key). A WMMA fragment is 512 contiguous bytes.
//        Head stride ctx*512 bytes.
//  q8_0: llama.cpp q8_0 block semantics (32 consecutive dims of ONE key, f16 scale d = amax/127, q = roundf(x/d)), in an
//        xtx layout: int8 values in the same 16x16 tile geometry (256 bytes per tile), ctx*256 bytes, followed by the
//        f16 scales: K ks[key*8 + dim/32], V vs[(dim/32)*ctx + key]. Head stride ctx*272 bytes.
// Optional Hadamard rotation (llama.cpp >= 2026 default for quantised caches, llama-kv-cache.cpp attn_rot): K and Q are
// multiplied by the orthonormal Walsh-Hadamard matrix H_256 (whole head) when K is q8_0, V by H_64 per 64 dims when V is
// q8_0 and the attention output by H_64 again (H^2 = I) before the output gate.
#define QLD 264
// Pool-contiguous 4-key K / V cache layout: 1024 elements per 4-key pool (f16: 2048 B, q8: 1024 B),
// eliminating 4x V-tile and 16x V-scale HBM bandwidth amplification under QSA sparse pool selection.
static __device__ __forceinline__ long long k_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((j & 3) << 4) + (d & 15); }
static __device__ __forceinline__ long long v_off(int j, int d) { return ((long long)(j >> 2) << 10) + ((d >> 4) << 6) + ((d & 15) << 2) + (j & 3); }
static __device__ __forceinline__ long long v_sc_off(int j, int d) { return ((long long)(j >> 2) << 5) + ((d >> 5) << 2) + (j & 3); }
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
// 4 signed int8 (one dword) -> two half2 (exact): (q ^ 0x80) = q + 128 is placed in the mantissa of 1024.0 (0x6400),
// then 1152 is subtracted (all values are integers <= 2048: exact in f16)
static __device__ __forceinline__ void i8x4_to_h(uint32_t x, h2 & a, h2 & b) {
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t lo = __builtin_amdgcn_perm(0x64646464u, y, 0x04010400u);   // bytes [y0, 0x64, y1, 0x64]
    const uint32_t hi = __builtin_amdgcn_perm(0x64646464u, y, 0x04030402u);   // bytes [y2, 0x64, y3, 0x64]
    const h2 off = {(_Float16) 1152.f, (_Float16) 1152.f};
    a = __builtin_bit_cast(h2, lo) - off;
    b = __builtin_bit_cast(h2, hi) - off;
}
// 8 int8 (uint2) * per-element f16 scales (uint4, 8 halves) or one scale -> 8 halves (uint4); each product is the
// correctly rounded f16 of q*d (as llama.cpp's f16 dequantisation)
static __device__ __forceinline__ uint4 deq8(uint2 q, uint4 sc) {
    h2 a, b, c, d;
    i8x4_to_h(q.x, a, b); i8x4_to_h(q.y, c, d);
    uint4 r;
    r.x = __builtin_bit_cast(uint32_t, a * __builtin_bit_cast(h2, sc.x));
    r.y = __builtin_bit_cast(uint32_t, b * __builtin_bit_cast(h2, sc.y));
    r.z = __builtin_bit_cast(uint32_t, c * __builtin_bit_cast(h2, sc.z));
    r.w = __builtin_bit_cast(uint32_t, d * __builtin_bit_cast(h2, sc.w));
    return r;
}
static __device__ __forceinline__ uint4 deq8s(uint2 q, _Float16 s) {
    const uint32_t s2 = __builtin_bit_cast(uint32_t, h2{s, s});
    return deq8(q, make_uint4(s2, s2, s2, s2));
}
// 8 q4 values (uint32, nibble i = key i, stored n = q + 8) * per-element f16 scales (uint4) -> 8 halves: (n - 8) * d, correctly rounded f16
static __device__ __forceinline__ uint4 deq4(uint32_t q, uint4 sc) {
    uint32_t r[4];
    const uint32_t s[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b = (q >> (8 * p)) & 0xffu;
        const h2 v = h2{(_Float16)((int)(b & 15u) - 8), (_Float16)((int)(b >> 4) - 8)};
        r[p] = __builtin_bit_cast(uint32_t, v * __builtin_bit_cast(h2, s[p]));
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}
// K fragment (rows = 16 keys of key tile kt, columns = dims of dim tile dt) of a q8_0 K cache (head base kc, ctx)
static __device__ __forceinline__ h16x16 frag_k8(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    const int pk = kt * 4 + (col >> 2), ki = col & 3;
    const uint2 q = *(const uint2 *)(kc + ((long long) pk << 10) + (dt << 6) + (ki << 4) + hi * 8);
    const _Float16 s = ((const _Float16 *)(kc + (long long) ctx * 256))[(kt * 16 + col) * 8 + (dt >> 1)];
    return frag_mine(deq8s(q, s), hi);
}
// V^T fragment (rows = 16 dims of dim tile dt, columns = 16 keys of key tile kt) of a q8_0 V cache
static __device__ __forceinline__ h16x16 frag_v8(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    const int pA = kt * 4 + 2 * hi, pB = pA + 1;
    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
    const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + ((dt >> 1) << 2));
    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + ((dt >> 1) << 2));
    return frag_mine(deq8(make_uint2(pa, pb), make_uint4(sa.x, sa.y, sbv.x, sbv.y)), hi);
}
template <bool Q8>
static __device__ __forceinline__ h16x16 frag_k(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (Q8) return frag_k8(kc, ctx, kt, dt, col, hi);
    else return frag_x16((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4), hi);
}
// OPT-14b q4 V cache: tile (16 keys x 16 dims) = 128 bytes, dim row (d & 15) = 8 bytes = 16 keys as nibbles (key j & 15 in byte
// (j & 15) / 2, low nibble first); scales as q8_0 (halves [dim group][ctx]) at vc + ctx * 128
static __device__ __forceinline__ h16x16 frag_v4(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    const uint32_t q = *(const uint32_t *)(vc + ((long long)(kt * 16 + dt) << 7) + col * 8 + hi * 4);
    const uint4 s = *(const uint4 *)((const _Float16 *)(vc + (long long) ctx * 128) + (long long)(dt >> 1) * ctx + kt * 16 + hi * 8);
    return frag_mine(deq4(q, s), hi);
}
template <int VT>
static __device__ __forceinline__ h16x16 frag_v(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (VT == 2) return frag_v4(vc, ctx, kt, dt, col, hi);
    else if constexpr (VT == 1) return frag_v8(vc, ctx, kt, dt, col, hi);
    else {
        const int pA = kt * 4 + 2 * hi, pB = pA + 1;
        const uint2 pa = *(const uint2 *)((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
        const uint2 pb = *(const uint2 *)((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
        return frag_mine(make_uint4(pa.x, pa.y, pb.x, pb.y), hi);
    }
}
// FR: f16 caches read with full-row loads (XTX_Q4_FATTN_PT bit 1)
template <bool Q8, bool FR>
static __device__ __forceinline__ h16x16 frag_k2(const uint8_t * kc, int ctx, int kt, int dt, int col, int hi) {
    if constexpr (FR && !Q8) return frag_x16f((const _Float16 *) kc + ((long long)(kt * 4 + (col >> 2)) << 10) + (dt << 6) + ((col & 3) << 4));
    else return frag_k<Q8>(kc, ctx, kt, dt, col, hi);
}
template <int VT, bool FR>
static __device__ __forceinline__ h16x16 frag_v2(const uint8_t * vc, int ctx, int kt, int dt, int col, int hi) {
    return frag_v<VT>(vc, ctx, kt, dt, col, hi);
}
// V^T fragment with the keys (columns, 0..15) past r zeroed
static __device__ __forceinline__ h16x16 vmask(h16x16 a, int r) {
    struct U8 { uint4 x, y; } u = __builtin_bit_cast(U8, a);
    uint32_t * d = (uint32_t *) &u;
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = 2 * i > r ? 0u : (2 * i + 1 > r ? d[i] & 0xFFFFu : d[i]);
    return __builtin_bit_cast(h16x16, u);
}
// keys per split: a multiple of 64; splits past the last key are skipped (fattn) and not merged
static __device__ __forceinline__ int fa_span(int total, int nsplit) {
    int span = (total + nsplit - 1) / nsplit;
    span = (span + 63) & ~63;
    return span;
}
// q: f16 [T][16][256], already scaled by 1/sqrt(256) (and rotated when K is). kc / vc: K and V caches of the layer,
// head stride hsk / hsv bytes. Token t of the batch sits at position pos0 + t and sees keys 0..pos0+t.
// A wave owns 16 query columns = 2 tokens x the 8 q heads of kv head blockIdx.y, and a key range (split). It computes
// S^T = K Q^T (keys as WMMA rows, so each lane holds 8 keys of one column and the softmax statistics are per lane),
// then O^T += V^T P^T, with O^T (256 x 16, f32) in 128 VGPRs. q8_0 caches are dequantised to f16 per fragment.
// Work split: wave w of workgroup (bx, kv, bz): column tile bx*cw + w%cw, split bz*(4/cw) + w/cw.
// Outputs per split: po[((sp*T + t)*16 + h)*256 + d] (unnormalised), pml[..*2] = (max, sum).
// Keys are processed in blocks of 64; ctx must be a multiple of 64 (keys past the end are masked).
// one 64-key block of fattn_impl (QK^T, mask, online softmax, PV); MASKED: the Opt 10 per-token V masking (see there)
// QSA (Qwen4 prefill): qm = per-token pool bitmask row of the lane's token (null: none); keys of unselected complete pools
// (pool j / 4 < nvis = (pcol + 1) / 4 with its bit clear) are masked like keys past the position
static __device__ __forceinline__ bool qsa_keep(const unsigned * __restrict__ qm, int pcol, int j) {
    const int g = j >> 2;
    return g >= ((pcol + 1) >> 2) || ((qm[g >> 5] >> (g & 31)) & 1u);
}
template <bool KQ, int VQ, bool MASKED, bool QM = false>
static __device__ __forceinline__ void fa_block(const int jb, const _Float16 * __restrict__ qrow, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, const int ctx, const int col, const int hi, const int pcol, const int j1, const int lastA,
        const int lastB, f32x8 (&o)[16], float & m, float & l, const unsigned * __restrict__ qm = nullptr) {
            f32x8 s[4];
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
#pragma unroll 8
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    const h16x16 a = frag_k<KQ>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
            // mask + online softmax (column = lane's query; rows = keys jb + pt*16 + 2v + hi); QM: qsa_keep from the
            // block's 16 pool bits (jb % 64 == 0: one mask word; pool of key j = jb / 4 + 4 pt + v / 2)
            const int tailp = (pcol + 1) >> 2;
            const unsigned bits = QM ? (qm[(jb >> 2) >> 5] >> ((jb >> 2) & 31)) & 0xffffu : 0u;
            float mx = -INFINITY;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int j = jb + pt * 16 + 2 * v + hi;
                    if (j > pcol || j >= j1) s[pt][v] = -INFINITY;
                    if constexpr (QM) { if (j <= pcol && !((j >> 2) >= tailp || ((bits >> (4 * pt + v / 2)) & 1u))) s[pt][v] = -INFINITY; }
                    mx = fmaxf(mx, s[pt][v]);
                }
            mx = fmaxf(mx, xshf<16>(mx));
            const float mn = fmaxf(m, mx);
            const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
            float ls = 0.f;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt)
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                    s[pt][v] = pv;
                    ls += pv;
                }
            l = l * corr + ls;
            m = mn;
            // exact: o * 1.0 = o, so the rescale is skipped when no lane's running maximum moved (wave-uniform)
            if (!__all(corr == 1.f))
#pragma unroll
            for (int i = 0; i < 16; ++i) o[i] *= corr;
        if constexpr (!MASKED) {
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                h16x16 b;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const float other = xshf<16>(s[pt][v]);
                    b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                    b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
                }
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const h16x16 a = frag_v<VQ>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                    o[dt] = wmma(a, b, o[dt]);
                }
            }
        } else {
            // per token: its own P columns (the other token's zeroed) times V with the rows past it zeroed (not unrolled:
            // this cold code must not raise the register pressure of the hot loop)
#pragma unroll 1
            for (int pt = 0; pt < 4; ++pt) {
                const int tb = jb + pt * 16;
#pragma unroll 1
                for (int tk = 0; tk < 2; ++tk) {
                    const int r = min((tk ? lastB : lastA) - tb, 15);
                    if (r < 0) continue;
                    const bool mine = (col >> 3) == tk;
                    h16x16 b;
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const float other = xshf<16>(s[pt][v]);
                        b[2 * v] = mine ? (_Float16)(hi ? other : s[pt][v]) : (_Float16) 0.f;
                        b[2 * v + 1] = mine ? (_Float16)(hi ? s[pt][v] : other) : (_Float16) 0.f;
                    }
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        const h16x16 a = frag_v<VQ>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                        o[dt] = wmma(vmask(a, r), b, o[dt]);
                    }
                }
            }
        }
    }
template <bool KQ, int VQ, bool CH, bool TAIL, bool QM = false, bool PT = false, bool FR = false>
static __device__ __forceinline__ void fattn_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int cw,
        int nsplit, float * __restrict__ po, float * __restrict__ pml, int jlo, int jhi, int cont, float * __restrict__ plh,
        const unsigned * __restrict__ qmask = nullptr, int qnw = 0) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // QM (QSA prefill): the workgroups are launched from the last token tile to the first (the tiles with the most keys first), so
    // the short tiles fill the tail; which workgroup computes which tile does not change any arithmetic
    const int bx = QM ? (int) gridDim.x - 1 - (int) blockIdx.x : (int) blockIdx.x;
    const int ct = bx * cw + w % cw, sp = blockIdx.z * (4 / cw) + w / cw, kv = blockIdx.y;
    const int nct = (T + 1) / 2;
    const int pos0 = posp[0];
    const int total = pos0 + T;
    const int span = fa_span(total, nsplit);
    const int nkeys = pos0 + min(T, ct * 2 + 2);           // keys needed by the last token of the tile
    // CH: [jlo, jhi) = key chunk of a chunked pass (q8_0 caches dequantised chunk by chunk into an f16 scratch)
    const int j0 = CH ? max(sp * span, jlo) : sp * span, j1 = CH ? min(min(nkeys, sp * span + span), jhi) : min(nkeys, j0 + span);
    if (ct >= nct || sp >= nsplit || (j0 >= total && sp > 0)) return;   // no block-wide synchronisation below
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int tcol = ct * 2 + (col >> 3);
    const int hcol = kv * 8 + (col & 7);
    const int pcol = tcol < T ? pos0 + tcol : -1;
    // Q fragment rows straight from global memory (row = column of S^T): token tcol (clamped), head hcol
    const _Float16 * qrow = q + ((long long) min(tcol, T - 1) * 16 + hcol) * 256;
    const unsigned * qm = QM ? qmask + (long long) min(tcol, T - 1) * qnw : nullptr;
    // Opt 10: exact per-token masking (see fa_block) in two passes. Hot pass (TAIL false): the unchanged code over the
    // key blocks entirely <= the pair's first token (lastA); it stores its exact running state (o, m and the per-lane-half
    // sums l: hi = 0 in pml, hi = 1 in plh). Tail pass: continues from that state over the 1-2 remaining blocks with the
    // masked code and stores the result. A block takes the same arithmetic in either pass (a plain tile and the masked
    // path agree bit for bit per column), so where the pass boundary falls (it depends on the pair mate) does not matter.
    const int lastA = __builtin_amdgcn_readfirstlane(min(pos0 + ct * 2, j1 - 1));
    const int lastB = __builtin_amdgcn_readfirstlane(ct * 2 + 1 < T ? min(pos0 + ct * 2 + 1, j1 - 1) : -1);
    const int jh = __builtin_amdgcn_readfirstlane(max(j0, min(j1, ((lastA + 1) >> 6) << 6)));   // end of the hot blocks
    f32x8 o[16];
    float m = -INFINITY, l = 0.f;
    if constexpr (TAIL) {
        float * pob = po + (((long long) sp * T + min(tcol, T - 1)) * 16 + hcol) * 256;
        float * pm = pml + (((long long) sp * T + min(tcol, T - 1)) * 16 + hcol) * 2;
        float * plp = plh + ((long long) sp * T + min(tcol, T - 1)) * 16 + hcol;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) o[dt][v] = tcol < T ? pob[dt * 16 + 2 * v + hi] : 0.f;
        if (tcol < T) { m = pm[0]; l = hi ? plp[0] : pm[1]; }
        for (int jb = jh; jb < j1; jb += 64) fa_block<KQ, VQ, true, QM>(jb, qrow, kc, vc, ctx, col, hi, pcol, j1, lastA, lastB, o, m, l, qm);
        l += xshf<16>(l);
        if (tcol >= T) return;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
        if (hi == 0) { pm[0] = m; pm[1] = l; }
        return;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = f32x8{};
    // one 64-key block: bits = the 16 pool bits of the block (QM)
    auto step = [&](const int jb, const unsigned bits) __attribute__((always_inline)) {
        // QM: kp bit pt = some token of the pair keeps a key of the 16-key tile pt (wave-uniform). A tile no token keeps
        // contributes exp(-inf) = 0 to the online softmax: its Q.K and P.V products are skipped (a block with none is
        // skipped whole). need = a superset of the kept tiles: causal and (the tail pool may be in the tile or one of its
        // 4 pools is selected; the pools of a 64-key block are 16 bits of one mask word).
        unsigned kp = 15u;
        const int g0 = jb >> 2, tailp = (pcol + 1) >> 2;
        if constexpr (QM) {
            kp = 0u;
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                const int tb = jb + 16 * pt;
                const bool need = pcol >= tb && (((tb + 15) >> 2) >= tailp || ((bits >> (4 * pt)) & 15u) != 0u);
                if (__any(need)) kp |= 1u << pt;
            }
            if (kp == 0u) return;
        }
        f32x8 s[4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
        // PT: tile-outer QK (a tile skipped by kp costs no accumulator copies); each s[pt] still sums c = 0..15 in the same order
        if constexpr (PT) {
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (!((kp >> pt) & 1u)) continue;        // uniform
#pragma unroll 8
                for (int c = 0; c < 16; ++c) {
                    const h16x16 b = FR ? frag_x16f(qrow + c * 16) : frag_x16(qrow + c * 16, hi);
                    const h16x16 a = frag_k2<KQ, FR>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        } else {
#pragma unroll 8
        for (int c = 0; c < 16; ++c) {
            const h16x16 b = FR ? frag_x16f(qrow + c * 16) : frag_x16(qrow + c * 16, hi);
#pragma unroll
            for (int pt = 0; pt < 4; ++pt) {
                if (!((kp >> pt) & 1u)) continue;        // uniform
                const h16x16 a = frag_k2<KQ, FR>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                s[pt] = wmma(a, b, s[pt]);
            }
        }
        }
        // mask + online softmax (column = lane's query; rows = keys jb + pt*16 + 2v + hi)
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            // a tile no token of the pair keeps (kp bit clear, uniform) is masked whole: its exp terms are exactly 0 and its maximum -inf, so the
            // mask, maximum and exponentials are skipped (P of that tile is not used below either)
            if (QM && !((kp >> pt) & 1u)) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = jb + pt * 16 + 2 * v + hi;
                if (j > pcol || j >= j1) s[pt][v] = -INFINITY;
                // qsa_keep from the block's 16 pool bits (g - g0 = 4 pt + v / 2 < 16: the same mask word, no load per key)
                if constexpr (QM) { if (j <= pcol && !((j >> 2) >= tailp || ((bits >> (4 * pt + v / 2)) & 1u))) s[pt][v] = -INFINITY; }
                mx = fmaxf(mx, s[pt][v]);
            }
        }
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = (mn == -INFINITY || mn == m) ? 1.f : expf(m - mn);   // expf(0) = 1 exactly
        float ls = 0.f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (QM && !((kp >> pt) & 1u)) continue;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                s[pt][v] = pv;
                ls += pv;
            }
        }
        l = l * corr + ls;
        m = mn;
        if (!__all(corr == 1.f))
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (!((kp >> pt) & 1u)) continue;            // uniform: P = 0 in the whole tile
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(s[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const h16x16 a = frag_v2<VQ, FR>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                o[dt] = wmma(a, b, o[dt]);
            }
        }
        };
    if constexpr (QM) {
        // OPT-11: the 4096-key chunk's 32 mask words of the pair's two tokens are loaded at once (one load per lane per 4 words, instead of one
        // dependent load per 64-key block), the words with no kept pool in either token are skipped (ctz over the union), blocks in the
        // always-kept tail region (the incomplete-pool tail, near the diagonal) take the original per-block path. The kept blocks are
        // visited in the same ascending order with the same bits, so the arithmetic is unchanged.
        const int jt = max(j0, (((lastA + 1) >> 2) * 4 - 64) & ~63);          // blocks from jt on are not skipped
        const int jskip_end = min(jh, jt);
        const int nwq = qnw;
        const unsigned * qrow_m = qmask + (long long) min(tcol, T - 1) * qnw;
        for (int jc = j0 & ~4095; jc < jskip_end; jc += 4096) {
            const int w0i = (jc >> 7) + 4 * (lane & 7);
            unsigned wk[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) wk[k] = (w0i + k < nwq) ? qrow_m[w0i + k] : 0u;
            // union over the two tokens of the words that hold a kept pool: bit i of M = word i of the chunk
            unsigned M = 0u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned bl = (unsigned) __ballot(wk[k] != 0u);          // bit l: lane l's word k is non-zero
                const unsigned both = (bl | (bl >> 8)) & 0xffu;                // token A lanes 0..7 or token B lanes 8..15
                for (int l = 0; l < 8; ++l) M |= ((both >> l) & 1u) << (4 * l + k);
            }
            M = __builtin_amdgcn_readfirstlane(M);
            while (M) {
                const int i = __builtin_ctz(M); M &= M - 1;
                unsigned v = (i & 3) == 0 ? wk[0] : (i & 3) == 1 ? wk[1] : (i & 3) == 2 ? wk[2] : wk[3];
                const unsigned got = (unsigned) __shfl((int) v, (i >> 2) + (lane & 8), 32);
                for (int h = 0; h < 2; ++h) {
                    const int jb = jc + i * 128 + h * 64;
                    if (jb >= j0 && jb < jskip_end) step(jb, (got >> (16 * h)) & 0xffffu);
                }
            }
        }
        for (int jb = max(jt, j0); jb < jh; jb += 64) {
            const int g0 = jb >> 2;
            step(jb, (qm[g0 >> 5] >> (g0 & 31)) & 0xffffu);
        }
    } else {
        for (int jb = j0; jb < jh; jb += 64) step(jb, 0u);
    }
    if (tcol >= T) return;
    float * pob = po + (((long long) sp * T + tcol) * 16 + hcol) * 256;
    float * pm = pml + (((long long) sp * T + tcol) * 16 + hcol) * 2;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
    if (hi == 0) { pm[0] = m; pm[1] = l; } else plh[((long long) sp * T + tcol) * 16 + hcol] = l;
}
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdw_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp, int cw,
        int nsplit, float * __restrict__ po, float * __restrict__ pml) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x * cw + w % cw, sp = blockIdx.z * (4 / cw) + w / cw, kv = blockIdx.y;
    if (tok >= T || sp >= nsplit) return;                 // no block-wide synchronisation below
    const int pos = posp[0] + tok;                         // the token's position: keys 0..pos
    const int span = fa_span(pos + 1, nsplit);
    const int j0 = sp * span, jend = min(pos + 1, j0 + span);
    if (j0 >= jend) return;                                // a 1-token call writes nothing for such a split
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;
    const _Float16 * qrow = q + ((long long) tok * 16 + hcol) * 256;
    f32x8 o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    for (int jb = j0; jb < jend; jb += 64) {
        f32x8 s[4];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) s[pt] = f32x8{};
        for (int cq = 0; cq < 4; ++cq) {
            uint32_t ksw[4];   // q8_0 K: scales of dim blocks 2cq, 2cq+1 of this lane's key row, per key tile
            if constexpr (KQ) {
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) ksw[pt] = *(const uint32_t *)((const _Float16 *)(kc + (long long) ctx * 256) + (jb + pt * 16 + col) * 8 + 2 * cq);
            }
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int c = cq * 4 + ci;
                const h16x16 b = frag_x16(qrow + c * 16, hi);
#pragma unroll
                for (int pt = 0; pt < 4; ++pt) {
                    h16x16 a;
                    if constexpr (KQ) {
                        const int pk = ((jb >> 4) + pt) * 4 + (col >> 2), ki = col & 3;
                        const uint2 qv = *(const uint2 *)(kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
                        a = frag_mine(deq8s(qv, __builtin_bit_cast(h2, ksw[pt])[ci >> 1]), hi);
                    } else a = frag_k<false>(kc, ctx, (jb >> 4) + pt, c, col, hi);
                    s[pt] = wmma(a, b, s[pt]);
                }
            }
        }
        // mask + online softmax (column = lane's head; rows = keys jb + pt*16 + 2v + hi)
        float mx = -INFINITY;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int j = jb + pt * 16 + 2 * v + hi;
                if (j > pos || !real) s[pt][v] = -INFINITY;
                mx = fmaxf(mx, s[pt][v]);
            }
        mx = fmaxf(mx, xshf<16>(mx));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float ls = 0.f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float pv = mn == -INFINITY ? 0.f : expf(s[pt][v] - mn);
                s[pt][v] = pv;
                ls += pv;
            }
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            const int r = min(pos - (jb + pt * 16), 15);  // last valid key of the tile (wave-uniform; < 0: none)
            h16x16 b;
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float other = xshf<16>(s[pt][v]);
                b[2 * v] = (_Float16)(hi ? other : s[pt][v]);
                b[2 * v + 1] = (_Float16)(hi ? s[pt][v] : other);
            }
#pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                const int pA = ((jb >> 4) + pt) * 4 + 2 * hi, pB = pA + 1;
                uint4 vsc = {};
                if constexpr (VQ) {
                    const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
                    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + (dt2 << 2));
                    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + (dt2 << 2));
                    vsc = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int dt = 2 * dt2 + e;
                    h16x16 a;
                    if constexpr (VQ) {
                        const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                        const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                        a = frag_mine(deq8(make_uint2(pa, pb), vsc), hi);
                    }
                    else a = frag_v<false>(vc, ctx, (jb >> 4) + pt, dt, col, hi);
                    o[dt] = wmma(vmask(a, r), b, o[dt]);   // r = 15: unchanged; r < 0: all zero (adds exactly 0)
                }
            }
        }
    }
    l += xshf<16>(l);
    if (!real) return;
    float * pob = po + (long long) tok * nsplit * 16 * 256 + ((long long) sp * 16 + hcol) * 256;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[dt * 16 + 2 * v + hi] = o[dt][v];
    if (hi == 0) { float * pm = pml + (long long) tok * nsplit * 16 * 2 + ((long long) sp * 16 + hcol) * 2; pm[0] = m; pm[1] = l; }
}

// Opt 9: decode / verify attention with the 4 waves of a workgroup on ONE (token, split) instead of 4 splits. fdw_impl's
// single wave walks its 64-key blocks serially (16 dependent K-load rounds + 64 QK and 64 PV WMMAs per block); at depths
// below 64*nsplit every split holds one block, so the whole kernel is the latency of one wave (measured 10-15 us at depth
// 12, and ~64 us at profiler clocks in the full model with the KV cold in DRAM). Here wave w computes the scores of key
// tile pt = w (all its K fragments loaded up front), the 4 tiles' scores are exchanged through LDS, every wave runs the
// same online-softmax arithmetic on all 64 keys (same operation order per lane as fdw_impl: identical m, l, P), and wave
// w accumulates O for the dim tiles 4w..4w+3 over pt = 0..3 in order (its V fragments loaded at block start). Tiles past
// the token's position are skipped (their scores are -inf in fdw_impl, their V operand all zero: o + 0 = o, and the merge
// cannot see a sign-of-zero difference since it sums onto +0). Same outputs (po, pml) bit for bit; grid (T, 2, nsplit).
// TS (MTP verify over per-token QSA scratch caches, docs/QWEN4.md 22): token tok reads the caches kc + tok kts / vc + tok vts
// (bytes) at position posp[tok * pst]; everything else as TS = false.
// SEL (MTP verify without the gather launch): token tok reads the ORIGINAL caches (kc / vc of the layer, head strides hsk / hsv)
// through its selection list sel + tok sels (sel[0] = group count, groups from sel[2]): compact key j lives in cell
// 4 sel[2 + j / 4] + j % 4, i.e. the cell q4v_kv_gather16 copies to scratch cell j (groups past the list read group 0: those
// keys lie past the token's position and are masked like the stale scratch cells; positions posp[tok pst] as TS).
// Workgroups with blockIdx.x >= T (XTX_Q4_ATTPF; launched only when pf is set): read the weights [pf, pf + 16 pf16) of
// the GEMV that follows the attention (attn_output) once, so that it finds them in the Infinity Cache; they write nothing.
static __device__ __forceinline__ void fdx_pf(const uint4 * __restrict__ pf, long long pf16, int T, float * __restrict__ sink) {
    const long long wg = ((long long) (blockIdx.x - T) * gridDim.y + blockIdx.y) * gridDim.z + blockIdx.z;
    const long long nt = (long long) (gridDim.x - T) * gridDim.y * gridDim.z * blockDim.x;
    unsigned x = 0;
    for (long long i = wg * blockDim.x + threadIdx.x; i < pf16; i += nt) { const uint4 v = pf[i]; x ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (x == 0x9e3779b9u && pf16 < 0) sink[0] = 0.f;   // never true (pf16 >= 0): keeps the loads
}
template <bool KQ, int VQ, bool TS = false, bool SEL = false>
static __device__ __forceinline__ void fdx_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, int T, const int * __restrict__ posp,
        int nsplit, float * __restrict__ po, float * __restrict__ pml, int pst = 0, long long kts = 0, long long vts = 0,
        const int * __restrict__ sel = nullptr, int sels = 0, const uint4 * __restrict__ pf = nullptr, long long pf16 = 0) {
    __shared__ uint4 psh[2][4][16][2];
    __shared__ float msh[2][4][32];
    __shared__ float lsh[2][4][32];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tok = blockIdx.x, sp = blockIdx.z, kv = blockIdx.y;
    if (tok >= T) { if (pf) fdx_pf(pf, pf16, T, pml); return; }   // workgroup-uniform
    if (sp >= nsplit) return;                             // workgroup-uniform
    int pos;
    const int * selt = nullptr; int ng = 0;
    if constexpr (TS) { pos = posp[(long long) tok * pst]; kc += tok * kts; vc += tok * vts; }
    else if constexpr (SEL) { pos = posp[(long long) tok * pst]; selt = sel + (long long) tok * sels; ng = selt[0]; }
    else pos = posp[0] + tok;
    const int span = fa_span(pos + 1, nsplit);
    const int j0 = sp * span, jend = min(pos + 1, j0 + span);
    if (j0 >= jend) return;                                // workgroup-uniform
    kc += kv * hsk; vc += kv * hsv;
    const int col = lane & 15, hi = lane >> 4;
    const int hcol = kv * 8 + (col & 7);
    const bool real = col < 8;
    // Anomaly 3: the 8 q heads of this kv head (f16, 256 dims) staged in LDS once (the same fragments serve every wave and
    // key block); read by the score loop below instead of global loads that the scheduler had interleaved with the
    // dependent WMMA chain (~8 serial memory round trips at short depth). Same values, same arithmetic.
    __shared__ uint4 qsh[8][16][2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int u = threadIdx.x * 2 + k, hd = u >> 5, c = (u >> 1) & 15, h = u & 1;
        qsh[hd][c][h] = *(const uint4 *)(q + ((long long) tok * 16 + kv * 8 + hd) * 256 + c * 16 + h * 8);
    }
    f32x8 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = f32x8{};
    float m = -INFINITY, l = 0.f;
    bool qready = false;
    for (int jb = j0; jb < jend; jb += 64) {
        const int kt0 = jb >> 4;
        // V fragments of this wave's dim tiles for the 4 key tiles (raw), issued first
        uint4 vr[4][4]; uint2 vq[4][4]; uint4 vs[4][2];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            if (jb + pt * 16 > pos) continue;
            int pA, pB, vcA = 0, vcB = 0;
            if constexpr (SEL) {
                const int gA = 4 * (kt0 + pt) + 2 * hi;
                pA = gA < ng ? selt[2 + gA] : 0;
                pB = gA + 1 < ng ? selt[3 + gA] : 0;
                vcA = 4 * pA; vcB = 4 * pB;
            } else {
                pA = 4 * (kt0 + pt) + 2 * hi;
                pB = pA + 1;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dt = 4 * w + e;
                if constexpr (VQ == 2) {
                    if constexpr (SEL) {
                        // q4 V: two groups of 4 keys (cells vcA, vcB): 2 bytes (4 nibbles) from each
                        const uint32_t pa = *(const uint16_t *)(vc + ((long long)((vcA >> 4) * 16 + dt) << 7) + col * 8 + ((vcA & 15) >> 1));
                        const uint32_t pb = *(const uint16_t *)(vc + ((long long)((vcB >> 4) * 16 + dt) << 7) + col * 8 + ((vcB & 15) >> 1));
                        vq[pt][e] = make_uint2(pa | (pb << 16), 0u);
                    } else vq[pt][e] = make_uint2(*(const uint32_t *)(vc + ((long long)((kt0 + pt) * 16 + dt) << 7) + col * 8 + hi * 4), 0u);
                }
                else if constexpr (VQ == 1) {
                    const uint32_t pa = *(const uint32_t *)(vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint32_t pb = *(const uint32_t *)(vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vq[pt][e] = make_uint2(pa, pb);
                }
                else {
                    const uint2 pa = KLD2((const _Float16 *) vc + ((long long) pA << 10) + (dt << 6) + (col << 2));
                    const uint2 pb = KLD2((const _Float16 *) vc + ((long long) pB << 10) + (dt << 6) + (col << 2));
                    vr[pt][e] = make_uint4(pa.x, pa.y, pb.x, pb.y);
                }
            }
            if constexpr (VQ == 2) {
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    if constexpr (SEL) {
                        const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 128) + (long long)(2 * w + e2) * ctx;
                        const uint2 sa = *(const uint2 *)(sb + vcA), sbv = *(const uint2 *)(sb + vcB);
                        vs[pt][e2] = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                    } else vs[pt][e2] = KLD4((const _Float16 *)(vc + (long long) ctx * 128) + (long long)(2 * w + e2) * ctx + jb + pt * 16 + hi * 8);
                }
            } else if constexpr (VQ == 1) {
                const _Float16 * sb = (const _Float16 *)(vc + (long long) ctx * 256);
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) {
                    const int dg = 2 * w + e2;
                    const uint2 sa = *(const uint2 *)(sb + ((long long) pA << 5) + (dg << 2));
                    const uint2 sbv = *(const uint2 *)(sb + ((long long) pB << 5) + (dg << 2));
                    vs[pt][e2] = make_uint4(sa.x, sa.y, sbv.x, sbv.y);
                }
            }
        }
        if (!qready) { __syncthreads(); qready = true; }   // qsh written (first block; the loop is workgroup-uniform)
        // scores of key tile w
        f32x8 s = f32x8{};
        const int jt = jb + w * 16;
        if (jt <= pos) {
            uint4 kr[16]; uint2 kq[16]; uint4 ks;
            const int gk = 4 * (kt0 + w) + (col >> 2);
            const int pk = SEL ? (gk < ng ? selt[2 + gk] : 0) : gk;
            const int ki = col & 3;
            const int cellk = 4 * pk + ki;
            if constexpr (KQ) {
                ks = KLD4((const _Float16 *)(kc + (long long) ctx * 256) + (long long) cellk * 8);
#pragma unroll
                for (int c = 0; c < 16; ++c) kq[c] = KLD2(kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            } else {
#pragma unroll
                for (int c = 0; c < 16; ++c) kr[c] = KLD4((const _Float16 *) kc + ((long long) pk << 10) + (c << 6) + (ki << 4) + hi * 8);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const h16x16 b = frag_mine(qsh[col & 7][c][hi], hi);
                h16x16 a;
                if constexpr (KQ) {
                    const uint32_t kw = (&ks.x)[c >> 2];
                    a = frag_mine(deq8s(kq[c], __builtin_bit_cast(h2, kw)[(c >> 1) & 1]), hi);
                } else a = frag_mine(kr[c], hi);
                s = wmma(a, b, s);
            }
        }
        const int bi = ((jb - j0) >> 6) & 1;
        float mxw = -INFINITY;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int j = jt + 2 * v + hi;
            if (j > pos || !real) s[v] = -INFINITY;
            mxw = fmaxf(mxw, s[v]);
        }
        mxw = fmaxf(mxw, xshf<16>(mxw));
        msh[bi][w][lane] = mxw;
        __syncthreads();
        const float mx = fmaxf(fmaxf(msh[bi][0][lane], msh[bi][1][lane]), fmaxf(msh[bi][2][lane], msh[bi][3][lane]));
        const float mn = fmaxf(m, mx);
        const float corr = mn == -INFINITY ? 1.f : expf(m - mn);
        float lsw = 0.f;
        h16x16 bw;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float pv = mn == -INFINITY ? 0.f : expf(s[v] - mn);
            lsw += pv;
            const float oth = xshf<16>(pv);
            bw[2 * v] = (_Float16)(hi ? oth : pv);
            bw[2 * v + 1] = (_Float16)(hi ? pv : oth);
        }
        lsh[bi][w][lane] = lsw;
        psh[bi][w][col][hi] = ((const uint4 *) &bw)[hi];
        __syncthreads();
        const float ls = ((lsh[bi][0][lane] + lsh[bi][1][lane]) + lsh[bi][2][lane]) + lsh[bi][3][lane];
        l = l * corr + ls;
        m = mn;
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] *= corr;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
            const int r = min(pos - (jb + pt * 16), 15);
            if (r < 0) continue;                           // wave-uniform: all keys of the tile past the position
            struct U8 { uint4 a, b; } bu{psh[bi][pt][col][0], psh[bi][pt][col][1]};
            const h16x16 b = __builtin_bit_cast(h16x16, bu);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                h16x16 a;
                if constexpr (VQ == 2) a = frag_mine(deq4(vq[pt][e].x, vs[pt][e >> 1]), hi);
                else if constexpr (VQ == 1) a = frag_mine(deq8(vq[pt][e], vs[pt][e >> 1]), hi);
                else a = frag_mine(vr[pt][e], hi);
                o[e] = wmma(vmask(a, r), b, o[e]);
            }
        }
    }
    l += xshf<16>(l);
    if (!real) return;
    float * pob = po + (long long) tok * nsplit * 16 * 256 + ((long long) sp * 16 + hcol) * 256;
#pragma unroll
    for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int v = 0; v < 8; ++v) pob[(4 * w + e) * 16 + 2 * v + hi] = o[e][v];
    if (hi == 0 && w == 0) { float * pm = pml + (long long) tok * nsplit * 16 * 2 + ((long long) sp * 16 + hcol) * 2; pm[0] = m; pm[1] = l; }
}

// decode attention (1..NT query tokens at positions pos0..pos0+NT-1), memory-streaming version: workgroup = (split, kv
// head), 256 threads, keys in blocks of 64, the next block's K and V loaded into registers while the current one is
// computed (two register sets, loop unrolled by 2). Every block is loaded ONCE for all NT tokens (MTP verify batch);
// each token's arithmetic is exactly the 1-token computation (fdec_block per token, its own split range and masking),
// so batch-1 decode and the verify batch are bit-identical by construction.
// Scores: thread (key tid/4, dim quarter tid%4) for the 8 q heads with v_dot2_f32_f16 (Q and K f16, f32 accumulation);
// softmax: wave h = q head kv*8+h; PV: thread = dim, P rounded to f16 (as fattn / llama.cpp). q8_0 K/V are dequantised
// to f16 (q*d, correctly rounded) once per block. Split/output layout per token t: po + t*nsplit*16*256,
// pml + t*nsplit*16*2, each the layout of a 1-token call (fattn with T = 1).
static __device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}
struct KV8 { uint4 k[8], v[8]; };                 // f16: K 64 dims of key kj, V 64 keys of dim tid
struct KQ8 { uint4 k[4]; uint32_t ks; uint4 v[4]; uint4 vs[8]; };   // q8_0 raw: int8 + scales
template <bool KQ, bool VQ> struct KVRaw { uint4 kh[KQ ? 1 : 8]; uint4 kq[KQ ? 4 : 1]; uint32_t ks; uint4 vh[VQ ? 1 : 8]; uint4 vq[VQ ? 4 : 1]; uint4 vs[VQ ? 8 : 1]; };
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_load(KVRaw<KQ, VQ> & r, const uint8_t * kc, const uint8_t * vc, int ctx, int jb, int kj, int qd, int tid) {
    if constexpr (KQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.kq[i] = *(const uint4 *)(kc + k_off(jb + kj, qd * 64 + i * 16));
        r.ks = *(const uint32_t *)((const _Float16 *)(kc + (long long) ctx * 256) + (jb + kj) * 8 + qd * 2);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r.kh[i] = *(const uint4 *)((const _Float16 *) kc + k_off(jb + kj, qd * 64 + i * 8));
    }
    if constexpr (VQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) r.vq[i] = *(const uint4 *)(vc + v_off(jb + i * 16, tid));
        const uint4 * sp = (const uint4 *)((const _Float16 *)(vc + (long long) ctx * 256) + (long long)(tid >> 5) * ctx + jb);
#pragma unroll
        for (int i = 0; i < 8; ++i) r.vs[i] = sp[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r.vh[i] = *(const uint4 *)((const _Float16 *) vc + v_off(jb + i * 8, tid));
    }
}
template <bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_conv(const KVRaw<KQ, VQ> & r, KV8 & o) {
    if constexpr (KQ) {
        const h2 s2 = __builtin_bit_cast(h2, r.ks);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const _Float16 s = i < 2 ? s2[0] : s2[1];
            o.k[2 * i] = deq8s(make_uint2(r.kq[i].x, r.kq[i].y), s);
            o.k[2 * i + 1] = deq8s(make_uint2(r.kq[i].z, r.kq[i].w), s);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) o.k[i] = r.kh[i];
    }
    if constexpr (VQ) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o.v[2 * i] = deq8(make_uint2(r.vq[i].x, r.vq[i].y), r.vs[2 * i]);
            o.v[2 * i + 1] = deq8(make_uint2(r.vq[i].z, r.vq[i].w), r.vs[2 * i + 1]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) o.v[i] = r.vh[i];
    }
}
static __device__ __forceinline__ void fdec_block(const KV8 & r, int jb, int j1, const uint4 (*qs)[32], uint4 (*ps)[8],
        float (*ss)[65], float * cs, float & m, float & l, float * o, int tid) {
    const int lane = tid & 31, w = tid >> 5, kj = tid >> 2, qd = tid & 3;
    float sc[8] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint4 qv = qs[h][qd * 8 + i];
            sc[h] = dot2(qv.x, r.k[i].x, sc[h]); sc[h] = dot2(qv.y, r.k[i].y, sc[h]);
            sc[h] = dot2(qv.z, r.k[i].z, sc[h]); sc[h] = dot2(qv.w, r.k[i].w, sc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) { sc[h] += xshf<1>(sc[h]); sc[h] += xshf<2>(sc[h]); }
    ss[2 * qd][kj] = sc[2 * qd];
    ss[2 * qd + 1][kj] = sc[2 * qd + 1];
    __syncthreads();
    {   // online softmax of head w over the 64 keys; lane holds keys 2*lane, 2*lane+1
        float s0 = ss[w][2 * lane], s1 = ss[w][2 * lane + 1];
        if (jb + 2 * lane >= j1) s0 = -INFINITY;
        if (jb + 2 * lane + 1 >= j1) s1 = -INFINITY;
        const float mx = warp_max(fmaxf(s0, s1));
        const float mn = fmaxf(m, mx);
        const float corr = expf(m - mn);   // m = -inf at the start: corr = 0 while o and l are still 0
        const float p0 = expf(s0 - mn), p1 = expf(s1 - mn);
        l = l * corr + warp_sum(p0 + p1);
        m = mn;
        h2 pp; pp[0] = (_Float16) p0; pp[1] = (_Float16) p1;
        ((uint32_t *) ps[w])[lane] = __builtin_bit_cast(uint32_t, pp);
        if (lane == 0) cs[w] = corr;
    }
    __syncthreads();
    // V of keys past the end (j1) is zeroed: with P = 0 their stale values still changed the v_dot2 result (measured),
    // which made decode depend on cache contents beyond the current position
    uint4 vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) vv[i] = r.v[i];
    if (jb + 64 > j1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t * w4 = (uint32_t *) &vv[i];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = jb + i * 8 + 2 * e;
                if (key >= j1) w4[e] = 0u; else if (key + 1 >= j1) w4[e] &= 0xFFFFu;
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float acc = o[h] * cs[h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint4 pv = ps[h][i];
            acc = dot2(pv.x, vv[i].x, acc); acc = dot2(pv.y, vv[i].y, acc);
            acc = dot2(pv.z, vv[i].z, acc); acc = dot2(pv.w, vv[i].w, acc);
        }
        o[h] = acc;
    }
}
// all NT tokens of a span group [ta, tb) that see keys of block jb (their range [j0, j1[t]))
template <int NT>
static __device__ __forceinline__ void fdq_tokens(const KV8 & r, int jb, int ta, int tb, const int * j1, uint4 (*qs)[8][32],
        uint4 (*ps)[8], float (*ss)[65], float * cs, float * m, float * l, float (*o)[8], int tid) {
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t >= ta && t < tb && jb < j1[t]) fdec_block(r, jb, j1[t], qs[t], ps, ss, cs, m[t], l[t], o[t], tid);
}
template <int NT, bool KQ, bool VQ>
static __device__ __forceinline__ void fdq_impl(const _Float16 * __restrict__ q, const uint8_t * __restrict__ kc,
        const uint8_t * __restrict__ vc, long long hsk, long long hsv, int ctx, const int * __restrict__ posp, int nsplit,
        float * __restrict__ po, float * __restrict__ pml) {
    __shared__ uint4 qs[NT][8][32];  // q of the 8 heads of every token, f16
    __shared__ uint4 ps[8][8];       // P of the block, f16
    __shared__ float ss[8][65];      // scores
    __shared__ float cs[8];
    const int sp = blockIdx.x, kv = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int pos0 = posp[0];
    kc += kv * hsk; vc += kv * hsv;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            ((uint32_t *) qs[t])[tid + 256 * i] = ((const uint32_t *)(q + ((long long) t * 16 + kv * 8) * 256))[tid + 256 * i];
    const int kj = tid >> 2, qd = tid & 3;
    float m[NT], l[NT], o[NT][8];
    int j1[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { m[t] = -INFINITY; l[t] = 0.f; for (int h = 0; h < 8; ++h) o[t][h] = 0.f; }
    __syncthreads();
    // tokens are grouped by split span (fa_span of their key count); a group shares the block range of split sp
    int ta = 0;
    while (ta < NT) {
        const int span = fa_span(pos0 + ta + 1, nsplit);
        int tb = ta + 1;
        while (tb < NT && fa_span(pos0 + tb + 1, nsplit) == span) ++tb;
        const int j0 = sp * span;
#pragma unroll
        for (int t = 0; t < NT; ++t) j1[t] = min(pos0 + t + 1, j0 + span);
        const int jend = min(pos0 + tb, j0 + span);
        if (j0 < jend) {
            KVRaw<KQ, VQ> ra, rb;
            KV8 cv;
            fdq_load<KQ, VQ>(ra, kc, vc, ctx, j0, kj, qd, tid);
            for (int jb = j0; jb < jend; jb += 128) {
                if (jb + 64 < jend) fdq_load<KQ, VQ>(rb, kc, vc, ctx, jb + 64, kj, qd, tid);
                fdq_conv<KQ, VQ>(ra, cv);
                fdq_tokens<NT>(cv, jb, ta, tb, j1, qs, ps, ss, cs, m, l, o, tid);
                if (jb + 64 >= jend) break;
                if (jb + 128 < jend) fdq_load<KQ, VQ>(ra, kc, vc, ctx, jb + 128, kj, qd, tid);
                fdq_conv<KQ, VQ>(rb, cv);
                fdq_tokens<NT>(cv, jb + 64, ta, tb, j1, qs, ps, ss, cs, m, l, o, tid);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < ta || t >= tb || j0 >= pos0 + t + 1) continue;   // as a 1-token call: splits past the keys write nothing
            float * pot = po + (long long) t * nsplit * 16 * 256;
            float * pmt = pml + (long long) t * nsplit * 16 * 2;
#pragma unroll
            for (int h = 0; h < 8; ++h) pot[((long long) sp * 16 + kv * 8 + h) * 256 + tid] = o[t][h];
            if (lane == 0) { float * pm = pmt + ((long long) sp * 16 + kv * 8 + w) * 2; pm[0] = m[t]; pm[1] = l[t]; }
        }
        ta = tb;
    }
}

// in-place orthonormal Walsh-Hadamard transform over groups of N consecutive threads of a 256-thread block (value v of
// thread t): y = H_N x with H[i][j] = (-1)^popcount(i&j) / sqrt(N) (llama.cpp ggml_gen_hadamard). Block-uniform call.
template <int N>
static __device__ __forceinline__ float fwht(float v, float * sh) {
    const int t = threadIdx.x;
    { float o;   // lane steps s = 1..16 (s < N), same order as before
      if constexpr (N > 1) { o = xshf<1>(v); v = (t & 1) ? o - v : v + o; }
      if constexpr (N > 2) { o = xshf<2>(v); v = (t & 2) ? o - v : v + o; }
      if constexpr (N > 4) { o = xshf<4>(v); v = (t & 4) ? o - v : v + o; }
      if constexpr (N > 8) { o = xshf<8>(v); v = (t & 8) ? o - v : v + o; }
      if constexpr (N > 16) { o = xshf<16>(v); v = (t & 16) ? o - v : v + o; } }
#pragma unroll
    for (int s = 32; s < N; s <<= 1) {
        __syncthreads(); sh[t] = v; __syncthreads();
        const float o = sh[t ^ s];
        v = (t & s) ? o - v : v + o;
    }
    return v * (N == 256 ? 0.0625f : N == 64 ? 0.125f : 1.f / sqrtf((float) N));
}

// merge the splits of fattn/fdq, apply the inverse V rotation (vrot) and the sigmoid output gate (second half of each
// Qfull head of the qkv projection row, row stride ldg floats), write f32 (outf), f16 (out16) and/or q8 (outq/outd), each
// optional. grid (16 heads, T) x 256: split weights exp(m_s - M) computed in parallel (one split per thread, up to 1024
// splits), then each thread (= dim) sums its column with independent loads.
static __device__ __forceinline__ void merge_impl(const float * __restrict__ po, const float * __restrict__ pml,
        int nsplit, int T, int t, int total, const float * __restrict__ gate, int ldg, int vrot, float * __restrict__ outf,
        _Float16 * __restrict__ out16, int8_t * __restrict__ outq, float * __restrict__ outd, long long oi) {
    __shared__ float fw[1024];
    __shared__ float red[32];
    __shared__ float shr[256];
    const int h = blockIdx.x, d = threadIdx.x;
    const int span = fa_span(total, nsplit);
    const int ns = min(min(nsplit, (total + span - 1) / span), 1024);
    float mloc = -INFINITY;
    for (int s = d; s < ns; s += 256) mloc = fmaxf(mloc, pml[(((long long) s * T + t) * 16 + h) * 2]);
    mloc = warp_max(mloc);
    if ((d & 31) == 0) red[d >> 5] = mloc;
    __syncthreads();
    float M = red[0];
    for (int i = 1; i < 8; ++i) M = fmaxf(M, red[i]);
    float lloc = 0.f;
    for (int s = d; s < ns; s += 256) {
        const long long i = ((long long) s * T + t) * 16 + h;
        const float ms = pml[i * 2];
        const float f = ms == -INFINITY ? 0.f : expf(ms - M);
        fw[s] = f;
        lloc += f * pml[i * 2 + 1];
    }
    const float L = block_sum<256>(lloc, red);   // includes a __syncthreads after fw is written
    float O = 0.f;
#pragma unroll 8
    for (int s = 0; s < ns; ++s) O += fw[s] * po[(((long long) s * T + t) * 16 + h) * 256 + d];
    float a = O / L;
    if (vrot) a = fwht<64>(a, shr);
    const float y = a * sigm(gate[(long long) t * ldg + h * 512 + 256 + d]);
    if (outf) outf[oi] = y;
    if (out16) out16[oi] = (_Float16) y;
    if (outq) wave_quant(y, outq, outd, (int) oi);
}
// q8_0 store: one wave = 32 consecutive dims = one block, quantised exactly as llama.cpp quantize_f32_q8_0_block.
static __device__ __forceinline__ void q8_store(float x, int8_t * dst, _Float16 * sdst) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 127.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    *dst = (int8_t) roundf(x * id);
    if ((threadIdx.x & 31) == 0) *sdst = (_Float16) d;
}
static __device__ __forceinline__ long long v4_off(int j, int d) { return ((long long)((j >> 4) * 16 + (d >> 4)) << 7) + (d & 15) * 8 + ((j & 15) >> 1); }
// q4 V store (OPT-14b): scale d = amax / 7 per 32 dims of the key, n = round(x / d) + 8 in 1..15; the two keys that share a byte are
// written by different tokens, so the nibble is set with atomics on its 32-bit word
static __device__ __forceinline__ void q4_store_v(float x, uint8_t * vh, int pos, int t, int ctx) {
    const float amax = warp_max(fabsf(x));
    const float d = amax / 7.f;
    const float id = d != 0.f ? 1.f / d : 0.f;
    const unsigned n = (unsigned)((int) fminf(fmaxf(roundf(x * id), -7.f), 7.f) + 8);
    const long long off = v4_off(pos, t);
    unsigned * w = (unsigned *)(vh + (off & ~3ll));
    const int sh = 8 * (int)(off & 3) + 4 * (pos & 1);
    atomicAnd(w, ~(0xfu << sh));
    atomicOr(w, n << sh);
    if ((threadIdx.x & 31) == 0) ((_Float16 *)(vh + (long long) ctx * 128))[(long long)(t >> 5) * ctx + pos] = (_Float16) d;
}
