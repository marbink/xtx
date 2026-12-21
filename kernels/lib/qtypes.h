// Per-type device code for the GGML quantisation formats: Q8_0, Q2_K, Q3_K, Q6_K, IQ2_S, IQ3_S, IQ4_XS, IQ3_XXS, Q4_K,
// IQ4_NL, F16.
//
// Block layouts, lookup tables and the element order follow ggml (vendor/ggml-common.h, MIT, (c) the ggml authors,
// see vendor/LICENSE.ggml). The integer dot-product decompositions are adapted from llama.cpp
// ggml/src/ggml-cuda/vecdotq.cuh (MIT, same authors); the sign/offset bit tricks and the 8-byte "unit" mapping of the
// K-quants are our own.
//
// Each type T provides:
//   QK, BYTES        elements / bytes per block
//   UNITS            work units per block for the GEMV (one unit = 32 weights, one thread at a time)
//   deq(b, c, o)     dequantise the c-th contiguous group of 32 elements of block b to float (bit-exact vs gguf-py)
//   load(b, u) -> R   raw bytes of work unit u of block b (all global loads of the unit, issued together)
//   dotr(R, u, xq, xd, tab) dot product of that unit with the q8 activations of the same block:
//                    xq = int8 activations of this block (QK values, 16-byte aligned), xd = per-32 scales,
//                    tab = the type's lookup table (TAB_BYTES bytes, copy of TAB in LDS or TAB itself).
#pragma once
#define GGML_COMMON_DECL_HIP
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#include <hip/hip_runtime.h>
#include <stdint.h>

// RDNA3 supports unaligned global loads (KFD sets SH_MEM_CONFIG alignment_mode=unaligned), so a dword load from a
// 2-byte aligned address is one instruction. The GEMV verification checks this on every type.
// Anomaly 5 (experiment): kernels/gemv_nt.hsaco is gemv.hip built with -DXTX_NT_WEIGHTS: every weight load of the
// T::load functions below is non-temporal (gfx1100: "slc dlc" = no allocation in the Infinity Cache), so streamed
// weights do not evict small re-read data (routers, GDN state, KV, the draft head). Same values. Used for the main
// model's layers and LM head when XTX_NT=1 (src/model.rs).
typedef uint32_t u32x2e __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4e __attribute__((ext_vector_type(4)));
#ifdef XTX_NT_WEIGHTS
#define WLD(T, p) __builtin_nontemporal_load((const T *)(p))
#else
#define WLD(T, p) (*(const T *)(p))
#endif
// Infinity Cache study (kernels/model_ic.hsaco = model.hip built with -DXTX_IC_NT): the F32/BF16 weight loads of the
// fused router / ab kernels (FLD) and the GDN state loads / stores of gdn_b / gdn_bw / gdn_replay (SLD / SST) are
// non-temporal (no IC allocation); selected per group at run time by XTX_IC (src/model.rs). Same values.
// kernels/prefill_ic.hsaco (prefill.hip -DXTX_IC_NT): the K / V cache loads of the fdx decode attention (KLD4 / KLD2).
typedef float f32x4e __attribute__((ext_vector_type(4)));
#ifdef XTX_IC_NT
static __device__ __forceinline__ uint4 KLD4(const void * p) { const u32x4e v = __builtin_nontemporal_load((const u32x4e *) p); return make_uint4(v.x, v.y, v.z, v.w); }
static __device__ __forceinline__ uint2 KLD2(const void * p) { const u32x2e v = __builtin_nontemporal_load((const u32x2e *) p); return make_uint2(v.x, v.y); }
#define FLD(T, p) __builtin_nontemporal_load((const T *)(p))
static __device__ __forceinline__ float4 SLD(const float * p) { const f32x4e v = __builtin_nontemporal_load((const f32x4e *) p); return make_float4(v.x, v.y, v.z, v.w); }
static __device__ __forceinline__ void SST(float * p, float4 v) { __builtin_nontemporal_store(f32x4e{v.x, v.y, v.z, v.w}, (f32x4e *) p); }
#else
#define KLD4(p) (*(const uint4 *)(p))
#define KLD2(p) (*(const uint2 *)(p))
#define FLD(T, p) (*(const T *)(p))
#define SLD(p) (*(const float4 *)(p))
#define SST(p, v) (*(float4 *)(p) = (v))
#endif
static __device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return WLD(uint32_t, p); }
static __device__ __forceinline__ uint2 ld64(const uint8_t * p) { const u32x2e v = WLD(u32x2e, p); return make_uint2(v.x, v.y); }
static __device__ __forceinline__ uint4 ld128(const uint8_t * p) { const u32x4e v = WLD(u32x4e, p); return make_uint4(v.x, v.y, v.z, v.w); }
// dword load that the compiler may not narrow to a d16/u8 load: sub-dword loads write half registers, and a half
// register with a pending load blocks reads of the other half, which serialises the software pipeline
// (the asm only hides the identity byte selector in an SGPR, so the v_perm demands all bits without waiting on the load)
static __device__ __forceinline__ uint32_t ld32k(const uint8_t * p) {
    uint32_t sel = 0x03020100u;
    asm volatile("" : "+s"(sel));
    return __builtin_amdgcn_perm(0u, WLD(uint32_t, p), sel);
}
static __device__ __forceinline__ float ldh(const uint8_t * p) { return __half2float(*(const __half *) p); }
static __device__ __forceinline__ float h2f(uint32_t bits16) { return __half2float(__ushort_as_half((unsigned short) bits16)); }

// v_dot4_i32_iu8: c + sum_i a_i*b_i over 4 bytes, sa/sb select signed bytes
#define DOT4SS(a, b, c) __builtin_amdgcn_sudot4(true, (int)(a), true, (int)(b), (c), false)
#define DOT4US(a, b, c) __builtin_amdgcn_sudot4(false, (int)(a), true, (int)(b), (c), false)

// 0x01 bytes -> 0xFF bytes with one v_perm_b32 (selector 0x0C gives 0x00, 0x0D gives 0xFF). Written as a perm because
// the compiler turns t*0xFF and (t<<8)-t into a quarter-rate v_mul_lo_u32.
static __device__ __forceinline__ uint32_t bytemask(uint32_t t) { return __builtin_amdgcn_perm(0u, 0u, t | 0x0C0C0C0Cu); }
// 0x01 bytes -> c bytes (c = constant byte replicated in cw): selector 4 picks byte 0 of cw, selector 0 byte 0 of 0
static __device__ __forceinline__ uint32_t bytesel(uint32_t t, uint32_t cw) { return __builtin_amdgcn_perm(cw, 0u, t << 2); }
// spread the low 4 bits of s to bit 0 of bytes 0..3
static __device__ __forceinline__ uint32_t spread4(uint32_t s) { return ((s & 0xF) * 0x00204081u) & 0x01010101u; }
// apply 4 sign bits to 4 positive int8 values (no value is 0, so ~w+1 never carries into the next byte)
static __device__ __forceinline__ uint32_t apply_signs(uint32_t w, uint32_t s4) {
    const uint32_t t = spread4(s4);          // v_mul_u32_u24 (full rate) + and
    return (w ^ bytemask(t)) + t;
}

// 16-entry signed byte table lookup for 8 nibbles (from llama.cpp get_int_from_table_16, HIP path)
static __device__ __forceinline__ int2 table16(uint32_t q4, const uint32_t * tab) {
    const uint32_t qe = q4, qo = q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(tab[1], tab[0], qe & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(tab[1], tab[0], qo & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(tab[3], tab[2], qe & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(tab[3], tab[2], qo & 0x07070707u);
    const uint32_t me = 0x03020100u | ((qe & 0x08080808u) >> 1);
    const uint32_t mo = 0x03020100u | ((qo & 0x08080808u) >> 1);
    return make_int2(__builtin_amdgcn_perm(eh, el, me), __builtin_amdgcn_perm(oh, ol, mo));
}

static __device__ __forceinline__ void ldx8(const int8_t * xq, int * u) { // 32 int8 activations, 16-byte aligned
    const int4 a = ((const int4 *) xq)[0], b = ((const int4 *) xq)[1];
    u[0] = a.x; u[1] = a.y; u[2] = a.z; u[3] = a.w; u[4] = b.x; u[5] = b.y; u[6] = b.z; u[7] = b.w;
}

// ---------------------------------------------------------------- Q8_0: half d; int8 qs[32]
struct T_Q8_0 {
    static constexpr int QK = 32, BYTES = 34, UNITS = 1;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int, float * o) {
        const float d = ldh(b);
        for (int i = 0; i < 32; ++i) o[i] = (float)(int8_t) b[2 + i] * d;
    }
    struct R { uint32_t d; uint4 q[2]; };
    static __device__ __forceinline__ R load(const uint8_t * b, int) {
        R r; r.d = ld32k(b);
        r.q[0] = ld128(b + 2);
        r.q[1] = ld128(b + 18);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int, const int8_t * xq, const float * xd, const uint8_t *) {
        int u[8]; ldx8(xq, u);
        int s = 0;
        s = DOT4SS(r.q[0].x, u[0], s); s = DOT4SS(r.q[0].y, u[1], s);
        s = DOT4SS(r.q[0].z, u[2], s); s = DOT4SS(r.q[0].w, u[3], s);
        s = DOT4SS(r.q[1].x, u[4], s); s = DOT4SS(r.q[1].y, u[5], s);
        s = DOT4SS(r.q[1].z, u[6], s); s = DOT4SS(r.q[1].w, u[7], s);
        return h2f(r.d & 0xFFFF) * xd[0] * (float) s;
    }
};

// ---------------------------------------------------------------- Q2_K: scales[16] @0, qs[64] @16, d @80, dmin @82
// element 128n + 32j + l = (qs[32n+l] >> 2j) & 3, sub-block scale index 8n + 2j + l/16
// unit u = (n = u/4, m = u%4): qs bytes 32n+8m..+8 for all 4 shifts j (32 elements in 4 chunks)
struct T_Q2_K {
    static constexpr int QK = 256, BYTES = 84, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int c, float * o) {
        const int n = c / 4, j = c % 4;
        const float d = ldh(b + 80), dmin = ldh(b + 82);
        for (int l = 0; l < 32; ++l) {
            const int sc = b[8*n + 2*j + l/16];
            const float dl = d * (float)(sc & 0xF), ml = dmin * (float)(sc >> 4);
            o[l] = dl * (float)((b[16 + 32*n + l] >> (2*j)) & 3) - ml;
        }
    }
    struct R { uint2 q, scw; uint32_t dm; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        const int n = u >> 2, m = u & 3;
        return R{ld64(b + 16 + 32*n + 8*m), ld64(b + 8*n), ld32(b + 80)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t *) {
        const int n = u >> 2, m = u & 3;
        const uint2 q = r.q, scw = r.scw;
        float sd = 0.f, sm = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 x = *(const uint2 *)(xq + 128*n + 32*j + 8*m);
            int s = DOT4US((q.x >> (2*j)) & 0x03030303u, x.x, 0);
            s = DOT4US((q.y >> (2*j)) & 0x03030303u, x.y, s);
            int sx = DOT4US(0x01010101u, x.x, 0);
            sx = DOT4US(0x01010101u, x.y, sx);
            const int bi = 2*j + (m >> 1);
            const uint32_t sc = ((bi < 4 ? scw.x : scw.y) >> (8*(bi & 3))) & 0xFF;
            const float d8 = xd[4*n + j];
            sd += d8 * (float) __mul24(s, (int)(sc & 0xF));
            sm += d8 * (float) __mul24(sx, (int)(sc >> 4));
        }
        return h2f(r.dm & 0xFFFF) * sd - h2f(r.dm >> 16) * sm;
    }
};

// ---------------------------------------------------------------- Q3_K: hmask[32] @0, qs[64] @32, scales[12] @96, d @108
static __device__ __forceinline__ int q3k_scale(const uint8_t * sc, int is) {
    const int lo = (sc[is & 7] >> (4*(is >> 3))) & 0xF;
    const int hi = (sc[8 + (is & 3)] >> (2*(is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}
struct T_Q3_K {
    static constexpr int QK = 256, BYTES = 110, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int c, float * o) {
        const int n = c / 4, j = c % 4;
        const float d = ldh(b + 108);
        for (int l = 0; l < 32; ++l) {
            const float dl = d * (float) q3k_scale(b + 96, 8*n + 2*j + l/16);
            const int q = ((b[32 + 32*n + l] >> (2*j)) & 3) - ((b[l] >> (4*n + j)) & 1 ? 0 : 4);
            o[l] = dl * (float) q;
        }
    }
    struct R { uint2 ql, hm; uint32_t sc[3]; uint32_t d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        const int n = u >> 2, m = u & 3;
        R r; r.ql = ld64(b + 32 + 32*n + 8*m); r.hm = ld64(b + 8*m);
        r.sc[0] = ld32(b + 96); r.sc[1] = ld32(b + 100); r.sc[2] = ld32(b + 104); r.d = ld32k(b + 106);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t *) {
        const int n = u >> 2, m = u & 3;
        const uint2 ql = r.ql, hm = r.hm;
        const uint8_t * sc = (const uint8_t *) r.sc;
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int sh = 4*n + j;
            // q - 4 as int8: high bit set -> ql, clear -> ql | 0xFC
            const uint32_t w0 = ((ql.x >> (2*j)) & 0x03030303u) | bytesel((~hm.x >> sh) & 0x01010101u, 0xFCFCFCFCu);
            const uint32_t w1 = ((ql.y >> (2*j)) & 0x03030303u) | bytesel((~hm.y >> sh) & 0x01010101u, 0xFCFCFCFCu);
            const uint2 x = *(const uint2 *)(xq + 128*n + 32*j + 8*m);
            int s = DOT4SS(w0, x.x, 0);
            s = DOT4SS(w1, x.y, s);
            acc += xd[4*n + j] * (float) __mul24(s, q3k_scale(sc, 8*n + 2*j + (m >> 1)));
        }
        return h2f(r.d >> 16) * acc;
    }
};

// ---------------------------------------------------------------- Q6_K: ql[128] @0, qh[64] @128, scales[16] @192, d @208
// element 128ip + 32k + l: low 4 bits from ql[64ip + 32(k&1) + l] (>>4 if k>=2), high 2 bits (qh[32ip+l] >> 2k) & 3
struct T_Q6_K {
    static constexpr int QK = 256, BYTES = 210, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int c, float * o) {
        const int ip = c / 4, k = c % 4;
        const float d = ldh(b + 208);
        for (int l = 0; l < 32; ++l) {
            const float dl = d * (float)(int8_t) b[192 + 8*ip + 2*k + l/16];
            const int lo = (b[64*ip + 32*(k & 1) + l] >> (k & 2 ? 4 : 0)) & 0xF;
            const int hi = (b[128 + 32*ip + l] >> (2*k)) & 3;
            o[l] = dl * (float)((lo | (hi << 4)) - 32);
        }
    }
    struct R { uint2 a, c, h, scw; uint32_t d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        const int ip = u >> 2, m = u & 3;
        return R{ld64(b + 64*ip + 8*m), ld64(b + 64*ip + 32 + 8*m), ld64(b + 128 + 32*ip + 8*m), ld64(b + 192 + 8*ip),
                 ld32k(b + 206)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t *) {
        const int ip = u >> 2, m = u & 3;
        const uint2 a = r.a, c = r.c, h = r.h, scw = r.scw;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 lw = (k & 1) ? c : a;
            const int ls = (k & 2) ? 4 : 0;
            const uint32_t h0 = (h.x >> (2*k)) & 0x03030303u, h1 = (h.y >> (2*k)) & 0x03030303u;
            // q - 32 as int8: bit5 set -> q & 31, clear -> (q & 31) | 0xE0
            const uint32_t w0 = ((lw.x >> ls) & 0x0F0F0F0Fu) | ((h0 & 0x01010101u) << 4) | bytesel((~h0 >> 1) & 0x01010101u, 0xE0E0E0E0u);
            const uint32_t w1 = ((lw.y >> ls) & 0x0F0F0F0Fu) | ((h1 & 0x01010101u) << 4) | bytesel((~h1 >> 1) & 0x01010101u, 0xE0E0E0E0u);
            const uint2 x = *(const uint2 *)(xq + 128*ip + 32*k + 8*m);
            int s = DOT4SS(w0, x.x, 0);
            s = DOT4SS(w1, x.y, s);
            const int bi = 2*k + (m >> 1);
            const int sc = (int8_t)(((bi < 4 ? scw.x : scw.y) >> (8*(bi & 3))) & 0xFF);
            acc += xd[4*ip + k] * (float) __mul24(s, sc);
        }
        return h2f(r.d >> 16) * acc;
    }
};

// ---------------------------------------------------------------- IQ2_S: d @0, qs[32] @2, signs[32] @34, qh[8] @66, scales[8] @74
struct T_IQ2_S {
    static constexpr int QK = 256, BYTES = 82, UNITS = 8;
    static constexpr int TAB_BYTES = 1024 * 8;
    static __device__ __forceinline__ const uint8_t * TAB() { return (const uint8_t *) iq2s_grid; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int ib, float * o) {
        const float d = ldh(b);
        for (int il = 0; il < 4; ++il) {
            const float db = d * (0.5f + (float)((b[74 + ib] >> (4*(il/2))) & 0xF)) * 0.25f;
            const uint8_t * g = (const uint8_t *)(iq2s_grid + (b[2 + 4*ib + il] | ((b[66 + ib] << (8 - 2*il)) & 0x300)));
            const uint8_t s = b[34 + 4*ib + il];
            for (int j = 0; j < 8; ++j) { const float v = db * (float) g[j]; o[8*il + j] = (s >> j) & 1 ? -v : v; }
        }
    }
    struct R { uint32_t g, sg, d, qh, sc; };
    static __device__ __forceinline__ R load(const uint8_t * b, int ib) {
        return R{ld32(b + 2 + 4*ib), ld32(b + 34 + 4*ib), ld32k(b), ld32k(b + 64 + ib), ld32k(b + 71 + ib)};  // qh[ib] = byte 2, scales[ib] = byte 3 (stays inside the block)
    }
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int8_t * xq, const float * xd, const uint8_t * tab) {
        const uint32_t g = r.g, sg = r.sg, qh = (r.qh >> 16) & 0xFF, sc = r.sc >> 24;
        int u[8]; ldx8(xq + 32*ib, u);
        int s01 = 0, s23 = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint2 gr = ((const uint2 *) tab)[((g >> (8*il)) & 0xFF) | (((qh >> (2*il)) & 3) << 8)];
            const uint32_t s = sg >> (8*il);
            int t = DOT4SS(apply_signs(gr.x, s), u[2*il], 0);
            t = DOT4SS(apply_signs(gr.y, s >> 4), u[2*il + 1], t);
            if (il < 2) s01 += t; else s23 += t;
        }
        const int si = __mul24(s01, (int)(2*(sc & 0xF) + 1)) + __mul24(s23, (int)(2*(sc >> 4) + 1));
        return h2f(r.d & 0xFFFF) * xd[ib] * (float) si * 0.125f;
    }
};

// ---------------------------------------------------------------- IQ3_S: d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106
struct T_IQ3_S {
    static constexpr int QK = 256, BYTES = 110, UNITS = 8;
    static constexpr int TAB_BYTES = 512 * 4;
    static __device__ __forceinline__ const uint8_t * TAB() { return (const uint8_t *) iq3s_grid; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int ib, float * o) {
        const float d = ldh(b) * (float)(1 + 2*((b[106 + ib/2] >> (4*(ib % 2))) & 0xF));
        for (int il = 0; il < 4; ++il) {
            const uint8_t * g1 = (const uint8_t *)(iq3s_grid + (b[2 + 8*ib + 2*il + 0] | ((b[66 + ib] << (8 - 2*il)) & 256)));
            const uint8_t * g2 = (const uint8_t *)(iq3s_grid + (b[2 + 8*ib + 2*il + 1] | ((b[66 + ib] << (7 - 2*il)) & 256)));
            const uint8_t s = b[74 + 4*ib + il];
            for (int j = 0; j < 4; ++j) {
                const float v1 = d * (float) g1[j], v2 = d * (float) g2[j];
                o[8*il + j] = (s >> j) & 1 ? -v1 : v1;
                o[8*il + 4 + j] = (s >> (j + 4)) & 1 ? -v2 : v2;
            }
        }
    }
    struct R { uint2 q; uint32_t sg, d, qh, sc; };
    static __device__ __forceinline__ R load(const uint8_t * b, int ib) {
        return R{ld64(b + 2 + 8*ib), ld32(b + 74 + 4*ib), ld32k(b), ld32k(b + 64 + ib), ld32k(b + 106)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int8_t * xq, const float * xd, const uint8_t * tab) {
        const uint2 q = r.q;
        const uint32_t sg = r.sg, qh = (r.qh >> 16) & 0xFF;
        const int sc = 1 + 2*((r.sc >> (8*(ib >> 1) + 4*(ib & 1))) & 0xF);
        int u[8]; ldx8(xq + 32*ib, u);
        int s = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t qw = il < 2 ? q.x : q.y;
            const uint32_t i1 = ((qw >> (16*(il & 1))) & 0xFF) | (((qh >> (2*il)) & 1) << 8);
            const uint32_t i2 = ((qw >> (16*(il & 1) + 8)) & 0xFF) | (((qh >> (2*il + 1)) & 1) << 8);
            const uint32_t sb = sg >> (8*il);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i1], sb), u[2*il], s);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i2], sb >> 4), u[2*il + 1], s);
        }
        return h2f(r.d & 0xFFFF) * xd[ib] * (float) __mul24(s, sc);
    }
};

// kvalues_iq4nl with 16-byte alignment so it can be read as 4 dwords
static __device__ const int8_t kv_iq4nl_aligned[16] __attribute__((aligned(16))) =
    {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---------------------------------------------------------------- IQ4_XS: d @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8
struct T_IQ4_XS {
    static constexpr int QK = 256, BYTES = 136, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ int scale(const uint8_t * b, int ib) {
        const uint32_t sh = *(const uint16_t *)(b + 2);
        return (int)(((b[4 + ib/2] >> (4*(ib & 1))) & 0xF) | (((sh >> (2*ib)) & 3) << 4)) - 32;
    }
    static __device__ __forceinline__ void deq(const uint8_t * b, int ib, float * o) {
        const float dl = ldh(b) * (float) scale(b, ib);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[8 + 16*ib + j];
            o[j] = dl * (float) kvalues_iq4nl[q & 0xF];
            o[j + 16] = dl * (float) kvalues_iq4nl[q >> 4];
        }
    }
    struct R { uint2 qa, qb; uint32_t dh, sl; };
    static __device__ __forceinline__ R load(const uint8_t * b, int ib) {
        return R{ld64(b + 8 + 16*ib), ld64(b + 16 + 16*ib), ld32(b), ld32k(b + 4)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int8_t * xq, const float * xd, const uint8_t *) {
        const uint2 qa = r.qa, qb = r.qb;
        const uint32_t q[4] = {qa.x, qa.y, qb.x, qb.y};
        const uint32_t * kv = (const uint32_t *) kv_iq4nl_aligned;
        int u[8]; ldx8(xq + 32*ib, u);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = table16(q[k], kv);
            s = DOT4SS(v.x, u[k], s);
            s = DOT4SS(v.y, u[k + 4], s);
        }
        const int ls = (int)(((r.sl >> (8*(ib >> 1) + 4*(ib & 1))) & 0xF) | (((r.dh >> (16 + 2*ib)) & 3) << 4)) - 32;
        return h2f(r.dh & 0xFFFF) * xd[ib] * (float) __mul24(s, ls);
    }
};

// ---------------------------------------------------------------- IQ3_XXS: d @0, qs[64] @2 (grid indices), sas[32] @66
// sub-block ib (32 weights): grid indices qs[8ib..8ib+8], aux = u32 sas[4ib]: 4 x 7-bit sign groups (8th sign = parity),
// scale = aux >> 28, weight = d * (0.5 + scale) * 0.5 * grid * sign. dotr: (0.5 + s) * 0.5 = (2s + 1) / 4 (exact integers).
static __device__ __forceinline__ uint32_t iq3xxs_signs(uint32_t aux, int l) {  // = ksigns_iq2xs[(aux >> 7l) & 127]
    const uint32_t s7 = (aux >> (7*l)) & 127;
    return s7 | ((__popc(s7) & 1) << 7);
}
struct T_IQ3_XXS {
    static constexpr int QK = 256, BYTES = 98, UNITS = 8;
    static constexpr int TAB_BYTES = 256 * 4;
    static __device__ __forceinline__ const uint8_t * TAB() { return (const uint8_t *) iq3xxs_grid; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int ib, float * o) {
        const uint32_t aux = (uint32_t) b[66 + 4*ib] | ((uint32_t) b[67 + 4*ib] << 8) | ((uint32_t) b[68 + 4*ib] << 16) | ((uint32_t) b[69 + 4*ib] << 24);
        const float db = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux >> (7*l)) & 127];
            const uint8_t * g1 = (const uint8_t *)(iq3xxs_grid + b[2 + 8*ib + 2*l]);
            const uint8_t * g2 = (const uint8_t *)(iq3xxs_grid + b[2 + 8*ib + 2*l + 1]);
            for (int j = 0; j < 4; ++j) {
                o[8*l + j]     = db * (float) g1[j] * (signs & kmask_iq2xs[j]     ? -1.f : 1.f);
                o[8*l + j + 4] = db * (float) g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
        }
    }
    struct R { uint2 q; uint32_t aux, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int ib) {
        return R{ld64(b + 2 + 8*ib), ld32(b + 66 + 4*ib), ld32k(b)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int ib, const int8_t * xq, const float * xd, const uint8_t * tab) {
        const uint2 q = r.q;
        int u[8]; ldx8(xq + 32*ib, u);
        int s = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = l < 2 ? q.x : q.y;
            const uint32_t i1 = (qw >> (16*(l & 1))) & 0xFF, i2 = (qw >> (16*(l & 1) + 8)) & 0xFF;
            const uint32_t sb = iq3xxs_signs(r.aux, l);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i1], sb), u[2*l], s);
            s = DOT4SS(apply_signs(((const uint32_t *) tab)[i2], sb >> 4), u[2*l + 1], s);
        }
        return h2f(r.d & 0xFFFF) * xd[ib] * (float) __mul24(s, (int)(2*(r.aux >> 28) + 1)) * 0.25f;
    }
};

// ---------------------------------------------------------------- Q4_K: d @0, dmin @2, scales[12] @4, qs[128] @16
// element 64j + l (l < 32) = qs[32j + l] & 0xF with (scale, min) index 2j; 64j + 32 + l = qs[32j + l] >> 4 with index 2j+1
// unit u = (j = u/2, m = u%2): qs bytes 32j + 16m .. +16 -> 16 low nibbles (group 2j) and 16 high nibbles (group 2j+1)
static __device__ __forceinline__ void q4k_scale_min(const uint8_t * q, int j, int & sc, int & m) {  // get_scale_min_k4
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// the same 6-bit scale / min from the 12 scale bytes held in three dwords, with shifts only: indexing the bytes of a
// register array with a run-time j (the Wide<> unit) made the compiler spill it to scratch (136 bytes per lane in
// every Q4_K GEMV kernel, ~2x slower); the integers, and so every result, are unchanged
static __device__ __forceinline__ void q4k_sm_reg(const uint32_t sc[3], int j, int & s, int & m) {
    const int sh = 8 * (j & 3);
    const uint32_t a = sc[0] >> sh, b = sc[1] >> sh, c = sc[2] >> sh;   // bytes j & 3, (j & 3) + 4, (j & 3) + 8
    if (j < 4) { s = a & 63; m = b & 63; }
    else { s = (c & 0xF) | (((a >> 6) & 3) << 4); m = ((c >> 4) & 0xF) | (((b >> 6) & 3) << 4); }
}
struct T_Q4_K {
    static constexpr int QK = 256, BYTES = 144, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int c, float * o) {
        const int j = c / 2, hi = c % 2;
        int sc, m; q4k_scale_min(b + 4, c, sc, m);
        const float d1 = ldh(b) * (float) sc, m1 = ldh(b + 2) * (float) m;
        for (int l = 0; l < 32; ++l) o[l] = d1 * (float)((b[16 + 32*j + l] >> (4*hi)) & 0xF) - m1;
    }
    struct R { uint2 qa, qb; uint32_t sc[3]; uint32_t dm; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        const int j = u >> 1, m = u & 1;
        R r; r.qa = ld64(b + 16 + 32*j + 16*m); r.qb = ld64(b + 24 + 32*j + 16*m);
        r.sc[0] = ld32(b + 4); r.sc[1] = ld32(b + 8); r.sc[2] = ld32(b + 12); r.dm = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t *) {
        // no FMA contraction: with contraction the compiler fused the d / dmin products differently in the batch-1 and the
        // multi-token (verify, dedup) instantiations, so their results differed in the last bits
#pragma clang fp contract(off)
        const int j = u >> 1, m = u & 1;
        const uint32_t q[4] = {r.qa.x, r.qa.y, r.qb.x, r.qb.y};
        const int4 xl = *(const int4 *)(xq + 64*j + 16*m), xh = *(const int4 *)(xq + 64*j + 32 + 16*m);
        const int ul[4] = {xl.x, xl.y, xl.z, xl.w}, uh[4] = {xh.x, xh.y, xh.z, xh.w};
        int sl = 0, sh = 0, xsl = 0, xsh = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sl = DOT4US(q[k] & 0x0F0F0F0Fu, ul[k], sl);
            sh = DOT4US((q[k] >> 4) & 0x0F0F0F0Fu, uh[k], sh);
            xsl = DOT4US(0x01010101u, ul[k], xsl);
            xsh = DOT4US(0x01010101u, uh[k], xsh);
        }
        int sc0, m0, sc1, m1;
        q4k_sm_reg(r.sc, 2*j, sc0, m0);
        q4k_sm_reg(r.sc, 2*j + 1, sc1, m1);
        const float d0 = xd[2*j], d1 = xd[2*j + 1];
        return h2f(r.dm & 0xFFFF) * (d0 * (float) __mul24(sl, sc0) + d1 * (float) __mul24(sh, sc1))
             - h2f(r.dm >> 16) * (d0 * (float) __mul24(xsl, m0) + d1 * (float) __mul24(xsh, m1));
    }
};

// ---------------------------------------------------------------- Q5_K: d @0, dmin @2, scales[12] @4 (as Q4_K), qh[32] @16,
// qs[128] @48 (ggml block_q5_K). Sub-block c (32 weights): pair j = c / 2, low (c even) or high (c odd) nibble of
// qs[32 j + l], bit c of qh[l] is bit 4 of the value: y = d * sc_c * (q + 16 h) - dmin * m_c. Units as Q4_K: unit u =
// 16 bytes of qs (pair j = u / 2, half u % 2) = 16 weights of sub-block 2j and 16 of 2j + 1, with qh[16 (u % 2) ..+16].
struct T_Q5_K {
    static constexpr int QK = 256, BYTES = 176, UNITS = 8;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int c, float * o) {
        const int j = c / 2, hi = c % 2;
        int sc, m; q4k_scale_min(b + 4, c, sc, m);
        const float d1 = ldh(b) * (float) sc, m1 = ldh(b + 2) * (float) m;
        for (int l = 0; l < 32; ++l)
            o[l] = d1 * (float)(((b[48 + 32*j + l] >> (4*hi)) & 0xF) | (((b[16 + l] >> c) & 1) << 4)) - m1;
    }
    struct R { uint2 qa, qb; uint4 h; uint32_t sc[3]; uint32_t dm; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        const int j = u >> 1, m = u & 1;
        R r; r.qa = ld64(b + 48 + 32*j + 16*m); r.qb = ld64(b + 56 + 32*j + 16*m);
        const uint2 h0 = ld64(b + 16 + 16*m), h1 = ld64(b + 24 + 16*m);
        r.h = make_uint4(h0.x, h0.y, h1.x, h1.y);
        r.sc[0] = ld32(b + 4); r.sc[1] = ld32(b + 8); r.sc[2] = ld32(b + 12); r.dm = ld32(b);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t *) {
#pragma clang fp contract(off)
        const int j = u >> 1, m = u & 1;
        const uint32_t q[4] = {r.qa.x, r.qa.y, r.qb.x, r.qb.y};
        const uint32_t hb[4] = {r.h.x, r.h.y, r.h.z, r.h.w};
        const int4 xl = *(const int4 *)(xq + 64*j + 16*m), xh = *(const int4 *)(xq + 64*j + 32 + 16*m);
        const int ul[4] = {xl.x, xl.y, xl.z, xl.w}, uh[4] = {xh.x, xh.y, xh.z, xh.w};
        int sl = 0, sh = 0, xsl = 0, xsh = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            // bit 2j (low sub-block) / 2j + 1 (high sub-block) of each qh byte -> bit 4 of the byte
            const uint32_t bl = ((hb[k] >> (2*j)) & 0x01010101u) << 4, bh = ((hb[k] >> (2*j + 1)) & 0x01010101u) << 4;
            sl = DOT4US((q[k] & 0x0F0F0F0Fu) | bl, ul[k], sl);
            sh = DOT4US(((q[k] >> 4) & 0x0F0F0F0Fu) | bh, uh[k], sh);
            xsl = DOT4US(0x01010101u, ul[k], xsl);
            xsh = DOT4US(0x01010101u, uh[k], xsh);
        }
        int sc0, m0, sc1, m1;
        q4k_sm_reg(r.sc, 2*j, sc0, m0);
        q4k_sm_reg(r.sc, 2*j + 1, sc1, m1);
        const float d0 = xd[2*j], d1 = xd[2*j + 1];
        return h2f(r.dm & 0xFFFF) * (d0 * (float) __mul24(sl, sc0) + d1 * (float) __mul24(sh, sc1))
             - h2f(r.dm >> 16) * (d0 * (float) __mul24(xsl, m0) + d1 * (float) __mul24(xsh, m1));
    }
};

// ---------------------------------------------------------------- IQ4_NL: d @0, qs[16] @2 (32 weights per block)
// element j = kvalues[qs[j] & 0xF], j + 16 = kvalues[qs[j] >> 4]
struct T_IQ4_NL {
    static constexpr int QK = 32, BYTES = 18, UNITS = 1;
    static constexpr int TAB_BYTES = 0;
    static __device__ __forceinline__ const uint8_t * TAB() { return nullptr; }
    static __device__ __forceinline__ void deq(const uint8_t * b, int, float * o) {
        const float d = ldh(b);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = b[2 + j];
            o[j] = d * (float) kvalues_iq4nl[q & 0xF];
            o[j + 16] = d * (float) kvalues_iq4nl[q >> 4];
        }
    }
    struct R { uint32_t q[4]; uint32_t d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int) {
        R r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = ld32(b + 2 + 4*k);
        r.d = ld32k(b);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int, const int8_t * xq, const float * xd, const uint8_t *) {
        const uint32_t * kv = (const uint32_t *) kv_iq4nl_aligned;
        int u[8]; ldx8(xq, u);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = table16(r.q[k], kv);
            s = DOT4SS(v.x, u[k], s);
            s = DOT4SS(v.y, u[k + 4], s);
        }
        return h2f(r.d & 0xFFFF) * xd[0] * (float) s;
    }
};

// ---------------------------------------------------------------- F32 / BF16 / F16 (only the f32-activation path uses them)
struct T_F32 {
    static constexpr int QK = 32, BYTES = 128, UNITS = 1;
    static __device__ __forceinline__ void deq(const uint8_t * b, int, float * o) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32x4e v = FLD(f32x4e, (const f32x4e *) b + i); o[4*i] = v.x; o[4*i+1] = v.y; o[4*i+2] = v.z; o[4*i+3] = v.w; }
    }
};
struct T_BF16 {
    static constexpr int QK = 32, BYTES = 64, UNITS = 1;
    static __device__ __forceinline__ void deq(const uint8_t * b, int, float * o) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32x4e v = FLD(u32x4e, (const u32x4e *) b + i);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) { o[8*i + 2*k] = __uint_as_float(w[k] << 16); o[8*i + 2*k + 1] = __uint_as_float(w[k] & 0xFFFF0000u); }
        }
    }
};

struct T_F16 {
    static constexpr int QK = 32, BYTES = 64, UNITS = 1;
    static __device__ __forceinline__ void deq(const uint8_t * b, int, float * o) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32x4e v = FLD(u32x4e, (const u32x4e *) b + i);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) { o[8*i + 2*k] = h2f(w[k] & 0xFFFF); o[8*i + 2*k + 1] = h2f(w[k] >> 16); }
        }
    }
};

// dot product of unit u of block b straight from global memory
template <class T>
static __device__ __forceinline__ float dot(const uint8_t * b, int u, const int8_t * xq, const float * xd, const uint8_t * tab) {
    return T::dotr(T::load(b, u), u, xq, xd, tab);
}

// NS consecutive units of T as one wider unit: one lane loads NS*32 weights at once (wider, more contiguous loads;
// loads of shared fields such as the block scale are merged by the compiler). Unit order inside a block is unchanged.
template <class T, int NS>
struct Wide : T {
    static constexpr int UNITS = T::UNITS / NS;
    struct R { typename T::R p[NS]; };
    static __device__ __forceinline__ R load(const uint8_t * b, int u) {
        R r;
#pragma unroll
        for (int i = 0; i < NS; ++i) r.p[i] = T::load(b, u * NS + i);
        return r;
    }
    static __device__ __forceinline__ float dotr(const R & r, int u, const int8_t * xq, const float * xd, const uint8_t * tab) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < NS; ++i) a += T::dotr(r.p[i], u * NS + i, xq, xd, tab);
        return a;
    }
};

// X-macro over all supported types: X(name, trait)
// IQ3_XXS (expert gate/up), Q4_K (draft block), IQ4_NL (token / per-layer embeddings) and F16 (conv weights) are also listed
#define XTX_FOR_TYPES(X) X(q8_0, T_Q8_0) X(q2_k, T_Q2_K) X(q3_k, T_Q3_K) X(q6_k, T_Q6_K) \
                         X(iq2_s, T_IQ2_S) X(iq3_s, T_IQ3_S) X(iq4_xs, T_IQ4_XS) \
                         X(iq3_xxs, T_IQ3_XXS) X(q4_k, T_Q4_K) X(iq4_nl, T_IQ4_NL) X(q5_k, T_Q5_K)
typedef Wide<T_Q2_K, 4> T_Q2_K_X4;   typedef Wide<T_Q3_K, 4> T_Q3_K_X4;   typedef Wide<T_Q6_K, 4> T_Q6_K_X4;
typedef Wide<T_IQ4_XS, 4> T_IQ4_XS_X4; typedef Wide<T_Q4_K, 4> T_Q4_K_X4; typedef Wide<T_IQ3_XXS, 4> T_IQ3_XXS_X4;
// IQ2_S / IQ3_S half blocks (128 weights) with explicit 16-byte loads: the generic Wide<> leaves them as dword loads
// because the fields are only 2-byte aligned (the hardware runs in unaligned mode, the compiler cannot know that)
struct T_IQ2_S_X4 : T_IQ2_S {
    static constexpr int UNITS = 2;
    struct R { uint4 g, sg; uint32_t qh, sc, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int h) {
        return R{ld128(b + 2 + 16*h), ld128(b + 34 + 16*h), ld32(b + 66 + 4*h), ld32(b + 74 + 4*h), ld32k(b)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int h, const int8_t * xq, const float * xd, const uint8_t * tab) {
        const uint32_t g[4] = {r.g.x, r.g.y, r.g.z, r.g.w}, sg[4] = {r.sg.x, r.sg.y, r.sg.z, r.sg.w};
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a += T_IQ2_S::dotr(T_IQ2_S::R{g[i], sg[i], r.d, ((r.qh >> (8*i)) & 0xFF) << 16, ((r.sc >> (8*i)) & 0xFF) << 24}, 4*h + i, xq, xd, tab);
        return a;
    }
};
struct T_IQ3_S_X4 : T_IQ3_S {
    static constexpr int UNITS = 2;
    struct R { uint4 q0, q1, sg; uint32_t qh, sc, d; };
    static __device__ __forceinline__ R load(const uint8_t * b, int h) {
        return R{ld128(b + 2 + 32*h), ld128(b + 18 + 32*h), ld128(b + 74 + 16*h), ld32(b + 66 + 4*h), ld32k(b + 106), ld32k(b)};
    }
    static __device__ __forceinline__ float dotr(const R & r, int h, const int8_t * xq, const float * xd, const uint8_t * tab) {
        const uint2 q[4] = {make_uint2(r.q0.x, r.q0.y), make_uint2(r.q0.z, r.q0.w), make_uint2(r.q1.x, r.q1.y), make_uint2(r.q1.z, r.q1.w)};
        const uint32_t sg[4] = {r.sg.x, r.sg.y, r.sg.z, r.sg.w};
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            a += T_IQ3_S::dotr(T_IQ3_S::R{q[i], sg[i], r.d, ((r.qh >> (8*i)) & 0xFF) << 16, r.sc}, 4*h + i, xq, xd, tab);
        return a;
    }
};
typedef Wide<T_IQ2_S, 2> T_IQ2_S_X2; typedef Wide<T_IQ3_S, 2> T_IQ3_S_X2; typedef Wide<T_IQ3_XXS, 2> T_IQ3_XXS_X2;
#define XTX_FOR_WIDE_TYPES(X) X(q2_k_x4, T_Q2_K_X4) X(q3_k_x4, T_Q3_K_X4) X(q6_k_x4, T_Q6_K_X4) \
                              X(iq2_s_x4, T_IQ2_S_X4) X(iq3_s_x4, T_IQ3_S_X4) X(iq4_xs_x4, T_IQ4_XS_X4) \
                              X(iq2_s_x2, T_IQ2_S_X2) X(iq3_s_x2, T_IQ3_S_X2) \
                              X(q4_k_x4, T_Q4_K_X4) X(iq3_xxs_x4, T_IQ3_XXS_X4) X(iq3_xxs_x2, T_IQ3_XXS_X2)
#define XTX_FOR_FLOAT_TYPES(X) X(f32, T_F32) X(bf16, T_BF16)
