#pragma once
#include <stdint.h>
// The q8_0 V cache of the global layers of Muse-Glimmer (-ctv q8_0; docs/models/muse-glimmer.md 11.28). A global layer has kv_ctx = ctx slots and no
// ring. For each KV head: the rows [kv_ctx][128] int8, then the scales [kv_ctx][4] f16 (one for 32 dims): 136 bytes for each key.
// K can have the same layout (-ctk q8_0): then K and Q are multiplied by H_128 (the scores do not change).
// V is multiplied by the orthonormal Walsh-Hadamard matrix H_128 before the rounding, and the attention output by H_128 again (H^2 = I).
static constexpr int VQ8_ROW = 136;

typedef _Float16 vq8_h2 __attribute__((ext_vector_type(2)));
// 4 int8 * scale -> 4 f16 in two dwords (q + 128 goes into the mantissa of 1024.0, then 1152 is subtracted: exact)
static __device__ __forceinline__ void vq8_deq4(uint32_t x, vq8_h2 s, uint32_t & lo, uint32_t & hi) {
    const uint32_t y = x ^ 0x80808080u;
    const vq8_h2 off = {(_Float16) 1152.f, (_Float16) 1152.f};
    lo = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(vq8_h2, __builtin_amdgcn_perm(0x64646464u, y, 0x04010400u)) - off) * s);
    hi = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(vq8_h2, __builtin_amdgcn_perm(0x64646464u, y, 0x04030402u)) - off) * s);
}
// the dims 8 e .. 8 e + 7 of the keys x (even, or x + 1 not visible) and x + 1 as f16; a key that is not visible gives zeros
static __device__ __forceinline__ void vq8_pair(const uint8_t * __restrict__ vc, size_t kvh, int kv_ctx, int x, int e, bool va, bool vb, uint4 & a, uint4 & b) {
    const uint8_t * vh = vc + kvh * kv_ctx * VQ8_ROW;
    const uint2 * r = (const uint2 *)(vh + (size_t) x * 128 + 8 * e);
    const uint4 sc = *(const uint4 *)(vh + (size_t) kv_ctx * 128 + (size_t) x * 8);
    const uint2 qa = r[0], qb = r[vb ? 16 : 0];
    const int g = e >> 2, sh = (g & 1) * 16;
    const uint32_t wa = ((g & 2 ? sc.y : sc.x) >> sh) & 0xffffu, wb = ((g & 2 ? sc.w : sc.z) >> sh) & 0xffffu;
    const uint32_t ka = va ? ~0u : 0u, kb = vb ? ~0u : 0u;
    const vq8_h2 sa = __builtin_bit_cast(vq8_h2, (wa | wa << 16) & ka), sb = __builtin_bit_cast(vq8_h2, (wb | wb << 16) & kb);
    vq8_deq4(qa.x, sa, a.x, a.y); vq8_deq4(qa.y, sa, a.z, a.w);
    vq8_deq4(qb.x, sb, b.x, b.y); vq8_deq4(qb.y, sb, b.z, b.w);
}
// the dims 8 e .. 8 e + 7 of key x of a q8_0 K cache as f16; sc: its 4 scales
static __device__ __forceinline__ uint2 kq8_scales(const uint8_t * __restrict__ kh, int kv_ctx, int x) { return *(const uint2 *)(kh + (size_t) kv_ctx * 128 + (size_t) x * 8); }
static __device__ __forceinline__ uint4 kq8_row(const uint8_t * __restrict__ kh, int x, int e, uint2 sc) {
    const uint2 q = *(const uint2 *)(kh + (size_t) x * 128 + 8 * e);
    const uint32_t w = ((e & 8 ? sc.y : sc.x) >> (e & 4 ? 16 : 0)) & 0xffffu;
    const vq8_h2 s = __builtin_bit_cast(vq8_h2, w | w << 16);
    uint4 r;
    vq8_deq4(q.x, s, r.x, r.y); vq8_deq4(q.y, s, r.z, r.w);
    return r;
}
