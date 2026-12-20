// RDNA3 WMMA (wave32) types and the f16 wrapper, shared by the GEMM and attention templates (split out of prefill.hip in P5
// step 5.3, unchanged).
//
// WMMA fragment layout (wave32, verified by `xtx wmma-test`): for D = A(16x16) * B(16x16) + C
//   A: lane l holds row (l % 16), 16 consecutive K values; B: lane l holds column (l % 16), 16 consecutive K values;
//   lanes 16..31 hold the same data as lanes 0..15. D/C: element v (0..7) of lane l is D[2v + l/16][l % 16].
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "lib/wave.h"

typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 h16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f32x8 wmma(const h16x16 & a, const h16x16 & b, const f32x8 & c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
// exchange of the two 8-half halves of a 16-half WMMA row across the two 16-lane halves (v_permlanex16)
static __device__ __forceinline__ h16x16 frag_mine(uint4 mine, int hi) {
    uint4 oth;
    oth.x = __builtin_amdgcn_permlanex16(0u, mine.x, 0x76543210u, 0xfedcba98u, false, false);
    oth.y = __builtin_amdgcn_permlanex16(0u, mine.y, 0x76543210u, 0xfedcba98u, false, false);
    oth.z = __builtin_amdgcn_permlanex16(0u, mine.z, 0x76543210u, 0xfedcba98u, false, false);
    oth.w = __builtin_amdgcn_permlanex16(0u, mine.w, 0x76543210u, 0xfedcba98u, false, false);
    const uint4 lo = hi ? oth : mine, hh = hi ? mine : oth;
    struct U8 { uint4 a, b; } u{lo, hh};
    return __builtin_bit_cast(h16x16, u);
}
// 16x16 f16 WMMA A/B fragment whose row (lane & 15) starts at p: each half-wave loads 8 of the 16 halves (one b128)
static __device__ __forceinline__ h16x16 frag_x16(const _Float16 * p, int hi) { return frag_mine(*(const uint4 *)(p + hi * 8), hi); }
// the same fragment with a full-row load (two b128 loads per lane, no permlane): lane (col, hi) holds row col = p[0..7], p[8..15]
static __device__ __forceinline__ h16x16 frag_x16f(const _Float16 * p) {
    struct U8 { uint4 a, b; } u{*(const uint4 *)p, *(const uint4 *)(p + 8)};
    return __builtin_bit_cast(h16x16, u);
}
