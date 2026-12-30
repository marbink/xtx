// token_embd row access (Q5_K, 256 values per block)
#pragma once
#include "lib/qtypes.h"

typedef T_Q5_K T_EMBD;
static __device__ __forceinline__ const uint8_t * embd_row(const uint8_t * W, int tok) {
    return W + (long long) tok * (2048 / T_EMBD::QK) * T_EMBD::BYTES;
}
// values [32 g, 32 g + 32) of a row
static __device__ __forceinline__ void embd_deq(const uint8_t * row, int g, float * o) {
    constexpr int N = T_EMBD::QK / 32;
    T_EMBD::deq(row + g / N * T_EMBD::BYTES, g % N, o);
}
