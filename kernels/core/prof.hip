// Integrated profiler kernels (src/prof.rs). Only launched while profiling (--profile / XTX_PROFILE); a build without
// profiling never loads this module.
//
// xtx_stamp: one wave, launched after every profiled kernel (also inside captured graphs). It appends one record to a
// device log: [id, n, t_lo, t_hi, payload[n]] where t = wall_clock64() at the stamp's start (constant 100 MHz counter,
// independent of the shader clock) and payload = n ints copied from src (routed expert ids, positions, expert counts:
// the data-dependent part of a launch's byte count). log[0] = cursor in words (atomic), records start at word 4.
// Records past cap_words are dropped (the cursor still advances, so the host sees the overflow).
#include <hip/hip_runtime.h>

extern "C" __global__ void __launch_bounds__(64) xtx_stamp(unsigned int * __restrict__ log, unsigned int cap_words, unsigned int id,
                                                           const int * __restrict__ src, int n) {
    __shared__ unsigned int base;
    const unsigned long long t = wall_clock64();
    if (threadIdx.x == 0) base = atomicAdd(log, 4u + (unsigned) n) + 4u;
    __syncthreads();
    const unsigned int b = base;
    if ((unsigned long long) b + 4u + (unsigned) n > cap_words) return;
    if (threadIdx.x == 0) { log[b] = id; log[b + 1] = (unsigned) n; log[b + 2] = (unsigned) t; log[b + 3] = (unsigned) (t >> 32); }
    for (int i = threadIdx.x; i < n; i += 64) log[b + 4 + i] = (unsigned) src[i];
}

// Calibration: peak WMMA f16 throughput (no memory traffic). Each wave runs `iters` x 8 independent
// v_wmma_f32_16x16x16_f16 (8 accumulators, so the issue rate and not the dependency latency limits).
typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
extern "C" __global__ void __launch_bounds__(256) xtx_wmma_peak(int iters, float * __restrict__ out) {
    h16x16 a, b;
    for (int i = 0; i < 16; i++) { a[i] = (_Float16) (0.001f * (threadIdx.x + i)); b[i] = (_Float16) (0.002f * (i + 1)); }
    f32x8 c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
    for (int it = 0; it < iters; it++) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c3);
        c4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c4);
        c5 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c5);
        c6 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c6);
        c7 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c7);
    }
    const float s = c0[0] + c1[1] + c2[2] + c3[3] + c4[4] + c5[5] + c6[6] + c7[7];
    if (s == 1234.5f) out[0] = s;
}

// Calibration: a kernel that runs for `ticks` of wall_clock64 in one wave (boundary / stamp tests with a known body)
extern "C" __global__ void xtx_prof_spin(long long ticks, int * out) {
    const long long t0 = wall_clock64();
    long long t = t0;
    while (t - t0 < ticks) t = wall_clock64();
    if (t == 0) out[0] = 1;
}

// Launch-overhead probe (XTX_PAD_NOOP / prof-calib): does nothing while keeping its argument alive
extern "C" __global__ void xtx_noop(int * p, int n) {
    if (n < 0 && blockIdx.x == 0 && threadIdx.x == 0) p[0] = n;
}
