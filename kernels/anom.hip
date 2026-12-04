// Anomaly-list microbenchmarks (src/anom.rs, xtx anom-bench). Not used by the model.
//
// icache: does the first execution of a kernel's code cost time when the code is not in the caches? anom_code_<KB>:
// one wave per workgroup runs KB kilobytes of straight-line code (independent v_add_nc_u32 over 8 registers, 4 bytes
// each), anom_loop_<KB>: the same instruction count from a 32-byte loop body (code always hot after the first lines).
// The _pf variants first set the instruction prefetch distance (s_set_inst_prefetch_distance 3).
//
// ic (Infinity Cache pollution, item 5): anom_stream_p<P>: grid-strided streaming read with 4 global_load_b128 in flight
// per thread with the gfx11 cache-policy bits P (bit 0 glc, bit 1 slc, bit 2 dlc); anom_stream_nt: the same with
// __builtin_nontemporal_load (on gfx1100 it emits "slc dlc", the encoding of p6). anom_reread: plain read of a small buffer (the re-read data).
#include <hip/hip_runtime.h>

#define ADD8 "v_add_nc_u32 %0, %0, %8\n v_add_nc_u32 %1, %1, %8\n v_add_nc_u32 %2, %2, %8\n v_add_nc_u32 %3, %3, %8\n" \
             "v_add_nc_u32 %4, %4, %8\n v_add_nc_u32 %5, %5, %8\n v_add_nc_u32 %6, %6, %8\n v_add_nc_u32 %7, %7, %8\n"
#define CODE_KERNEL(name, PRE, REPS) \
    extern "C" __global__ void __launch_bounds__(64) name(int * out, int c) { \
        unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; \
        asm volatile(PRE ".rept " #REPS "\n" ADD8 ".endr\n" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7) : "v"(c)); \
        if ((a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7) == 0x9e3779b9u) out[0] = 1; }
#define LOOP_KERNEL(name, REPS) \
    extern "C" __global__ void __launch_bounds__(64) name(int * out, int c) { \
        unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7; \
        for (int i = 0; i < (REPS) + (c >> 30); ++i) \
            asm volatile(ADD8 : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(a4), "+v"(a5), "+v"(a6), "+v"(a7) : "v"(c)); \
        if ((a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7) == 0x9e3779b9u) out[0] = 1; }
#define PF "s_set_inst_prefetch_distance 0x3\n"
CODE_KERNEL(anom_code_1, "", 32)
CODE_KERNEL(anom_code_4, "", 128)
CODE_KERNEL(anom_code_16, "", 512)
CODE_KERNEL(anom_code_32, "", 1024)
CODE_KERNEL(anom_code_16_pf, PF, 512)
CODE_KERNEL(anom_code_32_pf, PF, 1024)
LOOP_KERNEL(anom_loop_1, 32)
LOOP_KERNEL(anom_loop_4, 128)
LOOP_KERNEL(anom_loop_16, 512)
LOOP_KERNEL(anom_loop_32, 1024)

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
#define LD4(POL) \
    asm volatile("global_load_b128 %0, %4, off" POL "\n global_load_b128 %1, %5, off" POL "\n global_load_b128 %2, %6, off" POL \
                 "\n global_load_b128 %3, %7, off" POL "\n s_waitcnt vmcnt(0)" \
                 : "=&v"(v0), "=&v"(v1), "=&v"(v2), "=&v"(v3) : "v"(p + i), "v"(p + i + s), "v"(p + i + 2 * s), "v"(p + i + 3 * s) : "memory")
#define STREAM_KERNEL(name, POL) \
    extern "C" __global__ void __launch_bounds__(256) name(const u32x4 * __restrict__ p, long long n16, unsigned * __restrict__ out) { \
        unsigned acc = 0; const long long s = (long long) gridDim.x * 256; \
        for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i + 3 * s < n16; i += 4 * s) { \
            u32x4 v0, v1, v2, v3; LD4(POL); \
            acc ^= v0.x ^ v1.y ^ v2.z ^ v3.w; } \
        if (acc == 0x9e3779b9u) out[0] = acc; }
STREAM_KERNEL(anom_stream_p0, "")
STREAM_KERNEL(anom_stream_p1, " glc")
STREAM_KERNEL(anom_stream_p2, " slc")
STREAM_KERNEL(anom_stream_p3, " glc slc")
STREAM_KERNEL(anom_stream_p4, " dlc")
STREAM_KERNEL(anom_stream_p5, " glc dlc")
STREAM_KERNEL(anom_stream_p6, " slc dlc")
STREAM_KERNEL(anom_stream_p7, " glc slc dlc")
extern "C" __global__ void __launch_bounds__(256) anom_stream_nt(const u32x4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    unsigned acc = 0; const long long s = (long long) gridDim.x * 256;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i + 3 * s < n16; i += 4 * s) {
        const u32x4 v0 = __builtin_nontemporal_load(p + i), v1 = __builtin_nontemporal_load(p + i + s);
        const u32x4 v2 = __builtin_nontemporal_load(p + i + 2 * s), v3 = __builtin_nontemporal_load(p + i + 3 * s);
        acc ^= (v0.x ^ v0.y ^ v0.z ^ v0.w) + (v1.x ^ v1.y ^ v1.z ^ v1.w) + (v2.x ^ v2.y ^ v2.z ^ v2.w) + (v3.x ^ v3.y ^ v3.z ^ v3.w);
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}
extern "C" __global__ void __launch_bounds__(256) anom_reread(const u32x4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    unsigned acc = 0;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i < n16; i += (long long) gridDim.x * 256) { const u32x4 v = p[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[0] = acc;
}
