// Infinity Cache study microbenchmarks (src/ic.rs, xtx ic-bench). Not used by the model.
//
// ic_chase: one lane follows a pointer chain (u32 word index of the next node) for `hops` steps: latency per dependent
//   load. The chain visits one node per 128-byte line in a random order (host-built), so every hop is a new line.
// ic_read: grid-strided b128 streaming read (4 loads in flight per thread), the xor stored only if impossible.
// ic_write: grid-strided b128 streaming write of a value (read-after-write tests).
// ic_read_nt: ic_read with __builtin_nontemporal_load (gfx1100: "slc dlc", the XTX_NT policy).
#include <hip/hip_runtime.h>

extern "C" __global__ void __launch_bounds__(64) ic_chase(const unsigned * __restrict__ next, long long hops, unsigned start, unsigned * __restrict__ out) {
    if (threadIdx.x != 0) return;
    unsigned i = start;
    for (long long h = 0; h < hops; ++h) i = next[i];
    out[0] = i;
}

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
extern "C" __global__ void __launch_bounds__(256) ic_read(const u32x4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    unsigned acc = 0; const long long s = (long long) gridDim.x * 256;
    long long i = (long long) blockIdx.x * 256 + threadIdx.x;
    for (; i + 3 * s < n16; i += 4 * s) {
        const u32x4 v0 = p[i], v1 = p[i + s], v2 = p[i + 2 * s], v3 = p[i + 3 * s];
        acc ^= (v0.x ^ v1.y) + (v2.z ^ v3.w);
    }
    for (; i < n16; i += s) { const u32x4 v = p[i]; acc ^= v.x ^ v.w; }
    if (acc == 0x9e3779b9u) out[0] = acc;
}
extern "C" __global__ void __launch_bounds__(256) ic_read_nt(const u32x4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    unsigned acc = 0; const long long s = (long long) gridDim.x * 256;
    long long i = (long long) blockIdx.x * 256 + threadIdx.x;
    for (; i + 3 * s < n16; i += 4 * s) {
        const u32x4 v0 = __builtin_nontemporal_load(p + i), v1 = __builtin_nontemporal_load(p + i + s);
        const u32x4 v2 = __builtin_nontemporal_load(p + i + 2 * s), v3 = __builtin_nontemporal_load(p + i + 3 * s);
        acc ^= (v0.x ^ v1.y) + (v2.z ^ v3.w);
    }
    for (; i < n16; i += s) { const u32x4 v = __builtin_nontemporal_load(p + i); acc ^= v.x ^ v.w; }
    if (acc == 0x9e3779b9u) out[0] = acc;
}
extern "C" __global__ void __launch_bounds__(256) ic_write(u32x4 * __restrict__ p, long long n16, unsigned v) {
    const long long s = (long long) gridDim.x * 256;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i < n16; i += s) p[i] = u32x4{v, v ^ 1u, v ^ 2u, (unsigned) i};
}
extern "C" __global__ void __launch_bounds__(256) ic_write_nt(u32x4 * __restrict__ p, long long n16, unsigned v) {
    const long long s = (long long) gridDim.x * 256;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i < n16; i += s) __builtin_nontemporal_store(u32x4{v, v ^ 1u, v ^ 2u, (unsigned) i}, p + i);
}
extern "C" __global__ void __launch_bounds__(64) ic_chase_nt(const unsigned * __restrict__ next, long long hops, unsigned start, unsigned * __restrict__ out) {
    if (threadIdx.x != 0) return;
    unsigned i = start;
    for (long long h = 0; h < hops; ++h) i = __builtin_nontemporal_load(next + i);
    out[0] = i;
}
