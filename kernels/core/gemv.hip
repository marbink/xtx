// Batch-1 GEMV y = W x for GGML-quantised W (row-major blocks, rows of K elements) on gfx1100 (wave32).
// Structure follows llama.cpp mmvq (MIT, (c) the ggml authors, see vendor/LICENSE.ggml): x is first quantised to int8
// with one f32 scale per 32 values (quantize_q8), then every thread accumulates int8 dot products (v_dot4_i32_iu8) of
// whole work units (32 weights, or 64/128 with the Wide<>/_X4 decoders). Per-type unit decoders are in qtypes.h.
//
// Kernel families (host-side selection and tuned defaults in src/qk.rs):
//   gemv_<t>_t<TPR>_w<NW>_u<U>   direct: each lane loads + decodes its units, unit loop unrolled U times (the defaults)
//   gemvp_<t>_t<TPR>_w<NW>_p<PF> LDS-staged x/table, software pipelined with prefetch distance PF (measured slower)
//   gemvraw_<t>_t8               load-only probe (same loads, no decode, wrong output) used to calibrate access patterns
//   gemvf_<t>_t16                f32-activation path (dequant + FMA), used for F32/BF16 and for the q8-vs-f32 comparison
// Work split: TPR lanes of a wave share one row (TPR in 4/8/16/32), a wave covers 32/TPR rows, a workgroup NW waves.
// MoE: blockIdx.y is the expert slot; W of expert ids[slot] starts at W + ids[slot]*expert_stride bytes; x of slot s is
// at xq + s*x_stride (x_stride = 0: shared input), y of slot s at y + s*nrows.
#include "lib/qtypes.h"

// ---------------------------------------------------------------- x -> int8 + per-32 scale (llama.cpp quantize_q8_1 rounding)
extern "C" __global__ void __launch_bounds__(256) quantize_q8(const float * __restrict__ x, int8_t * __restrict__ xq,
                                                              float * __restrict__ xd, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float v = i < n ? x[i] : 0.f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.f;
    if (i < n) {
        xq[i] = amax == 0.f ? 0 : (int8_t) roundf(v / d);
        if ((threadIdx.x & 31) == 0) xd[i / 32] = d;
    }
}

// lane <-> lane ^ O exchange without LDS (Opt 2): DPP row_xmask for O < 16, v_permlanex16 for O = 16; the same values as
// __shfl_xor(v, O, 32) (ds_bpermute), so the row sums are bit-identical
template <int O> static __device__ __forceinline__ float xshf(float v) {
    const int i = __float_as_int(v);
    if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xfedcba98u, false, false));
    else return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 + O, 0xf, 0xf, false));
}
template <int TPR>
static __device__ __forceinline__ float reduce_row(float v) {
    if constexpr (TPR >= 32) v += xshf<16>(v);
    if constexpr (TPR >= 16) v += xshf<8>(v);
    if constexpr (TPR >= 8) v += xshf<4>(v);
    if constexpr (TPR >= 4) v += xshf<2>(v);
    if constexpr (TPR >= 2) v += xshf<1>(v);
    return v;
}

// ---------------------------------------------------------------- int8 path
// bx = row-group (workgroup) index, slot = expert slot (blockIdx.x / blockIdx.y in the plain kernels)
template <class T, int TPR, int NW, int UNR>
static __device__ __forceinline__ void gemv_q8_core(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, long long estride,
        const int * __restrict__ ids, int xstride, int xsh, int bx, int slot) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (bx * NW + wave) * (32 / TPR) + lane / TPR;
    const int sub = lane % TPR;
    const int nblk = K / T::QK;
    const uint8_t * w = W + (long long)(ids ? ids[slot] : 0) * estride + (long long) row * nblk * T::BYTES;
    xq += (long long)(slot >> xsh) * xstride;
    xd += (long long)(slot >> xsh) * xstride / 32;
    float acc = 0.f;
    if (row < nrows) {
        const int nunits = nblk * T::UNITS;
#pragma unroll UNR
        for (int t = sub; t < nunits; t += TPR) {
            const int blk = t / T::UNITS, u = t % T::UNITS;
            acc += dot<T>(w + blk * T::BYTES, u, xq + blk * T::QK, xd + blk * (T::QK / 32), T::TAB());
        }
    }
    acc = reduce_row<TPR>(acc);
    if (sub == 0 && row < nrows) y[(long long) slot * nrows + row] = acc;
}
template <class T, int TPR, int NW, int UNR>
static __device__ __forceinline__ void gemv_q8_impl(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, long long estride,
        const int * __restrict__ ids, int xstride, int xsh) {
    gemv_q8_core<T, TPR, NW, UNR>(W, xq, xd, y, K, nrows, estride, ids, xstride, xsh, blockIdx.x, blockIdx.y);
}

// ---------------------------------------------------------------- int8 path, LDS-staged and software-pipelined
// The workgroup first copies the type's lookup table and the q8 activations (of every slot if x_stride != 0) into LDS,
// so the main loop's only global loads are weight bytes (vmcnt) while x and table reads are LDS (lgkmcnt). Each lane
// then walks a flat stream of units over `per` consecutive (slot, row group) items and loads the raw bytes of unit
// j+PF before computing unit j, so DRAM latency overlaps the decode/dot work. Requires TPR to divide the units per row
// (host checks). Dynamic LDS: TAB_BYTES + nx*(K + K/8), nx = x_stride ? nslots : 1.
template <class T, int TPR, int NW, int PF>
static __device__ __forceinline__ void gemv_pipe_impl(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq_g,
        const float * __restrict__ xd_g, float * __restrict__ y, int K, int nrows, long long estride,
        const int * __restrict__ ids, int xstride, int nslots, int per) {
    extern __shared__ __attribute__((aligned(16))) uint8_t lds[];
    const int nx = xstride ? nslots : 1;
    uint8_t * tab = lds;
    int8_t * xs = (int8_t *)(lds + T::TAB_BYTES);
    float * xds = (float *)(lds + T::TAB_BYTES + nx * K);
    const int tid = threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    for (int i = tid * 16; i < T::TAB_BYTES; i += NW * 32 * 16) *(uint4 *)(tab + i) = *(const uint4 *)(T::TAB() + i);
    for (int s = 0; s < nx; ++s) {
        for (int i = tid * 16; i < K; i += NW * 32 * 16) *(int4 *)(xs + s * K + i) = *(const int4 *)(xq_g + (long long) s * xstride + i);
        for (int i = tid; i < K / 32; i += NW * 32) xds[s * (K / 32) + i] = xd_g[(long long) s * xstride / 32 + i];
    }
    __syncthreads();

    constexpr int RPW = NW * 32 / TPR;
    const int ngroups = (nrows + RPW - 1) / RPW;
    const int total = nslots * ngroups;
    const int begin = blockIdx.x * per;
    const int nitems = min(total, begin + per) - begin;
    const int nblk = K / T::QK;
    const int nunits = nblk * T::UNITS;
    const int lupl = __builtin_ctz(nunits / TPR);  // log2(units per lane per row), power of two
    const int upl = 1 << lupl;
    const int sub = lane % TPR, rsub = wave * (32 / TPR) + lane / TPR;
    const long long row_bytes = (long long) nblk * T::BYTES;
    const int N = nitems << lupl;

    // address of the block holding unit j of this lane's stream
    auto unit_ptr = [&](int j, int & t) -> const uint8_t * {
        const int item = begin + (j >> lupl);
        const int slot = item / ngroups, g = item - slot * ngroups;
        const int row = min(g * RPW + rsub, nrows - 1);
        t = sub + (j & (upl - 1)) * TPR;
        return W + (long long)(ids ? ids[slot] : 0) * estride + row * row_bytes + (t / T::UNITS) * T::BYTES;
    };
    // PF+1 register buffers, loop unrolled by PF+1 so that buffer indices are static: unit j+PF is loaded into the
    // buffer that unit j-1 just released, and no in-flight load result is ever moved (a move would force a vmcnt wait)
    typename T::R r[PF + 1];
#pragma unroll
    for (int i = 0; i < PF; ++i) { int t; const uint8_t * p = unit_ptr(min(i, N - 1), t); r[i] = T::load(p, t % T::UNITS); }
    float acc = 0.f;
    for (int j0 = 0; j0 < N; j0 += PF + 1) {
#pragma unroll
        for (int i = 0; i <= PF; ++i) {
            const int j = j0 + i;
            { int t; const uint8_t * p = unit_ptr(min(j + PF, N - 1), t); r[(i + PF) % (PF + 1)] = T::load(p, t % T::UNITS); }
            // keep the scheduler from hoisting the use of r[i] above the prefetch loads (that forces vmcnt(0) first)
            __builtin_amdgcn_sched_barrier(0);
            if (j < N) {
                const int item = begin + (j >> lupl);
                const int slot = item / ngroups;
                const int t = sub + (j & (upl - 1)) * TPR;
                const int blk = t / T::UNITS;
                const int xo = xstride ? slot * K : 0;
                acc += T::dotr(r[i], t % T::UNITS, xs + xo + blk * T::QK, xds + xo / 32 + blk * (T::QK / 32), tab);
                if ((j & (upl - 1)) == upl - 1) {
                    acc = reduce_row<TPR>(acc);
                    const int g = item - slot * ngroups;
                    const int row = g * RPW + rsub;
                    if (sub == 0 && row < nrows) y[(long long) slot * nrows + row] = acc;
                    acc = 0.f;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- f32 path (for the int8-vs-f32 comparison only)
template <class T, int TPR, int NW>
static __device__ __forceinline__ void gemv_f32_impl(const uint8_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ y, int K, int nrows, long long estride, const int * __restrict__ ids, int xstride) {
    const int slot = blockIdx.y;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (blockIdx.x * NW + wave) * (32 / TPR) + lane / TPR;
    const int sub = lane % TPR;
    const int nblk = K / T::QK;
    constexpr int GPB = T::QK / 32;
    const uint8_t * w = W + (long long)(ids ? ids[slot] : 0) * estride + (long long) row * nblk * T::BYTES;
    x += (long long) slot * xstride;
    float acc = 0.f;
    if (row < nrows) {
        for (int g = sub; g < K / 32; g += TPR) {
            float o[32];
            T::deq(w + (g / GPB) * T::BYTES, g % GPB, o);
            const float4 * x4 = (const float4 *)(x + 32 * g);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 v = x4[i];
                acc += o[4*i] * v.x + o[4*i + 1] * v.y + o[4*i + 2] * v.z + o[4*i + 3] * v.w;
            }
        }
    }
    acc = reduce_row<TPR>(acc);
    if (sub == 0 && row < nrows) y[(long long) slot * nrows + row] = acc;
}

// ---------------------------------------------------------------- calibration: same weight loads, no decode (probe)
// Loads exactly the bytes the direct kernel loads for type T (T::load) but replaces the decode + dot by an xor, to tell
// apart access-pattern limits from decode/issue limits. Output is garbage.
template <class T>
struct RawProbe : T {
    static __device__ __forceinline__ float dotr(const typename T::R & r, int, const int8_t *, const float *, const uint8_t *) {
        const uint32_t * w = (const uint32_t *) &r;
        uint32_t a = 0;
#pragma unroll
        for (int i = 0; i < (int)(sizeof(r) / 4); ++i) a ^= w[i];
        return (float) a;
    }
};
#define PROBE_KERNEL(name, T) \
    extern "C" __global__ void __launch_bounds__(128) gemvraw_##name##_t8(const uint8_t * W, const int8_t * xq, const float * xd, \
        float * y, int K, int nrows, long long es, const int * ids, int xs, int xsh) { gemv_q8_impl<RawProbe<T>, 8, 4, 2>(W, xq, xd, y, K, nrows, es, ids, xs, xsh); }

#define GEMV_WIDE_KERNELS(name, T) \
    GEMV_ONE(name, T, 4, 4, 1) GEMV_ONE(name, T, 4, 4, 2) \
    GEMV_ONE(name, T, 8, 4, 1) GEMV_ONE(name, T, 8, 4, 2) \
    GEMV_ONE(name, T, 16, 4, 1) GEMV_ONE(name, T, 16, 4, 2) \
    GEMV_PIPE_ONE(name, T, 4, 4, 1) GEMV_PIPE_ONE(name, T, 8, 4, 1) GEMV_PIPE_ONE(name, T, 16, 4, 1) \
    PROBE_KERNEL(name, T)
#define GEMV_ONE(name, T, TPR, NW, UNR) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemv_##name##_t##TPR##_w##NW##_u##UNR(const uint8_t * W, \
        const int8_t * xq, const float * xd, float * y, int K, int nrows, long long es, const int * ids, int xs, int xsh) { \
        gemv_q8_impl<T, TPR, NW, UNR>(W, xq, xd, y, K, nrows, es, ids, xs, xsh); }
#define GEMV_TPR(name, T, NW, UNR) GEMV_ONE(name, T, 8, NW, UNR) GEMV_ONE(name, T, 16, NW, UNR) GEMV_ONE(name, T, 32, NW, UNR)
#define GEMV_PIPE_ONE(name, T, TPR, NW, PF) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemvp_##name##_t##TPR##_w##NW##_p##PF(const uint8_t * W, \
        const int8_t * xq, const float * xd, float * y, int K, int nrows, long long es, const int * ids, int xs, int ns, int per) { \
        gemv_pipe_impl<T, TPR, NW, PF>(W, xq, xd, y, K, nrows, es, ids, xs, ns, per); }
#define GEMV_PIPE_TPR(name, T, NW, PF) GEMV_PIPE_ONE(name, T, 8, NW, PF) GEMV_PIPE_ONE(name, T, 16, NW, PF) GEMV_PIPE_ONE(name, T, 32, NW, PF)
#define GEMV_KERNELS(name, T) \
    GEMV_PIPE_TPR(name, T, 2, 1) GEMV_PIPE_TPR(name, T, 4, 1) GEMV_PIPE_TPR(name, T, 2, 3) GEMV_PIPE_TPR(name, T, 4, 3) \
    GEMV_TPR(name, T, 2, 1) GEMV_TPR(name, T, 2, 2) GEMV_TPR(name, T, 2, 4) \
    GEMV_TPR(name, T, 4, 1) GEMV_TPR(name, T, 4, 2) GEMV_TPR(name, T, 4, 4) \
    GEMVF_KERNELS(name, T)
#define GEMVF_KERNELS(name, T) \
    extern "C" __global__ void __launch_bounds__(128) gemvf_##name##_t16(const uint8_t * W, const float * x, \
        float * y, int K, int nrows, long long es, const int * ids, int xs) { gemv_f32_impl<T, 16, 4>(W, x, y, K, nrows, es, ids, xs); }
XTX_FOR_TYPES(GEMV_KERNELS)
XTX_FOR_WIDE_TYPES(GEMV_WIDE_KERNELS)
XTX_FOR_TYPES(PROBE_KERNEL)
XTX_FOR_FLOAT_TYPES(GEMVF_KERNELS)
GEMVF_KERNELS(f16, T_F16)


// ---------------------------------------------------------------- batched dense GEMV (speculative verify, NB = 2..5 tokens; 5: Opt 7)
// Same lane/unit mapping, accumulation order and row reduction as gemv_q8_impl, so the result for every token is
// bit-identical to the batch-1 kernel of the same (T, TPR); the weight unit is loaded once and dotted with the NB
// activation vectors (token b: xq + b*xtok, xd + b*xtok/32, y + b*ytok).
template <class T, int TPR, int NW, int UNR, int NB>
static __device__ __forceinline__ void gemvb_core(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, int xtok, int ytok, int bx) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (bx * NW + wave) * (32 / TPR) + lane / TPR;
    const int sub = lane % TPR;
    const int nblk = K / T::QK;
    const uint8_t * w = W + (long long) row * nblk * T::BYTES;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    if (row < nrows) {
        const int nunits = nblk * T::UNITS;
#pragma unroll UNR
        for (int t = sub; t < nunits; t += TPR) {
            const int blk = t / T::UNITS, u = t % T::UNITS;
            const typename T::R r = T::load(w + blk * T::BYTES, u);
#pragma unroll
            for (int b = 0; b < NB; ++b)
                acc[b] += T::dotr(r, u, xq + (long long) b * xtok + blk * T::QK, xd + (long long) b * xtok / 32 + blk * (T::QK / 32), T::TAB());
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float a = reduce_row<TPR>(acc[b]);
        if (sub == 0 && row < nrows) y[(long long) b * ytok + row] = a;
    }
}
template <class T, int TPR, int NW, int UNR, int NB>
static __device__ __forceinline__ void gemvb_impl(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, int xtok, int ytok) {
    gemvb_core<T, TPR, NW, UNR, NB>(W, xq, xd, y, K, nrows, xtok, ytok, blockIdx.x);
}
// From NB = 4 the compiler's default (16 waves per SIMD, at most 96 VGPRs) issues the loads of the weights and of each token one after the
// other, with a wait between them. WAVES_NB lets it use the registers of 10 (8) waves, so all loads go out first, as for NB <= 3. Same arithmetic.
#define WAVES_NB(NB) __attribute__((amdgpu_waves_per_eu(1, (NB) >= 6 ? 8 : (NB) >= 4 ? 10 : 16)))
#define GEMVB_ONE(name, T, TPR, NW, UNR, NB) \
    extern "C" __global__ void __launch_bounds__(NW * 32) WAVES_NB(NB) gemvb##NB##_##name##_t##TPR##_w##NW##_u##UNR(const uint8_t * W, \
        const int8_t * xq, const float * xd, float * y, int K, int nrows, int xtok, int ytok) { \
        gemvb_impl<T, TPR, NW, UNR, NB>(W, xq, xd, y, K, nrows, xtok, ytok); }
#define GEMVB(name, T, TPR, NW, UNR) GEMVB_ONE(name, T, TPR, NW, UNR, 2) GEMVB_ONE(name, T, TPR, NW, UNR, 3) GEMVB_ONE(name, T, TPR, NW, UNR, 4) \
    GEMVB_ONE(name, T, TPR, NW, UNR, 5)
#define GEMVB8(name, T, TPR, NW, UNR) GEMVB(name, T, TPR, NW, UNR) GEMVB_ONE(name, T, TPR, NW, UNR, 6) GEMVB_ONE(name, T, TPR, NW, UNR, 7) \
    GEMVB_ONE(name, T, TPR, NW, UNR, 8)
// the default configurations of src/qk.rs default_cfg (the batch kernels exist only for those)
GEMVB(iq2_s_x2, T_IQ2_S_X2, 16, 4, 1)
GEMVB8(iq3_s_x2, T_IQ3_S_X2, 16, 4, 1)
GEMVB8(iq3_s_x2, T_IQ3_S_X2, 8, 4, 1)
GEMVB8(iq4_xs, T_IQ4_XS, 16, 4, 2)
GEMVB(q2_k_x4, T_Q2_K_X4, 16, 4, 1)
GEMVB(q3_k_x4, T_Q3_K_X4, 4, 4, 1)
GEMVB(q3_k_x4, T_Q3_K_X4, 16, 4, 1)
// Q6_K: full configuration set for bench-gemv --nb sweeps
#define GEMVB_SWEEP(name, T, TPR) GEMVB(name, T, TPR, 2, 1) GEMVB(name, T, TPR, 2, 2) GEMVB(name, T, TPR, 4, 1) GEMVB(name, T, TPR, 4, 2)
GEMVB_SWEEP(q6_k, T_Q6_K, 8) GEMVB_SWEEP(q6_k, T_Q6_K, 16) GEMVB_SWEEP(q6_k, T_Q6_K, 32)
GEMVB_ONE(q6_k, T_Q6_K, 16, 4, 1, 6) GEMVB_ONE(q6_k, T_Q6_K, 16, 4, 1, 7) GEMVB_ONE(q6_k, T_Q6_K, 16, 4, 1, 8)
GEMVB_ONE(q6_k, T_Q6_K, 32, 4, 2, 6) GEMVB_ONE(q6_k, T_Q6_K, 32, 4, 2, 7) GEMVB_ONE(q6_k, T_Q6_K, 32, 4, 2, 8)
GEMVB(q6_k_x4, T_Q6_K_X4, 4, 4, 1) GEMVB(q6_k_x4, T_Q6_K_X4, 4, 4, 2) GEMVB(q6_k_x4, T_Q6_K_X4, 8, 4, 1) GEMVB(q6_k_x4, T_Q6_K_X4, 8, 4, 2)
GEMVB(q6_k_x4, T_Q6_K_X4, 16, 4, 1) GEMVB(q6_k_x4, T_Q6_K_X4, 16, 4, 2)
GEMVB8(q8_0, T_Q8_0, 16, 2, 1)
GEMVB8(q8_0, T_Q8_0, 32, 4, 2)
GEMVB(q8_0, T_Q8_0, 16, 4, 2)
GEMVB(q8_0, T_Q8_0, 8, 4, 2)
// types at their host default configurations (verify batches, up to BMAX=8)
GEMVB8(iq3_xxs_x2, T_IQ3_XXS_X2, 16, 4, 1)
GEMVB8(q4_k_x4, T_Q4_K_X4, 16, 4, 1)
GEMVB8(q4_k_x4, T_Q4_K_X4, 4, 4, 1)
GEMVB8(iq4_nl, T_IQ4_NL, 16, 4, 2)
GEMVB8(iq4_nl, T_IQ4_NL, 32, 4, 2)
GEMVB8(q5_k, T_Q5_K, 32, 4, 1)

// two dense matrices of different types with the same input in one launch (Q in Q6_K, K | V in Q8_0): workgroups 0 .. ga - 1 do A,
// the next ones do B, whose output rows follow those of A. The arithmetic is that of the two single launches (their default configurations)
#define GEMVB2_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, NB) \
    extern "C" __global__ void __launch_bounds__(NW * 32) WAVES_NB(NB) gemv2b##NB##_##nA##__##nB(const uint8_t * WA, const uint8_t * WB, \
        const int8_t * xq, const float * xd, float * y, int K, int nrowsA, int nrowsB, int xtok, int ytok) { \
        const int ga = nrowsA / (NW * (32 / TPRA)), bx = blockIdx.x; \
        if (bx < ga) gemvb_core<TA, TPRA, NW, UNRA, NB>(WA, xq, xd, y, K, nrowsA, xtok, ytok, bx); \
        else gemvb_core<TB, TPRB, NW, UNRB, NB>(WB, xq, xd, y + nrowsA, K, nrowsB, xtok, ytok, bx - ga); }
#define GEMVB2(NB) GEMVB2_ONE(q6_k, T_Q6_K, 32, 2, q8_0, T_Q8_0, 32, 2, 4, NB)
GEMVB2(1) GEMVB2(2) GEMVB2(3) GEMVB2(4) GEMVB2(5) GEMVB2(6) GEMVB2(7) GEMVB2(8)

// ---------------------------------------------------------------- MoE slots + dense GEMV in one launch (Opt 1)
// The routed-expert GEMV (type TA, nslots expert slots = blockIdx.y < nslots) and the shared-expert dense GEMV over NB
// tokens (type TB, typically Q6_K, extra y slices) run in one launch: the shared-expert matrices are small (0.86-1.7 MB),
// so as separate launches they cost mostly launch/ramp/tail time. Each part runs exactly the code of its stand-alone
// kernel (gemv_q8_core / gemvb_core with the same template arguments), so the results are bit-identical to the
// two-launch sequence. Both parts must use the same NW (workgroup size).
template <class TA, int TPRA, int UNRA, class TB, int TPRB, int UNRB, int NW, int NB>
static __device__ __forceinline__ void gemv_fused_impl(
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA,
        const int * idsA, int xsA, int xshA, int nslotsA,
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok) {
    if ((int) blockIdx.y < nslotsA) {
        if ((int) blockIdx.x * NW * (32 / TPRA) >= nrowsA) return;
        gemv_q8_core<TA, TPRA, NW, UNRA>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, blockIdx.x, blockIdx.y);
        return;
    }
    const int bx = ((int) blockIdx.y - nslotsA) * gridDim.x + blockIdx.x;
    if (bx * NW * (32 / TPRB) >= nrowsB) return;
    gemvb_core<TB, TPRB, NW, UNRB, NB>(WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok, bx);
}
#define GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, NB) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemvfu##NB##_##nA##_t##TPRA##_w##NW##_u##UNRA##__##nB##_t##TPRB##_w##NW##_u##UNRB( \
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA, \
        const int * idsA, int xsA, int xshA, int nslotsA, \
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok) { \
        gemv_fused_impl<TA, TPRA, UNRA, TB, TPRB, UNRB, NW, NB>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, nslotsA, \
            WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok); }
#define GEMVFU(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 1) \
    GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 2) GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 3) \
    GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 4) GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 5)
#define GEMVFU8(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFU(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) \
    GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 6) GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 7) \
    GEMVFU_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 8)
// combinations of src/qk.rs default_cfg that occur in the MoE models (routed gate/up + shared gate/up, routed down + shared down)
GEMVFU(iq2_s_x2, T_IQ2_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFU(iq3_s_x2, T_IQ3_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFU(q2_k_x4, T_Q2_K_X4, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFU(iq3_s_x2, T_IQ3_S_X2, 8, 1, q6_k, T_Q6_K, 16, 1, 4)
GEMVFU(iq4_xs, T_IQ4_XS, 16, 2, q6_k, T_Q6_K, 16, 1, 4)
GEMVFU(q3_k_x4, T_Q3_K_X4, 4, 1, q6_k, T_Q6_K, 16, 1, 4)
// shared expert (Q8_0): down K = 512 runs at NW = 4 inside the routed kernel's workgroup (its stand-alone config is
// (16, 2, 1)); the per-row work depends only on TPR / UNR, so the rows are those of gemv_q8_0_t16_w2_u1 (src/core/quant/gemv.rs, MoE fuse switch)
GEMVFU8(iq3_s_x2, T_IQ3_S_X2, 8, 1, q8_0, T_Q8_0, 16, 1, 4)
GEMVFU8(q4_k_x4, T_Q4_K_X4, 4, 1, q8_0, T_Q8_0, 16, 1, 4)
GEMVFU8(iq4_xs, T_IQ4_XS, 16, 2, q8_0, T_Q8_0, 16, 1, 4)

// ---------------------------------------------------------------- MoE expert dedup across the verify tokens (Opt 4)
// Same slot grid as gemv_q8_core (blockIdx.y = expert slot s; token s >> 3, every token owns 8 consecutive slots), but an
// expert chosen by several tokens of the batch is read by fewer workgroups: the slots holding expert e are ranked in slot
// order (top-8 experts of one token are distinct, so at most one slot per token) and the workgroup of an even-ranked slot
// also computes the next-ranked slot (pairs: rank 0+1, 2+3, 4); odd-ranked slots exit at once. The pairing is derived
// from ids on the device (one ids load + two ballots per wave): no host sync, fixed grid, works inside the captured round.
// Per slot the lane mapping, unit order, accumulation and row reduction are those of gemv_q8_core (one weight load, 1-2
// dot products as in gemvb_core), so every slot's output is bit-identical to the batch-1 kernel and lands where it did
// (y + slot*nrows): moe_act / combine are unchanged.
// Measured (moe-bench, real routing, cold): groups of 3 or all tokens of an expert per workgroup are slower than pairs;
// a per-unit "has a partner" branch inside one loop was ~20% slower than the old kernel; the 1-slot and 2-slot loops
// must be separate instantiations, and this exact form (n counted over sl[NBX], if-chain) measured 3.5 us/layer faster
// than an equivalent two-way branch on `rest` (which ran 1 us slower than the old kernel: code generation, not semantics).
template <class T, int TPR, int NW, int UNR, int N>
static __device__ __forceinline__ void gemv_dd_n(const uint8_t * __restrict__ We, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, int xstride, int xsh, int bx, const int * sl) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (bx * NW + wave) * (32 / TPR) + lane / TPR;
    const int sub = lane % TPR;
    const int nblk = K / T::QK;
    const uint8_t * w = We + (long long) row * nblk * T::BYTES;
    const int8_t * xs[N]; const float * ds[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { const long long xo = (long long)(sl[j] >> xsh) * xstride; xs[j] = xq + xo; ds[j] = xd + xo / 32; }
    float acc[N];
#pragma unroll
    for (int j = 0; j < N; ++j) acc[j] = 0.f;
    if (row < nrows) {
        const int nunits = nblk * T::UNITS;
#pragma unroll UNR
        for (int t = sub; t < nunits; t += TPR) {
            const int blk = t / T::UNITS, u = t % T::UNITS;
            const typename T::R r = T::load(w + blk * T::BYTES, u);
#pragma unroll
            for (int j = 0; j < N; ++j) acc[j] += T::dotr(r, u, xs[j] + blk * T::QK, ds[j] + blk * (T::QK / 32), T::TAB());
        }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float a = reduce_row<TPR>(acc[j]);
        if (sub == 0 && row < nrows) y[(long long) sl[j] * nrows + row] = a;
    }
}
template <class T, int TPR, int NW, int UNR, int NBX>
static __device__ __forceinline__ void gemv_dd_core(const uint8_t * __restrict__ W, const int8_t * __restrict__ xq,
        const float * __restrict__ xd, float * __restrict__ y, int K, int nrows, long long estride,
        const int * __restrict__ ids, int xstride, int xsh, int bx, int slot, int nslots) {
    const int e = ids[slot];
    const int l = threadIdx.x & 31;
    const unsigned long long m = (unsigned long long)(uint32_t) __builtin_amdgcn_ballot_w32(l < nslots && ids[l] == e)
        | ((unsigned long long)(uint32_t) __builtin_amdgcn_ballot_w32(l + 32 < nslots && ids[l + 32] == e) << 32);
    const int rank = __builtin_popcountll(m & ((1ull << slot) - 1));
    if (rank % 2) return;
    unsigned long long rest = m & ~(~0ull >> (63 - slot));
    int sl[NBX];   // this slot and its partner (or -1)
    sl[0] = slot;
#pragma unroll
    for (int j = 1; j < NBX; ++j) {
        if (j < 2 && rest) { sl[j] = __builtin_ctzll(rest); rest &= rest - 1; } else sl[j] = -1;
    }
    int n = 1;
#pragma unroll
    for (int j = 1; j < NBX; ++j) n += sl[j] >= 0;
    if (n == 1) gemv_dd_n<T, TPR, NW, UNR, 1>(W + (long long) e * estride, xq, xd, y, K, nrows, xstride, xsh, bx, sl);
    else if (NBX >= 2 && n == 2) gemv_dd_n<T, TPR, NW, UNR, (NBX >= 2 ? 2 : 1)>(W + (long long) e * estride, xq, xd, y, K, nrows, xstride, xsh, bx, sl);
    else if (NBX >= 3 && n == 3) gemv_dd_n<T, TPR, NW, UNR, (NBX >= 3 ? 3 : 1)>(W + (long long) e * estride, xq, xd, y, K, nrows, xstride, xsh, bx, sl);
    else if (NBX >= 4 && n == 4) gemv_dd_n<T, TPR, NW, UNR, (NBX >= 4 ? 4 : 1)>(W + (long long) e * estride, xq, xd, y, K, nrows, xstride, xsh, bx, sl);
    else if (NBX >= 5 && n == 5) gemv_dd_n<T, TPR, NW, UNR, (NBX >= 5 ? 5 : 1)>(W + (long long) e * estride, xq, xd, y, K, nrows, xstride, xsh, bx, sl);
}
// stand-alone (routed experts only; grid (row groups, nslots))
#define GEMVD(name, T, TPR, NW, UNR) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemvd_##name##_t##TPR##_w##NW##_u##UNR(const uint8_t * W, \
        const int8_t * xq, const float * xd, float * y, int K, int nrows, long long es, const int * ids, int xs, int xsh, int nslots) { \
        gemv_dd_core<T, TPR, NW, UNR, 4>(W, xq, xd, y, K, nrows, es, ids, xs, xsh, blockIdx.x, blockIdx.y, nslots); }
GEMVD(iq2_s_x2, T_IQ2_S_X2, 16, 4, 1)
GEMVD(iq3_s_x2, T_IQ3_S_X2, 16, 4, 1)
GEMVD(iq3_s_x2, T_IQ3_S_X2, 8, 4, 1)
GEMVD(iq4_xs, T_IQ4_XS, 16, 4, 2)
GEMVD(q2_k_x4, T_Q2_K_X4, 16, 4, 1)
GEMVD(q3_k_x4, T_Q3_K_X4, 4, 4, 1)
GEMVD(iq3_xxs_x2, T_IQ3_XXS_X2, 16, 4, 1)     // routed experts (verify)
GEMVD(q4_k_x4, T_Q4_K_X4, 16, 4, 1)
GEMVD(q4_k_x4, T_Q4_K_X4, 4, 4, 1)
// fused with the shared-expert GEMV over NB tokens (as gemvfu, Opt 1): routed part deduplicated
template <class TA, int TPRA, int UNRA, class TB, int TPRB, int UNRB, int NW, int NB>
static __device__ __forceinline__ void gemv_fused_dd_impl(
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA,
        const int * idsA, int xsA, int xshA, int nslotsA,
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok) {
    if ((int) blockIdx.y < nslotsA) {
        if ((int) blockIdx.x * NW * (32 / TPRA) >= nrowsA) return;
        gemv_dd_core<TA, TPRA, NW, UNRA, NB>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, blockIdx.x, blockIdx.y, nslotsA);
        return;
    }
    const int bx = ((int) blockIdx.y - nslotsA) * gridDim.x + blockIdx.x;
    if (bx * NW * (32 / TPRB) >= nrowsB) return;
    gemvb_core<TB, TPRB, NW, UNRB, NB>(WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok, bx);
}
#define GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, NB) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemvfd##NB##_##nA##_t##TPRA##_w##NW##_u##UNRA##__##nB##_t##TPRB##_w##NW##_u##UNRB( \
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA, \
        const int * idsA, int xsA, int xshA, int nslotsA, \
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok) { \
        gemv_fused_dd_impl<TA, TPRA, UNRA, TB, TPRB, UNRB, NW, NB>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, nslotsA, \
            WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok); }
#define GEMVFD(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 2) \
    GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 3) GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 4) \
    GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 5)
#define GEMVFD8(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFD(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) \
    GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 6) GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 7) \
    GEMVFD_ONE(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 8)
GEMVFD(iq2_s_x2, T_IQ2_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFD(iq3_s_x2, T_IQ3_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFD(q2_k_x4, T_Q2_K_X4, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFD(iq3_s_x2, T_IQ3_S_X2, 8, 1, q6_k, T_Q6_K, 16, 1, 4)
GEMVFD(iq4_xs, T_IQ4_XS, 16, 2, q6_k, T_Q6_K, 16, 1, 4)
GEMVFD(q3_k_x4, T_Q3_K_X4, 4, 1, q6_k, T_Q6_K, 16, 1, 4)
GEMVFD8(iq3_s_x2, T_IQ3_S_X2, 8, 1, q8_0, T_Q8_0, 16, 1, 4)     // down + shared Q8_0 (see GEMVFU)
GEMVFD8(q4_k_x4, T_Q4_K_X4, 4, 1, q8_0, T_Q8_0, 16, 1, 4)
GEMVFD8(iq4_xs, T_IQ4_XS, 16, 2, q8_0, T_Q8_0, 16, 1, 4)

// ---------------------------------------------------------------- Opt 9: MoE swiglu folded into the gate/up launch
// gemvfa{u,d}<NB>_*: the fused routed + shared gate/up GEMV (gemv_fused_impl / gemv_fused_dd_impl, unchanged) followed by
// a ticket epilogue that replaces the moe_act / moe_act_b launch. Every workgroup counts itself, after its outputs are
// written, on the counter of each output it produced: expert slot s (with the Opt 4 dedup the workgroup of an even-ranked
// slot also produces its partner slot, odd-ranked ones produce nothing) or the shared expert (every token). The
// workgroup that completes a counter computes swiglu + q8 for that output exactly as
// moe_act(_b) (same silu, same 32-value wave_quant groups, lane = value % 32) reading the gate/up rows with device-scope
// loads, and resets the counter. Routed slot s -> aq/ad + s*512 (moe_act_b's (t*8+k)*512), shared token t -> aqs/ads +
// t*512 (decode: aqs = aq + 8*512, as moe_act's slot 8). Bit-identical to the two-launch sequence; one launch less per
// layer pass. The ticket is per 32-value group (8 producers for 8-row workgroups, 16 for the shared expert's 4-row
// ones; one counter per slot measured slower: 128 arrivals on one address + a 512-value tail in one workgroup).
// Counters: cnt[c*16 + group], c = slot (0..nslots) or nslots for the shared expert (zero at start, left zero).
static __device__ __forceinline__ float act_silu(float x) { return x / (1.f + expf(-x)); }   // == model.hip silu
static __device__ __forceinline__ float act_wmax(float v) {
    v = fmaxf(v, xshf<16>(v)); v = fmaxf(v, xshf<8>(v)); v = fmaxf(v, xshf<4>(v)); v = fmaxf(v, xshf<2>(v)); v = fmaxf(v, xshf<1>(v));
    return v;
}
static __device__ __forceinline__ void act_quant(float v, int8_t * q, float * d, int i) {   // == model.hip wave_quant
    const float amax = act_wmax(fabsf(v));
    const float dd = amax / 127.f;
    q[i] = amax == 0.f ? 0 : (int8_t) roundf(v / dd);
    if ((threadIdx.x & 31) == 0) d[i / 32] = dd;
}
static __device__ __forceinline__ float ld_agent(const float * p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
template <class TA, int TPRA, int UNRA, class TB, int TPRB, int UNRB, int NW, int NB, bool DD>
static __device__ __forceinline__ void gemv_fused_act_impl(
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA,
        const int * idsA, int xsA, int xshA, int nslotsA,
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok,
        int8_t * aq, float * ad, int8_t * aqs, float * ads, unsigned * cnt) {
    if constexpr (DD) gemv_fused_dd_impl<TA, TPRA, UNRA, TB, TPRB, UNRB, NW, NB>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, nslotsA,
                                                                                  WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok);
    else gemv_fused_impl<TA, TPRA, UNRA, TB, TPRB, UNRB, NW, NB>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, nslotsA,
                                                                 WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok);
    // the 32-value group (of the 512 swiglu outputs) whose gate or up rows this workgroup produced, the outputs it
    // produced (counter c*16 + group) and the number of producer workgroups per group (gate + up row groups)
    constexpr int RA = NW * (32 / TPRA), RB = NW * (32 / TPRB);
    static_assert(32 % RA == 0 && 32 % RB == 0, "row groups must tile the 32-value groups");
    int c0 = -1, c1 = -1, total, grp;
    const int slot = blockIdx.y;
    if (slot < nslotsA) {
        if ((int) blockIdx.x * RA >= nrowsA) return;
        total = 2 * (32 / RA);
        grp = ((int) blockIdx.x * RA % 512) / 32;
        if constexpr (DD) {
            const int e = idsA[slot], l = threadIdx.x & 31;
            const unsigned long long m = (unsigned long long)(uint32_t) __builtin_amdgcn_ballot_w32(l < nslotsA && idsA[l] == e)
                | ((unsigned long long)(uint32_t) __builtin_amdgcn_ballot_w32(l + 32 < nslotsA && idsA[l + 32] == e) << 32);
            if (__builtin_popcountll(m & ((1ull << slot) - 1)) % 2) return;
            const unsigned long long rest = m & ~(~0ull >> (63 - slot));
            c0 = slot; c1 = rest ? __builtin_ctzll(rest) : -1;
        } else c0 = slot;
    } else {
        const int bx = ((int) blockIdx.y - nslotsA) * (int) gridDim.x + (int) blockIdx.x;
        if (bx * RB >= nrowsB) return;
        total = 2 * (32 / RB);
        grp = (bx * RB % 512) / 32;
        c0 = nslotsA;
    }
    __shared__ int last[2];
    __syncthreads();                                   // every wave's outputs are written
    if (threadIdx.x == 0) {
        __threadfence();
        last[0] = atomicAdd(cnt + c0 * 16 + grp, 1u) == (unsigned) total - 1;
        last[1] = c1 >= 0 && atomicAdd(cnt + c1 * 16 + grp, 1u) == (unsigned) total - 1;
    }
    __syncthreads();
    if ((!last[0] && !last[1]) || threadIdx.x >= 32) return;
    __threadfence();
    const int i = grp * 32 + threadIdx.x;              // wave 0: the group's 32 values (lane = value % 32, as moe_act)
    if (last[0]) {
        if (c0 < nslotsA) {
            const float * src = yA + (long long) c0 * nrowsA;
            act_quant(act_silu(ld_agent(src + i)) * ld_agent(src + 512 + i), aq, ad, c0 * 512 + i);
        } else {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const float * src = yB + (long long) b * ytok;
                act_quant(act_silu(ld_agent(src + i)) * ld_agent(src + 512 + i), aqs, ads, b * 512 + i);
            }
        }
        if (threadIdx.x == 0) cnt[c0 * 16 + grp] = 0;
    }
    if (last[1]) {
        const float * src = yA + (long long) c1 * nrowsA;
        act_quant(act_silu(ld_agent(src + i)) * ld_agent(src + 512 + i), aq, ad, c1 * 512 + i);
        if (threadIdx.x == 0) cnt[c1 * 16 + grp] = 0;
    }
}
#define GEMVFA_ONE(X, DD, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, NB) \
    extern "C" __global__ void __launch_bounds__(NW * 32) gemvfa##X##NB##_##nA##_t##TPRA##_w##NW##_u##UNRA##__##nB##_t##TPRB##_w##NW##_u##UNRB( \
        const uint8_t * WA, const int8_t * xqA, const float * xdA, float * yA, int KA, int nrowsA, long long esA, \
        const int * idsA, int xsA, int xshA, int nslotsA, \
        const uint8_t * WB, const int8_t * xqB, const float * xdB, float * yB, int KB, int nrowsB, int xtok, int ytok, \
        int8_t * aq, float * ad, int8_t * aqs, float * ads, unsigned * cnt) { \
        gemv_fused_act_impl<TA, TPRA, UNRA, TB, TPRB, UNRB, NW, NB, DD>(WA, xqA, xdA, yA, KA, nrowsA, esA, idsA, xsA, xshA, nslotsA, \
            WB, xqB, xdB, yB, KB, nrowsB, xtok, ytok, aq, ad, aqs, ads, cnt); }
#define GEMVFA(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 1) \
    GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 2) GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 3) \
    GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 4) GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 5) \
    GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 2) GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 3) \
    GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 4) GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 5)
#define GEMVFA8(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) GEMVFA(nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW) \
    GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 6) GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 7) \
    GEMVFA_ONE(u, false, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 8) GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 6) \
    GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 7) GEMVFA_ONE(d, true, nA, TA, TPRA, UNRA, nB, TB, TPRB, UNRB, NW, 8)
// the gate/up combinations (routed K as the model, shared Q6_K gate+up)
GEMVFA(iq2_s_x2, T_IQ2_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFA(iq3_s_x2, T_IQ3_S_X2, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
GEMVFA(q2_k_x4, T_Q2_K_X4, 16, 1, q6_k, T_Q6_K, 32, 2, 4)
// gate/up (routed) + shared Q8_0 gate/up (default config (32, 4, 2))
GEMVFA8(iq3_xxs_x2, T_IQ3_XXS_X2, 16, 1, q8_0, T_Q8_0, 32, 2, 4)
GEMVFA8(iq4_xs, T_IQ4_XS, 16, 2, q8_0, T_Q8_0, 32, 2, 4)
GEMVFA8(iq3_s_x2, T_IQ3_S_X2, 16, 1, q8_0, T_Q8_0, 32, 2, 4)

// batched f32-activation GEMV (F32/BF16 router and ssm_alpha/beta weights): same order as gemv_f32_impl per token
template <class T, int NB>
static __device__ __forceinline__ void gemvfb_impl(const uint8_t * __restrict__ W, const float * __restrict__ x,
        float * __restrict__ y, int K, int nrows, int xtok, int ytok) {
    constexpr int TPR = 16, NW = 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row = (blockIdx.x * NW + wave) * (32 / TPR) + lane / TPR;
    const int sub = lane % TPR;
    const int nblk = K / T::QK;
    constexpr int GPB = T::QK / 32;
    const uint8_t * w = W + (long long) row * nblk * T::BYTES;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.f;
    if (row < nrows) {
        for (int g = sub; g < K / 32; g += TPR) {
            float o[32];
            T::deq(w + (g / GPB) * T::BYTES, g % GPB, o);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                const float4 * x4 = (const float4 *)(x + (long long) b * xtok + 32 * g);
                float a = acc[b];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = x4[i];
                    a += o[4*i] * v.x + o[4*i + 1] * v.y + o[4*i + 2] * v.z + o[4*i + 3] * v.w;
                }
                acc[b] = a;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float a = reduce_row<TPR>(acc[b]);
        if (sub == 0 && row < nrows) y[(long long) b * ytok + row] = a;
    }
}
#define GEMVFB(name, T) \
    extern "C" __global__ void __launch_bounds__(128) gemvfb2_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 2>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb3_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 3>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb4_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 4>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb5_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 5>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb6_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 6>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb7_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 7>(W, x, y, K, n, xt, yt); } \
    extern "C" __global__ void __launch_bounds__(128) gemvfb8_##name(const uint8_t * W, const float * x, float * y, int K, int n, int xt, int yt) { gemvfb_impl<T, 8>(W, x, y, K, n, xt, yt); }
XTX_FOR_FLOAT_TYPES(GEMVFB)
GEMVFB(f16, T_F16)

// ---------------------------------------------------------------- calibration: pure streaming read (bench-read)
// Every thread reads uint4 with a grid-stride loop; the xor-reduction is stored only if it hits an impossible value.
extern "C" __global__ void __launch_bounds__(256) read_bw(const uint4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    uint32_t acc = 0;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i < n16; i += (long long) gridDim.x * 256) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}

// Opt 9 C: Infinity Cache prefetch of a weight range (n16 uint4): coalesced uint4 loads, 8 in flight per thread (few
// workgroups reach a useful read rate), the xor of the loaded words stored only if it hits an impossible value
extern "C" __global__ void __launch_bounds__(256) xtx_prefetch(const uint4 * __restrict__ p, long long n16, unsigned * __restrict__ out) {
    uint32_t acc = 0;
    const long long stride = (long long) gridDim.x * 256;
    for (long long i = (long long) blockIdx.x * 256 + threadIdx.x; i < n16; i += 8 * stride) {
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) { const long long j = i + u * stride; v[u] = j < n16 ? p[j] : make_uint4(0, 0, 0, 0); }
#pragma unroll
        for (int u = 0; u < 8; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x9e3779b9u) out[0] = acc;
}
