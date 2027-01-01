// Tiered K/V (`--kv-cold-tokens`): promote cold pools (4 keys) of a selection list into a VRAM slot cache before the attention.
// Page ids below the hot page count are VRAM, the ids behind them pinned host memory in the same address range, so a cold id is
// always readable; a promoted id only names a faster copy of the same bytes. The order of a list never changes.
// Per attention layer: map[cold pool] = slot, -1 (none) or -2 (wanted in this round); tag[slot] = cold pool; stamp[slot] = round
// of its last use; st = the counters below. The launches of one round run in order on the stream: mark, claim, copy, rewrite.
#include "lib/qtypes.h"

struct ColdSt { int round, nmiss, hand, ncopy; unsigned total, over, peak, pad; };

// one work-group per row; row = [entries, last cell, pool ..]
extern "C" __global__ void __launch_bounds__(256) q4c_mark(const int * __restrict__ sel, int stride, int nrows, int hp,
        int * __restrict__ map, int * __restrict__ stamp, int * __restrict__ miss, ColdSt * __restrict__ st) {
    if (blockIdx.x >= nrows) return;
    const int * row = sel + (long long) blockIdx.x * stride;
    const int n = min(row[0], stride - 2), round = st->round;
    for (int i = threadIdx.x; i < n; i += 256) {
        const int c = row[2 + i] - hp;
        if (c < 0) continue;
        const int m = map[c];
        if (m >= 0) { if (stamp[m] != round) stamp[m] = round; }
        else if (m == -1 && atomicCAS(&map[c], -1, -2) == -1) miss[atomicAdd(&st->nmiss, 1)] = c;
    }
}

// grid 1 x 256: give each missing pool a slot that this round does not use, in FIFO order from `hand`
extern "C" __global__ void __launch_bounds__(256) q4c_claim(int nslots, int age, int * __restrict__ map, int * __restrict__ tag,
        int * __restrict__ stamp, const int * __restrict__ miss, int * __restrict__ dst, ColdSt * __restrict__ st) {
    __shared__ int cnt[8];
    __shared__ int last;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int n = st->nmiss, hand = st->hand, round = st->round;
    if (tid == 0) last = -1;
    int got = 0;
    // first pass (age > 0): only slots that the last `age` rounds did not use; second pass: any slot not used in this round
    for (int a = age > 0 ? 0 : 1; a < 2 && got < n; ++a)
    for (int b = 0; b < nslots && got < n; b += 256) {
        const int o = b + tid;
        const int s = (hand + o) % nslots;
        const bool ok = o < nslots && (a ? stamp[s] != round : stamp[s] < round - age);
        const unsigned m = __builtin_amdgcn_ballot_w32(ok);
        if (lane == 0) cnt[w] = __popc(m);
        __syncthreads();
        int k = got + __popc(m & ((1u << lane) - 1u)), all = got;
#pragma unroll
        for (int i = 0; i < 8; ++i) { if (i < w) k += cnt[i]; all += cnt[i]; }
        if (ok && k < n) {
            const int c = miss[k], old = tag[s];
            if (old >= 0 && map[old] == s) map[old] = -1;
            tag[s] = c; stamp[s] = round; dst[k] = s; map[c] = s;
            if (k == n - 1) last = o;
        }
        got = all;
        __syncthreads();
    }
    const int nc = min(got, n);
    for (int i = nc + tid; i < n; i += 256) map[miss[i]] = -1;          // no slot left: read in place
    __syncthreads();
    if (tid == 0) {
        if (n > 0) st->hand = last >= 0 ? (hand + last + 1) % nslots : hand;
        st->ncopy = nc; st->nmiss = 0; st->round = round + 1;
        st->total += nc; st->over += n - nc;
        if ((unsigned) n > st->peak) st->peak = n;
    }
}

// grid G x 256, G work-groups share the list: K and V of both KV heads, each 1024 B of q8 values + 64 B of scales (kq / vq = 1)
// or 2048 B of f16 values (0)
extern "C" __global__ void __launch_bounds__(256) q4c_copy(uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, long long hsk, long long hsv,
        long long ctx, int kq, int vq, int hp, int base, const int * __restrict__ miss, const int * __restrict__ dst, const ColdSt * __restrict__ st) {
    const int n = st->ncopy, tid = threadIdx.x, pt = tid >> 6, j = tid & 63;
    uint8_t * a = (pt & 2) ? vc + (pt & 1) * hsv : kc + (pt & 1) * hsk;
    const int q = (pt & 2) ? vq : kq, q2 = (tid & 8) ? vq : kq, sh = q ? 10 : 11;
    uint8_t * a2 = (tid & 8) ? vc + ((tid >> 2) & 1) * hsv : kc + ((tid >> 2) & 1) * hsk;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const long long s = (long long) hp + miss[i], d = (long long) base + dst[i];
        uint4 * to = (uint4 *)(a + (d << sh));
        const uint4 * from = (const uint4 *)(a + (s << sh));
        to[j] = from[j];
        if (!q) to[j + 64] = from[j + 64];
        if (tid < 16 && q2) ((uint4 *)(a2 + ctx * 256 + (d << 6)))[tid & 3] = ((const uint4 *)(a2 + ctx * 256 + (s << 6)))[tid & 3];
    }
}

extern "C" __global__ void __launch_bounds__(256) q4c_rewrite(int * __restrict__ sel, int stride, int nrows, int hp, int base,
        const int * __restrict__ map) {
    if (blockIdx.x >= nrows) return;
    int * row = sel + (long long) blockIdx.x * stride;
    const int n = min(row[0], stride - 2);
    for (int i = threadIdx.x; i < n; i += 256) {
        const int c = row[2 + i] - hp;
        if (c < 0) continue;
        const int s = map[c];
        if (s >= 0) row[2 + i] = base + s;
    }
}

// drop the copies of the cold pages pg[0..n) (new content) in every layer. grid ceil(n / 16) x 256
extern "C" __global__ void __launch_bounds__(256) q4c_forget(const int * __restrict__ pg, int n, int * __restrict__ map, int cpools, int layers) {
    const int i = blockIdx.x * 16 + (threadIdx.x >> 4);
    if (i >= n) return;
    const int c = pg[i] * 16 + (threadIdx.x & 15);
    for (int l = 0; l < layers; ++l) map[(long long) l * cpools + c] = -1;
}

// Copy whole K/V pages (64 tokens) between any two places of the pool, VRAM or host memory. grid n x layers, one work-group per
// page and layer: K and V of both KV heads (each 16 KiB of q8 values + 1 KiB of scales, or 32 KiB of f16 values) and the 4 KiB of
// the indexer cache.
// The caller passes moves that do not touch each other's pages.
extern "C" __global__ void __launch_bounds__(256) q4c_move(uint8_t * __restrict__ kc, uint8_t * __restrict__ vc, uint8_t * __restrict__ ic,
        long long hsk, long long hsv, long long ctx, int kq, int vq, const int * __restrict__ mv) {
    const long long s = mv[blockIdx.x * 2], d = mv[blockIdx.x * 2 + 1], l = blockIdx.y;
    const int tid = threadIdx.x;
    for (int r = 0; r < 4; ++r) {
        uint8_t * a = (r & 2) ? vc + (l * 2 + (r & 1)) * hsv : kc + (l * 2 + (r & 1)) * hsk;
        const int q = (r & 2) ? vq : kq, sh = q ? 14 : 15, n = q ? 1024 : 2048;
        uint4 * to = (uint4 *)(a + (d << sh));
        const uint4 * from = (const uint4 *)(a + (s << sh));
        for (int j = tid; j < n; j += 256) to[j] = from[j];
        if (q && tid < 64) ((uint4 *)(a + ctx * 256 + (d << 10)))[tid] = ((const uint4 *)(a + ctx * 256 + (s << 10)))[tid];
    }
    uint8_t * i = ic + l * (ctx / 4) * 256;
    ((uint4 *)(i + (d << 12)))[tid] = ((const uint4 *)(i + (s << 12)))[tid];
}
