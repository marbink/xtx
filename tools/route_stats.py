#!/usr/bin/env python3
"""Opt 4: expert-dedup statistics from XTX_ROUTE_DUMP files (src/core/shared.rs route_dump).
Records: i32 kind (0 verify batch, 1 prefill ubatch), layer, ntok, ids[ntok*8].
Verify batches: distinct experts per layer per round vs 8*B slots. Prefill ubatches: sliding windows of B consecutive
tokens (the fully accepted case). Bytes per expert from the qwen35moe UD-IQ3_XXS layout (gate+up, down).
Usage: route_stats.py [--B 4] dump.bin [...]"""
import sys, struct, collections

KB = 1024
GU = {**{l: 2 * 335872 for l in range(39)}, 39: 2 * 450560}          # IQ2_S (IQ3_S in blk.39) gate + up, per expert
DN = {l: (557056 if l in (34, 38, 39) else 450560) for l in range(40)}  # IQ3_S / IQ4_XS down, per expert

def read(fn):
    b = open(fn, 'rb').read(); o = 0
    while o < len(b):
        kind, layer, n = struct.unpack_from('<3i', b, o); o += 12
        ids = struct.unpack_from(f'<{n * 8}i', b, o); o += n * 32
        yield kind, layer, [ids[8 * t:8 * t + 8] for t in range(n)]

def main():
    a = sys.argv[1:]; B = 4
    if '--B' in a: i = a.index('--B'); B = int(a[i + 1]); del a[i:i + 2]
    ver = collections.defaultdict(list); pre = collections.defaultdict(list)
    for fn in a:
        for kind, layer, toks in read(fn):
            if kind == 0:
                ver[layer].append((len(toks), len(set(e for t in toks for e in t))))
            else:
                for s in range(0, len(toks) - B + 1):
                    w = toks[s:s + B]
                    pre[layer].append((B, len(set(e for t in w for e in t))))
    for name, d in (('verify rounds (real MTP batches)', ver), (f'prefill windows of {B} consecutive tokens', pre)):
        if not d: continue
        print(f'== {name}')
        tot_slots = tot_u = 0; saved = full = 0.0; hist = collections.Counter(); nb_hist = collections.Counter()
        rows = []
        for l in sorted(d):
            v = d[l]
            s = sum(nb * 8 for nb, _ in v); u = sum(x for _, x in v)
            tot_slots += s; tot_u += u
            eb = GU[l] + DN[l]
            saved += (s - u) * eb / len(v); full += s * eb / len(v)
            for nb, x in v: nb_hist[nb] += 1; hist[(nb, x)] += 1
            rows.append((l, len(v), s / len(v), u / len(v), 1 - u / s))
        nr = max(len(v) for v in d.values())
        print(f'rounds/windows per layer: {nr}; B histogram: {dict(sorted(nb_hist.items()))}')
        print('layer  n   slots  distinct  dup-frac')
        for l, n, s, u, f in rows:
            print(f'{l:5d} {n:4d} {s:6.1f} {u:9.2f} {f:8.3f}')
        print(f'ALL: slots {tot_slots}, distinct {tot_u}, duplicate fraction {1 - tot_u / tot_slots:.4f}')
        print(f'per round (all {len(d)} layers): expert bytes {full / 1e6:.1f} MB at 8B slots, saved by dedup {saved / 1e6:.1f} MB')
        for nb in sorted(nb_hist):
            xs = [(x, c) for (n, x), c in hist.items() if n == nb]
            m = sum(x * c for x, c in xs) / sum(c for _, c in xs)
            print(f'  B={nb}: mean distinct {m:.2f} of {8 * nb}, min {min(x for x, _ in xs)}, max {max(x for x, _ in xs)}')

main()
