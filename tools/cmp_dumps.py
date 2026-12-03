"""Compare two dump directories (same tensor names, f32): rel L2 and cosine per tensor; logits summary.
usage: python3 tools/cmp_dumps.py A B"""
import os, sys
import numpy as np
a, b = sys.argv[1], sys.argv[2]
def key(n):
    base, _, il = n.rpartition('-')
    return (int(il), base) if il.isdigit() else (-1 if n.startswith('model') else 999, n)
names = sorted({f[:-4] for f in os.listdir(a) if f.endswith('.f32')} & {f[:-4] for f in os.listdir(b) if f.endswith('.f32')}, key=key)
for n in names:
    x, r = np.fromfile(f'{a}/{n}.f32', np.float32).astype(np.float64), np.fromfile(f'{b}/{n}.f32', np.float32).astype(np.float64)
    if x.size != r.size:
        print(f'{n:32s} size {x.size} vs {r.size}'); continue
    rel = np.linalg.norm(x - r) / max(np.linalg.norm(r), 1e-30)
    cos = x @ r / max(np.linalg.norm(x) * np.linalg.norm(r), 1e-30)
    extra = ''
    if n == 'logits':
        extra = f'  argmax {x.argmax()} vs {r.argmax()}  top10 overlap {len(set(np.argsort(-x)[:10]) & set(np.argsort(-r)[:10]))}/10'
    print(f'{n:32s} relL2 {rel:.2e} cos {cos:.6f}{extra}')
