"""Compare `xtx forward --dump A` against the llama.cpp CPU oracle dump (tools/llama_ref.sh run B ...).
usage: python3 tools/compare_forward.py XTX_DIR REF_DIR [--layers]   (run on host or in the container; numpy only)
Per token: logits (argmax match, top-10 overlap, max |diff|, rel L2 = ||a-b||/||b||); with --layers also every
common intermediate tensor (rel L2, cosine)."""
import os, sys
import numpy as np

xd, rd = sys.argv[1], sys.argv[2]
show_layers = '--layers' in sys.argv
INT = ('ffn_moe_topk',)


def load(p, name):
    return np.fromfile(p, np.int32 if name.startswith(INT) else np.float32)


def key(n):
    base, _, il = n.rpartition('-')
    return (int(il), base) if il.isdigit() else (-1 if n.startswith('model') else 999, n)


toks = sorted((d for d in os.listdir(xd) if d.startswith('t')), key=lambda s: int(s[1:]))
worst = {}
for t in toks:
    a = np.fromfile(f'{xd}/{t}/logits.f32', np.float32)
    b = np.fromfile(f'{rd}/{t}/logits.f32', np.float32)
    ta, tb = np.argsort(-a)[:10], np.argsort(-b)[:10]
    rel = np.linalg.norm(a - b) / np.linalg.norm(b)
    pa = np.exp(a - a.max()); pa /= pa.sum()
    pb = np.exp(b - b.max()); pb /= pb.sum()
    kl = float(np.sum(pb * (np.log(pb + 1e-30) - np.log(pa + 1e-30))))
    print(f'{t}: argmax xtx {ta[0]} ref {tb[0]} {"OK  " if ta[0] == tb[0] else "DIFF"} top10 overlap {len(set(ta) & set(tb))}/10 '
          f'max|d| {np.abs(a - b).max():.4f} relL2 {rel:.2e} KL(ref||xtx) {kl:.2e} p_ref(top1) {pb.max():.3f}')
    if not show_layers:
        continue
    names = sorted({f[:-4] for f in os.listdir(f'{xd}/{t}')} & {f[:-4] for f in os.listdir(f'{rd}/{t}')} - {'logits'}, key=key)
    for n in names:
        x, r = load(f'{xd}/{t}/{n}.f32', n), load(f'{rd}/{t}/{n}.f32', n)
        if x.size != r.size:
            print(f'   {n:36s} size {x.size} vs {r.size}')
            continue
        if n.startswith(INT):
            s = 'same' if np.array_equal(x, r) else ('same set' if set(x) == set(r) else f'DIFF {x} vs {r}')
            print(f'   {n:36s} {s}')
            continue
        rel = float(np.linalg.norm(x - r) / max(np.linalg.norm(r), 1e-30))
        cos = float(np.dot(x, r) / max(np.linalg.norm(x) * np.linalg.norm(r), 1e-30))
        worst[n.rpartition('-')[0]] = max(worst.get(n.rpartition('-')[0], 0), rel)
        print(f'   {n:36s} relL2 {rel:.2e} cos {cos:.6f} max|d| {np.abs(x - r).max():.3e}')
if worst:
    print('worst relL2 per tensor kind over all tokens/layers:')
    for k, v in sorted(worst.items(), key=lambda kv: -kv[1]):
        print(f'   {k:30s} {v:.2e}')
