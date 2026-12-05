#!/usr/bin/env python3
"""Qwen4 port: compare an xtx dump directory (xtx q4-forward --dump X) with a llama.cpp oracle dump directory
(tools/q4_oracle_dumps.sh -> out/q4dump/<prompt>_<mode>). Both are token-major f32 files named like the llama.cpp graph
nodes (l_last-<il> [T, 4, 2048], hc_mixed-<il> [T, 2048], ...) plus logits.f32 [T, vocab].

  python3 tools/q4_compare.py XTX_DIR REF_DIR [--tokens id0,id1,..] [--layers]

Reports per checkpoint the relative L2 error rel = |x - ref| / |ref| over all tokens (and the worst token), and for the
logits: top-1 agreement per position, KL(ref || xtx) mean / max (float64 softmax), logit rel L2, the last position's
top-1 of both and, with --tokens, the prompt NLL of both.
"""
import os, sys
import numpy as np

NV = 248320

def load(d, n, width=None):
    f = os.path.join(d, n + '.f32')
    if not os.path.exists(f): return None
    x = np.fromfile(f, dtype=np.float32).astype(np.float64)
    return x.reshape(-1, width) if width else x

def rel(x, r):
    t = x.shape[0]
    x = x.reshape(t, -1); r = r.reshape(t, -1)
    e = np.linalg.norm(x - r, axis=1) / np.maximum(np.linalg.norm(r, axis=1), 1e-30)
    return np.linalg.norm(x - r) / max(np.linalg.norm(r), 1e-30), e.max()

def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))

def main():
    xd, rd = sys.argv[1], sys.argv[2]
    toks = None
    if '--tokens' in sys.argv: toks = [int(v) for v in sys.argv[sys.argv.index('--tokens') + 1].split(',')]
    lx, lr = load(xd, 'logits', NV), load(rd, 'logits', NV)
    t = min(lx.shape[0], lr.shape[0]) if lx is not None and lr is not None else 0
    print(f'xtx {xd} vs ref {rd}: {t} positions')
    rows = []
    names = sorted(f[:-4] for f in os.listdir(xd) if f.endswith('.f32') and f != 'logits.f32')
    def key(n):
        b, _, l = n.rpartition('-')
        return (int(l), b) if l.isdigit() else (-1, n)
    names.sort(key=key)
    for n in names:
        x = load(xd, n)
        if n.startswith('ffn_moe_rows-'):
            il = n.split('-')[1]
            w = load(xd, f'ffn_wts-{il}')
            r = load(rd, f'ffn_out-{il}')
            if w is None or r is None: continue
            x = x.reshape(-1, 9, 2048); w = w.reshape(-1, 9)
            x = (x * w[:, :, None]).sum(1)
            r = r.reshape(x.shape[0], -1)
            n = f'ffn_out-{il}'
        else:
            r = load(rd, n)
            if r is None or x.size != r.size: continue
            T = lx.shape[0] if lx is not None else 1
            x = x.reshape(T, -1); r = r.reshape(T, -1)
        a, m = rel(x, r)
        rows.append((n, a, m))
    for n, a, m in rows:
        print(f'  {n:24s} rel {a:.3e}  worst token {m:.3e}')
    if t:
        a, b = lsm(lr[:t]), lsm(lx[:t])
        pa = np.exp(a)
        kl = (pa * (a - b)).sum(1)
        agree = a.argmax(1) == b.argmax(1)
        lrel = np.linalg.norm(lx[:t] - lr[:t], axis=1) / np.linalg.norm(lr[:t], axis=1)
        print(f'logits: top-1 agree {agree.sum()}/{t}, KL(ref||xtx) mean {kl.mean():.2e} max {kl.max():.2e}, logit rel L2 mean {lrel.mean():.3e} max {lrel.max():.3e}')
        miss = [i for i in range(t) if not agree[i]]
        for i in miss:
            ra = np.sort(a[i])[::-1]
            print(f'  pos {i}: ref top1 {a[i].argmax()} (p {np.exp(ra[0]):.3f}, 2nd p {np.exp(ra[1]):.3f}) xtx top1 {b[i].argmax()} (p {np.exp(b[i].max()):.3f}), ref p of xtx top1 {np.exp(a[i, b[i].argmax()]):.3f}')
        print(f'last position: ref top1 {a[-1].argmax()} p {pa[-1].max():.3f} | xtx top1 {b[-1].argmax()} p {np.exp(b[-1].max()):.3f}')
        if toks and len(toks) >= t:
            nr = -np.mean([a[i, toks[i + 1]] for i in range(t - 1)]); nx = -np.mean([b[i, toks[i + 1]] for i in range(t - 1)])
            print(f'prompt NLL: ref {nr:.4f} xtx {nx:.4f}')

if __name__ == '__main__':
    main()
