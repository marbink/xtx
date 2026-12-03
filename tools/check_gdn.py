"""Float64 numpy reference of one Gated DeltaNet layer over a token sequence (llama.cpp semantics: ssm_conv + silu,
L2 norm, gated delta rule with v head h -> k head h % 16, scale 1/sqrt(128), gated RMSNorm with silu(z)).
It is fed (a) the oracle's own projections (llama dumps) -> checks our reading of the graph against llama's
attn_output (pre-norm) for every token; (b) xtx's projections -> checks the gdn_step kernel output (gdn_gated_out).
usage (container): python3 tools/check_gdn.py XTX_DIR REF_DIR [layer=0]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, ref_dequant

MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
xd, rd = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 0
EPS = 1e-6


def w(name):
    t = find(MODEL, f'blk.{L}.{name}')
    n = int(np.prod([int(d) for d in t.shape]))
    return ref_dequant(t, 0, n).astype(np.float64)


convw = w('ssm_conv1d.weight').reshape(8192, 4)
normw = w('ssm_norm.weight')
toks = sorted((d for d in os.listdir(xd) if d.startswith('t')), key=lambda s: int(s[1:]))


def ld(d, t, n):
    return np.fromfile(f'{d}/{t}/{n}-{L}.f32', np.float32).astype(np.float64)


def run(src):
    conv = np.zeros((3, 8192))
    S = np.zeros((32, 128, 128))  # S[h][i][j]
    outs, pre = [], []
    for t in toks:
        qkv = ld(src, t, 'linear_attn_qkv_mixed'); z = ld(src, t, 'z').reshape(32, 128)
        g = ld(rd, t, 'gate'); beta = ld(rd, t, 'beta_sigmoid')
        cin = np.vstack([conv, qkv[None]])                       # [4, 8192] oldest..newest
        c = (cin.T * convw).sum(1)
        conv = cin[1:]
        c = c / (1 + np.exp(-c))
        q = c[:2048].reshape(16, 128); k = c[2048:4096].reshape(16, 128); v = c[4096:].reshape(32, 128)
        q = q / np.sqrt((q * q).sum(1, keepdims=True) + EPS)
        k = k / np.sqrt((k * k).sum(1, keepdims=True) + EPS)
        o = np.zeros((32, 128))
        for h in range(32):
            kk, qq = k[h % 16], q[h % 16]
            S[h] *= np.exp(g[h])
            delta = (v[h] - kk @ S[h]) * beta[h]
            S[h] += np.outer(kk, delta)
            o[h] = (qq @ S[h]) / np.sqrt(128)
        pre.append(o.reshape(-1).copy())
        y = o / np.sqrt((o * o).mean(1, keepdims=True) + EPS) * normw * (z / (1 + np.exp(-z)))
        outs.append(y.reshape(-1))
    return pre, outs


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


pre_r, _ = run(rd)
_, out_x = run(xd)
for i, t in enumerate(toks):
    lo = ld(rd, t, 'attn_output')
    mine = ld(xd, t, 'gdn_gated_out')
    print(f'{t}: numpy(llama inputs) vs llama attn_output relL2 {rel(pre_r[i], lo):.2e} | '
          f'xtx gdn_gated_out vs numpy(xtx inputs) relL2 {rel(mine, out_x[i]):.2e} max|d| {np.abs(mine - out_x[i]).max():.2e}')
