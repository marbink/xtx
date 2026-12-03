"""Float64 numpy reference of the full-attention block (layer L, default 3) over the token sequence: Q/K RMSNorm,
NEOX RoPE on the first 64 dims (theta base from GGUF), GQA (q head h -> kv head h // 8), softmax(QK^T/16) V, sigmoid
gate. (a) llama inputs (Qcur_full, Kcur_normed, Vcur) vs llama Qcur / attn_gated; (b) xtx Qcur_full -> xtx Qcur.
usage (container): python3 tools/check_attn.py XTX_DIR REF_DIR [layer=3]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, ref_dequant
MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
xd, rd = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 3
EPS, BASE, NROT = 1e-6, 1e7, 64
qn = ref_dequant(find(MODEL, f'blk.{L}.attn_q_norm.weight'), 0, 256).astype(np.float64)
toks = sorted((d for d in os.listdir(xd) if d.startswith('t')), key=lambda s: int(s[1:]))
ld = lambda d, t, n: np.fromfile(f'{d}/{t}/{n}-{L}.f32', np.float32).astype(np.float64)
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
def rope(x, p):
    i = np.arange(NROT // 2); th = p * BASE ** (-2 * i / NROT); c, s = np.cos(th), np.sin(th)
    y = x.copy(); a, b = x[..., :32], x[..., 32:64]
    y[..., :32] = a * c - b * s; y[..., 32:64] = a * s + b * c
    return y
def qnorm(qf):
    q = qf.reshape(16, 512)[:, :256]
    return q / np.sqrt((q * q).mean(1, keepdims=True) + EPS) * qn
K, V = [], []
for p, t in enumerate(toks):
    qf_r = ld(rd, t, 'Qcur_full')
    q_r = rope(qnorm(qf_r), p)
    K.append(rope(ld(rd, t, 'Kcur_normed').reshape(2, 256), p)); V.append(ld(rd, t, 'Vcur').reshape(2, 256))
    k, v = np.stack(K, 1), np.stack(V, 1)  # [2, n, 256]
    o = np.zeros((16, 256))
    for h in range(16):
        s = k[h // 8] @ q_r[h] / 16.0; s = np.exp(s - s.max()); s /= s.sum()
        o[h] = s @ v[h // 8]
    gate = qf_r.reshape(16, 512)[:, 256:]
    og = (o / (1 + np.exp(-gate))).reshape(-1)
    q_x = rope(qnorm(ld(xd, t, 'Qcur_full')), p)
    print(f'{t}: numpy(llama) vs llama Qcur {rel(q_r.reshape(-1), ld(rd, t, "Qcur")):.2e} attn_gated {rel(og, ld(rd, t, "attn_gated")):.2e} | '
          f'xtx Qcur vs numpy(xtx Qcur_full) {rel(ld(xd, t, "Qcur"), q_x.reshape(-1)):.2e} | xtx vs llama Qcur_full {rel(ld(xd, t, "Qcur_full"), qf_r):.2e} Qcur {rel(ld(xd, t, "Qcur"), q_r.reshape(-1)):.2e}')
