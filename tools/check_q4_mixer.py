#!/usr/bin/env python3
"""Qwen4 hyper-connection mixer check (float64 numpy, gguf-py dequantised weights): the head mixer applied to the residual
streams l_last-39 of a dump directory must give that directory's result_norm. Run on an xtx dump (kernels) and on a
llama.cpp oracle dump (formula). Usage: ./run.sh python3 tools/check_q4_mixer.py DIR [DIR..]"""
import sys, numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
M = '/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
r = GGUFReader(M)
T = {t.name: t for t in r.tensors}
def W(n):
    t = T[n]; return dequantize(t.data, t.tensor_type).astype(np.float64).reshape([int(x) for x in reversed(t.shape)])
norm = W('output_hc_norm.weight').reshape(4, 2048); down = W('output_hc_down.weight'); up = W('output_hc_up.weight')
eps = 1e-6
def mix(R):
    xn = R / np.sqrt((R * R).mean(1, keepdims=True) + eps) * norm
    lo = down @ xn.reshape(-1) / 4
    lo = lo / (1 + np.exp(-lo))
    g = (up @ lo).reshape(4, 2048)
    return (xn / (1 + np.exp(-g))).mean(0)
for d in sys.argv[1:]:
    R = np.fromfile(f'{d}/l_last-39.f32', dtype=np.float32).astype(np.float64).reshape(-1, 4, 2048)
    rn = np.fromfile(f'{d}/result_norm.f32', dtype=np.float32).astype(np.float64).reshape(-1, 2048)
    e = [np.linalg.norm(mix(R[i]) - rn[i]) / np.linalg.norm(rn[i]) for i in range(len(R))]
    print(f'{d}: head mixer(l_last-39) vs result_norm: rel L2 max {max(e):.3e} mean {np.mean(e):.3e}')
