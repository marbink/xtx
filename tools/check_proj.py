"""Which side's projection is closer to exact? For a few GEMVs, compare llama's output and xtx's output each against
float64 dequant(W) @ (that side's own f32 input). usage (container): python3 tools/check_proj.py XTX_DIR REF_DIR [tok]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, dequant_rows
MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
xd, rd = sys.argv[1], sys.argv[2]; t = sys.argv[3] if len(sys.argv) > 3 else 't0'
rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
ld = lambda d, n: np.fromfile(f'{d}/{t}/{n}.f32', np.float32).astype(np.float64)
for tensor, xin, out, rows in [('blk.0.attn_qkv.weight', 'attn_norm-0', 'linear_attn_qkv_mixed-0', None),
                               ('blk.3.attn_q.weight', 'attn_norm-3', 'Qcur_full-3', None),
                               ('blk.3.ffn_gate_inp.weight', 'attn_post_norm-3', 'ffn_moe_logits-3', None)]:
    W = dequant_rows(find(MODEL, tensor)).astype(np.float64)
    ex_r, ex_x = W @ ld(rd, xin), W @ ld(xd, xin)
    print(f'{t} {tensor:28s} llama vs exact(llama in) {rel(ld(rd, out), ex_r):.2e} | xtx vs exact(xtx in) {rel(ld(xd, out), ex_x):.2e}')
