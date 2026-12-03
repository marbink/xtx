"""Check `xtx dequant` against gguf-py for one real tensor per type (run inside the container: ./run.sh python3 tools/check_dequant.py).
For every case the GPU output must be bit-identical (max abs diff 0) to gguf.quants.dequantize."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, ref_dequant

MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
# (tensor, start_group, ngroups): expert 0 and a slice from the last expert / the end of the tensor
CASES = [
    ('blk.0.ffn_gate_exps.weight', 0, 32768),            # IQ2_S, expert 0 (512 x 2048)
    ('blk.0.ffn_gate_exps.weight', 255 * 32768, 32768),  # IQ2_S, expert 255
    ('blk.0.ffn_down_exps.weight', 0, 32768),            # IQ3_S
    ('blk.39.ffn_up_exps.weight', 100 * 32768, 32768),   # IQ3_S
    ('blk.34.ffn_down_exps.weight', 0, 65536),           # IQ4_XS
    ('blk.40.ffn_gate_exps.weight', 0, 65536),           # Q2_K
    ('blk.40.ffn_down_exps.weight', 7 * 32768, 65536),   # Q3_K
    ('blk.0.attn_qkv.weight', 0, 'all'),                 # Q6_K 2048 x 8192
    ('output.weight', 15000000, 65536),                  # Q6_K
    ('blk.39.attn_q.weight', 0, 'all'),                  # Q8_0 2048 x 8192
    ('blk.40.nextn.eh_proj.weight', 0, 'all'),           # Q8_0
    ('blk.0.ffn_gate_inp.weight', 0, 'all'),             # F32
    ('blk.40.ffn_gate_inp.weight', 0, 'all'),            # BF16
]

os.makedirs('out', exist_ok=True)
ok = True
for name, start, ng in CASES:
    t = find(MODEL, name)
    total = int(np.prod([int(d) for d in t.shape])) // 32
    n = total - start if ng == 'all' else min(ng, total - start)
    subprocess.run(['./target/release/xtx', 'dequant', MODEL, name, 'out/deq.f32', str(n), str(start)], check=True, capture_output=True)
    got = np.fromfile('out/deq.f32', np.float32)
    ref = ref_dequant(t, start * 32, n * 32)
    d = np.abs(got.astype(np.float64) - ref)
    bad = int((got.view(np.uint32) != ref.view(np.uint32)).sum())
    res = 'OK' if bad == 0 and len(got) == len(ref) else 'FAIL'
    ok &= res == 'OK'
    print(f'{res:4} {t.tensor_type.name:7} {name:32} groups {start}+{n}: n={len(ref)} max_abs_diff={d.max():.3e} bit_mismatches={bad} max|ref|={np.abs(ref).max():.4g}')
sys.exit(0 if ok else 1)
