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

# Qwen4 (qwen4exp) types: ./run.sh python3 tools/check_dequant.py --qwen4
Q4 = '/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000{}-of-00002.gguf'
if '--qwen4' in sys.argv:
    MODEL = Q4.format(1)
    CASES = [
        ('blk.0.ffn_gate_exps.weight', 0, 32768),            # IQ3_XXS, expert 0 (512 x 2048)
        ('blk.0.ffn_gate_exps.weight', 255 * 32768, 32768),  # IQ3_XXS, expert 255
        ('blk.20.ffn_up_exps.weight', 100 * 32768, 32768),   # IQ3_XXS
        ('blk.40.ffn_gate_exps.weight', 7 * 32768, 65536),   # Q4_K (MTP block)
        ('blk.40.attn_q.weight', 0, 'all'),                  # Q4_K 2048 x 8192
        ('blk.40.hc_attn_down_inject.weight', 0, 'all'),     # Q4_K 8192 x 260
        ('token_embd.weight', 0, 65536),                     # IQ4_NL
        ('token_embd.weight', 15800000, 'all'),              # IQ4_NL, end of the tensor
        ('per_layer_token_embd.weight', 0, 65536),           # IQ4_NL, PLE table (second split)
        ('per_layer_token_embd.weight', 640000000, 'all'),   # IQ4_NL, end of the 160M-row table
        ('blk.1.ple_conv1d.weight', 0, 'all'),               # F16
        ('blk.1.ple_key.weight', 0, 65536),                  # BF16
        ('blk.3.attn_q.weight', 0, 'all'),                   # Q8_0
        ('output.weight', 15000000, 65536),                  # Q6_K
    ]
os.makedirs('out', exist_ok=True)
ok = True
for name, start, ng in CASES:
    t = find(Q4.format(2) if name == 'per_layer_token_embd.weight' else MODEL, name)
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
