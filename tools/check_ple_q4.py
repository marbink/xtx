#!/usr/bin/env python3
"""Qwen4 PLE hash + gather check: xtx ple-rows --out (host hash, IQ4_NL dequant) vs llama.cpp's ple_embd graph tensor
dumped by tools/llama_q4_ref.sh run (one token per decode, so each dump is [2048] of one token).
  tools/llama_q4_ref.sh run out/q4ref/ple ple_embd ID0 ID1 ...
  ./run.sh python3 tools/check_ple_q4.py out/q4ref/ple ID0 ID1 ...
"""
import subprocess, sys
import numpy as np

MODEL = '/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
d, ids = sys.argv[1], sys.argv[2:]
subprocess.run(['./target/release/xtx', 'ple-rows', MODEL, '--tokens', ','.join(ids), '--out', 'out/ple_xtx.f32'], check=True)
x = np.fromfile('out/ple_xtx.f32', dtype=np.float32).reshape(len(ids), -1)
ok = True
for i in range(len(ids)):
    r = np.fromfile(f'{d}/t{i}/ple_embd.f32', dtype=np.float32)
    same = r.shape == x[i].shape and np.array_equal(r.view(np.uint32), x[i].view(np.uint32))
    ok &= same
    print(f"{'OK  ' if same else 'FAIL'} t{i} id {ids[i]}: n={r.size} max_abs_diff={np.abs(r - x[i]).max() if r.shape == x[i].shape else 'shape'}")
print('ALL OK (bit-exact)' if ok else 'MISMATCH')
sys.exit(0 if ok else 1)
