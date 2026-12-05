"""Check the batched kernels of kernels/prefill.hip against numpy references.
Run inside the container: ./run.sh python3 tools/check_prefill_kernels.py [gemm] [fattn]

GEMM (xtx gemm-test): Y = X W^T on real weight matrices, X random f16. References (float64):
  exact : dequant(W) (gguf-py, f32) @ X              -> tolerance NMSE <= 1e-5 (W rounded to f16 in the kernel)
  w16   : f16(dequant(W)) @ X                         -> tolerance max|d| <= 2e-5 * max|ref| (f32 accumulation order)
F32/BF16 weights (gemmf, f32 X): exact only, max rel 1e-5.
FATTN (xtx fattn-test): causal GQA attention of T tokens at positions pos0.. against a numpy softmax reference with the
same f16 inputs (q8_0 KV formats: tools/check_kvq.py); tolerance max|d| <= 2e-3 * max|ref| (P is rounded to f16 before the PV product, as in llama.cpp)."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, dequant_rows

MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
XTX = './target/release/xtx'
GEMM_CASES = [  # (tensor, expert, M)
    ('blk.0.ffn_gate_exps.weight', 3, 100),     # IQ2_S  2048 -> 512
    ('blk.0.ffn_down_exps.weight', 7, 70),      # IQ3_S  512 -> 2048
    ('blk.39.ffn_gate_exps.weight', 17, 64),    # IQ3_S  2048 -> 512
    ('blk.34.ffn_down_exps.weight', 200, 130),  # IQ4_XS 512 -> 2048
    ('blk.40.ffn_gate_exps.weight', 101, 33),   # Q2_K   2048 -> 512
    ('blk.40.ffn_down_exps.weight', 5, 129),    # Q3_K   512 -> 2048
    ('blk.0.attn_qkv.weight', 0, 200),          # Q6_K   2048 -> 8192
    ('blk.3.attn_output.weight', 0, 64),        # Q6_K   4096 -> 2048
    ('blk.39.attn_q.weight', 0, 50),            # Q8_0   2048 -> 8192
    ('blk.0.ffn_gate_inp.weight', 0, 77),       # F32    2048 -> 256 (gemmf)
    ('blk.0.ssm_alpha.weight', 0, 65),          # F32    2048 -> 32 (gemmf, partial tile)
]
# Qwen4 (qwen4exp) types: ./run.sh python3 tools/check_prefill_kernels.py gemm --qwen4
AS_K = {}
if '--qwen4' in sys.argv:
    MODEL = '/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'
    GEMM_CASES = [
        ('blk.0.ffn_gate_exps.weight', 3, 100),     # IQ3_XXS 2048 -> 512
        ('blk.40.attn_q.weight', 0, 70),            # Q4_K    2048 -> 8192
        ('blk.40.ffn_down_exps.weight', 5, 129),    # Q4_K    512 -> 2048
        ('token_embd.weight', 0, 33),               # IQ4_NL  2048 -> 248320
        ('blk.3.attn_q.weight', 0, 50),             # Q8_0    2048 -> 8192
        ('blk.1.ple_conv1d.weight', 0, 65),         # F16     viewed as 32 -> 1024 (gemmf)
        ('blk.3.indexer.q_proj.weight', 0, 64),     # BF16    2048 -> 512 (gemmf)
    ]
    AS_K = {'blk.1.ple_conv1d.weight': 32}
which = [w for w in sys.argv[1:] if not w.startswith('--')] or ['gemm', 'fattn']
os.makedirs('out/kt', exist_ok=True)
rng = np.random.default_rng(42)
ok = True


def run(args):
    r = subprocess.run([XTX] + args, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit('xtx failed')


if 'gemm' in which:
    for name, e, m in GEMM_CASES:
        t = find(MODEL, name)
        w = dequant_rows(t, e).astype(np.float64)
        if name in AS_K:
            w = w.reshape(-1, AS_K[name])
        n, k = w.shape
        isf = t.tensor_type.name in ('F32', 'BF16', 'F16')
        x = (rng.standard_normal((m, k)) * 0.5).astype(np.float32 if isf else np.float16)
        x.tofile('out/kt/x.bin')
        ref = x.astype(np.float64) @ w.T
        ref16 = x.astype(np.float64) @ w.astype(np.float16).astype(np.float64).T
        for bm, grouped in ([(64, False)] if isf else [(64, False), (128, False), (64, True), (128, True)]):
            run(['gemm-test', MODEL, name, '--x', 'out/kt/x.bin', '--m', str(m), '--out', 'out/kt/y.f32', '--expert', str(e),
                 '--bm', str(bm)] + (['--grouped'] if grouped else []) + (['--as-k', str(AS_K[name])] if name in AS_K else []))
            y = np.fromfile('out/kt/y.f32', np.float32).reshape(m, n).astype(np.float64)
            if grouped:
                y = y[::-1]   # row r of the output holds X row m-1-r
            nmse = float(np.sum((y - ref) ** 2) / np.sum(ref ** 2))
            d16 = float(np.abs(y - ref16).max() / np.abs(ref16).max())
            good = (np.abs(y - ref).max() / np.abs(ref).max() <= 1e-5) if isf else (nmse <= 1e-5 and d16 <= 2e-5)
            ok &= bool(good)
            print(f'gemm {name:28s} {t.tensor_type.name:6s} e={e:3d} M={m:3d} bm={bm:3d} grouped={grouped!s:5s}: '
                  f'NMSE vs exact {nmse:.2e}  max|d| vs f16(W) {d16:.2e}  {"OK" if good else "FAIL"}', flush=True)

if 'fattn' in which:
    def f16(a):
        return a.astype(np.float16)
    for T, pos0, nsplit in [(1, 0, 1), (1, 37, 16), (1, 300, 4), (5, 0, 1), (16, 0, 1), (33, 70, 1), (64, 129, 1), (7, 500, 2), (1, 1000, 64), (1, 3000, 4), (3, 2000, 8)]:
        ctx = ((pos0 + T + 63) // 64) * 64 + 64
        d = 'out/kt/fa'
        os.makedirs(d, exist_ok=True)
        q = f16(rng.standard_normal((T, 16, 256)) * 0.15)
        kc = f16(rng.standard_normal((2, ctx, 256)))
        v = f16(rng.standard_normal((2, ctx, 256)))
        q.tofile(f'{d}/q.f16')
        # tiled caches: tile (key/16, dim/16); K tiles [key%16][dim%16], V tiles [dim%16][key%16]
        np.ascontiguousarray(kc.reshape(2, ctx // 16, 16, 16, 16).transpose(0, 1, 3, 2, 4)).tofile(f'{d}/k.bin')
        np.ascontiguousarray(v.reshape(2, ctx // 16, 16, 16, 16).transpose(0, 1, 3, 4, 2)).tofile(f'{d}/v.bin')
        # f16 caches, no rotation; T == 1 with splits: the decode kernel (fdw/fdq), else the prefill kernel (fattn)
        path = 'd' if T == 1 and nsplit > 1 else 'p'
        open(f'{d}/meta.txt', 'w').write(f'{T} {pos0} {ctx} {nsplit} 0 0 0 {path}')
        run(['fattn-test', '--dir', d])
        out = np.fromfile(f'{d}/out.f32', np.float32).reshape(T, 16, 256)
        ref = np.zeros((T, 16, 256))
        for t in range(T):
            nk = pos0 + t + 1
            for h in range(16):
                kv = h // 8
                s = kc[kv, :nk].astype(np.float64) @ q[t, h].astype(np.float64)
                p = np.exp(s - s.max())
                ref[t, h] = 0.5 * (p @ v[kv, :nk].astype(np.float64)) / p.sum()
        err = float(np.abs(out - ref).max() / np.abs(ref).max())
        good = err <= 2e-3
        ok &= good
        print(f'fattn T={T:3d} pos0={pos0:4d} nsplit={nsplit:3d}: max|d|/max|ref| {err:.2e} {"OK" if good else "FAIL"}', flush=True)

print('ALL OK' if ok else 'SOME FAILED')
