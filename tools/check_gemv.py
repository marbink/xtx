"""Check `xtx gemv` against a CPU reference (gguf-py dequantise + numpy float64 matmul) on real weight matrices.
Run inside the container: ./run.sh python3 tools/check_gemv.py [--quick]

Two references per case:
  exact : W @ x with the original f32 x            -> tolerance NMSE <= 1e-4 (int8 activation quantisation error,
                                                       llama.cpp's test-backend-ops allows 5e-4 for MUL_MAT)
  q8emu : W @ dequant(q8(x)) using the int8 x and scales that the GPU produced -> isolates the kernel arithmetic;
          tolerance max|y-ref| <= 1e-5 * max|ref| (fp32 accumulation order only)
For the f32-activation path (--f32x, and F32/BF16 weights) only `exact` applies, tolerance max rel 1e-5."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ref_dequant import find, dequant_rows

MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
# (tensor, experts or None, per-slot x?)
CASES = [
    ('blk.0.ffn_gate_exps.weight', [0], False),               # IQ2_S  2048 -> 512
    ('blk.5.ffn_up_exps.weight', [3, 77, 255], False),        # IQ2_S  3 experts, shared x
    ('blk.0.ffn_down_exps.weight', [0], False),               # IQ3_S  512 -> 2048
    ('blk.0.ffn_down_exps.weight', [9, 130, 254], True),      # IQ3_S  3 experts, one x per slot (MoE down)
    ('blk.39.ffn_gate_exps.weight', [17], False),             # IQ3_S  2048 -> 512
    ('blk.34.ffn_down_exps.weight', [0, 200], True),          # IQ4_XS 512 -> 2048
    ('blk.40.ffn_gate_exps.weight', [0, 101], False),         # Q2_K   2048 -> 512
    ('blk.40.ffn_down_exps.weight', [5, 250], True),          # Q3_K   512 -> 2048
    ('blk.0.attn_qkv.weight', None, False),                   # Q6_K   2048 -> 8192
    ('blk.0.ffn_down_shexp.weight', None, False),             # Q6_K   512 -> 2048
    ('blk.3.attn_output.weight', None, False),                # Q6_K   4096 -> 2048
    ('blk.39.attn_q.weight', None, False),                    # Q8_0   2048 -> 8192
    ('blk.39.ffn_down_shexp.weight', None, False),            # Q8_0   512 -> 2048
    ('blk.40.nextn.eh_proj.weight', None, False),             # Q8_0   4096 -> 2048
    ('blk.0.ffn_gate_inp.weight', None, False),               # F32    2048 -> 256 (router)
    ('blk.40.ffn_gate_inp.weight', None, False),              # BF16   2048 -> 256
]

quick = '--quick' in sys.argv
only = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None  # e.g. --only Q6_K
# kernel variants: (label, extra xtx args), see src/qk.rs: variant = base + 100*wide; base 1|2|4 direct kernel with that
# unroll, 11|13 LDS-staged pipelined kernel (prefetch 1|3); wide 1 = 128-weight units, 2 = 64-weight units (IQ2_S/IQ3_S);
# --wgs 7 forces many (slot, row group) items per workgroup of the pipelined kernel
def q8_variants(tn):
    if quick:
        v = [('default cfg', []), ('direct tpr16', ['--tpr', '16', '--variant', '2']), ('pipe tpr8 pf3 wgs7', ['--tpr', '8', '--variant', '13', '--wgs', '7'])]
        if tn != 'Q8_0':
            v.append(('x4 pipe tpr4 wgs7', ['--tpr', '4', '--variant', '111', '--wgs', '7']))
        return v
    v = [('default cfg', [])] + [(f'direct tpr{tp}', ['--tpr', str(tp), '--variant', '2']) for tp in (8, 16, 32)] + \
        [(f'pipe tpr{tp} pf{pf} wgs{w}', ['--tpr', str(tp), '--variant', str(10 + pf), '--wgs', str(w)]) for tp in (8, 16) for pf in (1, 3) for w in (7, 1536)]
    if tn != 'Q8_0':
        v += [('x4 direct tpr8', ['--tpr', '8', '--variant', '102']), ('x4 direct tpr4', ['--tpr', '4', '--variant', '101']),
              ('x4 pipe tpr4 wgs7', ['--tpr', '4', '--variant', '111', '--wgs', '7']), ('x4 pipe tpr4 wgs1536', ['--tpr', '4', '--variant', '111'])]
    if tn in ('IQ2_S', 'IQ3_S'):
        v += [('x2 direct tpr8', ['--tpr', '8', '--variant', '202']), ('x2 pipe tpr8 wgs7', ['--tpr', '8', '--variant', '211', '--wgs', '7'])]
    return v


os.makedirs('out', exist_ok=True)
rng = np.random.default_rng(1234)
ok = True
for name, experts, per_slot in CASES:
    t = find(MODEL, name)
    k, nrows = int(t.shape[0]), int(t.shape[1])
    tn = t.tensor_type.name
    if only and tn != only:
        continue
    slots = experts or [0]
    x = rng.standard_normal((len(slots) if per_slot else 1, k)).astype(np.float32)
    x.tofile('out/x.f32')
    mats = [dequant_rows(t, e).astype(np.float64) for e in slots]
    xs = [x[i if per_slot else 0].astype(np.float64) for i in range(len(slots))]
    ref = np.concatenate([m @ v for m, v in zip(mats, xs)])
    base = ['./target/release/xtx', 'gemv', MODEL, name, 'out/x.f32', 'out/y.f32'] + (['--experts', ','.join(map(str, experts))] if experts else [])
    float_w = tn in ('F32', 'BF16')
    variants = [('f32x', ['--f32x'])] if float_w else [('q8x ' + l, e + ['--xq', 'out/xq.bin']) for l, e in q8_variants(tn)] + [('f32x', ['--f32x'])]
    for label, extra in variants:
        subprocess.run(base + extra, check=True, capture_output=True)
        y = np.fromfile('out/y.f32', np.float32).astype(np.float64)
        err = np.abs(y - ref)
        nmse = float((err ** 2).sum() / (ref ** 2).sum())
        rel = float(err.max() / np.abs(ref).max())
        if label.startswith('q8x'):
            raw = np.fromfile('out/xq.bin', np.uint8)
            n = x.size
            xq = raw[:n].view(np.int8).astype(np.float64).reshape(-1, 32)
            xd = raw[n:].view(np.float32).astype(np.float64).reshape(-1, 1)
            xe = (xq * xd).reshape(x.shape)
            refq = np.concatenate([m @ xe[i if per_slot else 0] for i, m in enumerate(mats)])
            errq = float(np.abs(y - refq).max())
            relq = errq / float(np.abs(refq).max())
            good = nmse <= 1e-4 and relq <= 1e-5
            detail = f'exact: max_abs={err.max():.3e} rel={rel:.2e} nmse={nmse:.2e} | q8emu: max_abs={errq:.3e} rel={relq:.2e}'
        else:
            good = rel <= 1e-5
            detail = f'exact: max_abs={err.max():.3e} rel={rel:.2e} nmse={nmse:.2e}'
        ok &= good
        print(f'{"OK" if good else "FAIL":4} {tn:7} {name:30} slots={slots}{" per-slot-x" if per_slot else ""} [{label}] K={k} rows={nrows} max|ref|={np.abs(ref).max():.3g} {detail}', flush=True)
sys.exit(0 if ok else 1)
