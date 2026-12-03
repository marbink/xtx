"""KV-cache formats (f16 / q8_0, Hadamard rotation) and the attention kernels against numpy references.
Run inside the container: ./run.sh python3 tools/check_kvq.py [prep] [attn] [ident]

prep : attn_prep_b (RMSNorm, NEOX RoPE on 64 dims, optional H_256 rotation of q/K and H_64 of V, f16 or q8_0 store) vs a
       float64 reference quantised with llama.cpp's rule (d = amax/127 in f32, id = 1/d, q = roundf(x*id), d stored f16).
       Tolerance: q16 max rel 1e-3; q8 values: <= 0.5% of the int8 values off by 1 (f32 vs f64 rounding of x*id at .5
       boundaries / RoPE+FWHT summation order), none by more; scales rel <= 1e-3; f16 cache values rel <= 1e-3.
attn : fattn (prefill, WMMA) and fdq (decode / verify batch, 1..5 tokens) + merge for every K/V format, with and without the
       inverse V rotation, vs float64 softmax attention over the dequantised cache (q*d rounded to f16 exactly as the
       kernels). Tolerance max|d| <= 2e-3 * max|ref| (P rounded to f16 as llama.cpp).
ident: fdq with NT tokens (verify batch) vs NT separate 1-token calls at positions pos0+t: bitwise identical required,
       with random garbage in the cache past each token's position."""
import os, subprocess, sys
import numpy as np

XTX = './target/release/xtx'
D = 'out/kt/kvq'
os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(7)
ok = True
which = sys.argv[1:] or ['prep', 'attn', 'ident']


def run(args):
    r = subprocess.run([XTX] + args, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit('xtx failed')


def hadamard(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


H256, H64 = hadamard(256), hadamard(64)


def q8(x):
    """x [..., 256] -> (int8 [..., 256], f16 scales [..., 8]) with llama.cpp's quantize_f32_q8_0_block rule"""
    x = x.astype(np.float32)
    b = x.reshape(*x.shape[:-1], 8, 32)
    amax = np.abs(b).max(-1).astype(np.float32)
    d = (amax / np.float32(127)).astype(np.float32)
    idv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, 1), 0).astype(np.float32)
    v = (b * idv[..., None]).astype(np.float32).astype(np.float64)
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    return q.reshape(x.shape).astype(np.int8), d.astype(np.float16)


def deq(q, d):
    """f16(q * d) exactly as the kernels (product exact in f32, one rounding to f16)"""
    b = q.reshape(*q.shape[:-1], 8, 32).astype(np.float32) * d.astype(np.float32)[..., None]
    return b.astype(np.float16).reshape(q.shape)


def tiles_k(x, dt):   # [ctx][256] -> tile (key/16, dim/16), row = key
    c = x.shape[0]
    return np.ascontiguousarray(x.reshape(c // 16, 16, 16, 16).transpose(0, 2, 1, 3)).astype(dt).tobytes()


def tiles_v(x, dt):   # [ctx][256] -> tile (key/16, dim/16), row = dim
    c = x.shape[0]
    return np.ascontiguousarray(x.reshape(c // 16, 16, 16, 16).transpose(0, 2, 3, 1)).astype(dt).tobytes()


def cache_bytes(x, is_k, q8fmt):
    """one head [ctx][256] in the device format"""
    if not q8fmt:
        return (tiles_k if is_k else tiles_v)(x.astype(np.float16), np.float16)
    q, d = q8(x)
    vals = (tiles_k if is_k else tiles_v)(q, np.int8)
    sc = d if is_k else np.ascontiguousarray(d.T)   # K [key][8], V [8][key]
    return vals + sc.astype(np.float16).tobytes()


def cache_values(x, q8fmt):
    """values the kernels compute with (f16)"""
    if not q8fmt:
        return x.astype(np.float16).astype(np.float64)
    q, d = q8(x)
    return deq(q, d).astype(np.float64)


def parse_cache(b, ctx, is_k, q8fmt):
    """device bytes of one head -> (values [ctx][256] as float64 dequantised, int8 or None, scales or None)"""
    if not q8fmt:
        a = np.frombuffer(b[:ctx * 512], np.float16).reshape(ctx // 16, 16, 16, 16)
        a = a.transpose(0, 2, 1, 3) if is_k else a.transpose(0, 3, 1, 2)
        return a.reshape(ctx, 256).astype(np.float64), None, None
    a = np.frombuffer(b[:ctx * 256], np.int8).reshape(ctx // 16, 16, 16, 16)
    a = (a.transpose(0, 2, 1, 3) if is_k else a.transpose(0, 3, 1, 2)).reshape(ctx, 256)
    s = np.frombuffer(b[ctx * 256:ctx * 272], np.float16)
    s = s.reshape(ctx, 8) if is_k else s.reshape(8, ctx).T
    return deq(a, s).astype(np.float64), a, s


if 'prep' in which:
    ctx, eps, ts = 512, 1e-6, 10000000.0 ** (-2.0 / 64)
    for (T, pos0, kq, vq, rot) in [(1, 0, 0, 0, 0), (3, 37, 0, 0, 0), (1, 5, 1, 1, 1), (4, 100, 1, 1, 1), (2, 300, 1, 1, 0),
                                   (3, 64, 1, 0, 1), (2, 17, 0, 1, 1)]:
        kr, vr = int(kq and rot), int(vq and rot)
        qkv = (rng.standard_normal((T, 9216)) * 1.5).astype(np.float32)
        qkv[:, 8192:9216] *= rng.uniform(0.1, 3, (T, 1024)).astype(np.float32)   # outliers in K/V
        qn = rng.uniform(0.5, 1.5, 256).astype(np.float32); kn = rng.uniform(0.5, 1.5, 256).astype(np.float32)
        qkv.tofile(f'{D}/qkv.f32'); qn.tofile(f'{D}/qn.f32'); kn.tofile(f'{D}/kn.f32')
        open(f'{D}/meta.txt', 'w').write(f'{T} {pos0} {ctx} {kq} {vq} {kr} {vr}')
        run(['prep-test', '--dir', D])
        q16 = np.fromfile(f'{D}/q16.f16', np.float16).reshape(T, 16, 256).astype(np.float64)
        kb, vb = open(f'{D}/k.bin', 'rb').read(), open(f'{D}/v.bin', 'rb').read()
        hk = ctx * (272 if kq else 512); hv = ctx * (272 if vq else 512)
        worst_q, nbad, n1, nval, wsc, wf = 0.0, 0, 0, 0, 0.0, 0.0

        def rope(y, pos):
            y = y.copy(); th = pos * ts ** np.arange(32)
            c, s = np.cos(th), np.sin(th)
            a, b = y[:32].copy(), y[32:64].copy()
            y[:32] = a * c - b * s; y[32:64] = a * s + b * c
            return y
        for t in range(T):
            pos = pos0 + t
            row = qkv[t].astype(np.float64)
            for hh in range(16):
                x = row[hh * 512:hh * 512 + 256]
                y = rope(x / np.sqrt(np.mean(x * x) + eps) * qn, pos)
                if kr: y = H256 @ y
                ref = y / 16
                worst_q = max(worst_q, np.abs(q16[t, hh] - ref).max() / np.abs(ref).max())
            for kvh in range(2):
                x = row[8192 + kvh * 256:8192 + kvh * 256 + 256]
                kref = rope(x / np.sqrt(np.mean(x * x) + eps) * kn, pos)
                if kr: kref = H256 @ kref
                vref = row[8704 + kvh * 256:8704 + kvh * 256 + 256].copy()
                if vr: vref = (H64 @ vref.reshape(4, 64).T).T.reshape(256)
                for is_k, ref, fq, buf, hs in ((True, kref, kq, kb, hk), (False, vref, vq, vb, hv)):
                    vals, qi, sc = parse_cache(buf[kvh * hs:(kvh + 1) * hs], ctx, is_k, fq)
                    if fq:
                        rq, rd = q8(ref[None].astype(np.float32))
                        diff = np.abs(qi[pos].astype(int) - rq[0].astype(int))
                        nbad += int((diff > 1).sum()); n1 += int((diff == 1).sum()); nval += 256
                        wsc = max(wsc, float(np.abs(sc[pos].astype(np.float64) - rd[0].astype(np.float64)).max() / np.abs(rd[0].astype(np.float64)).max()))
                    else:
                        wf = max(wf, float(np.abs(vals[pos] - ref).max() / np.abs(ref).max()))
        good = worst_q <= 1e-3 and nbad == 0 and n1 <= 0.005 * max(nval, 1) and wsc <= 1e-3 and wf <= 1e-3
        ok &= good
        print(f'prep T={T} pos0={pos0:3d} K {"q8" if kq else "f16"} V {"q8" if vq else "f16"} rot K{kr}V{vr}: q16 rel {worst_q:.1e}, '
              f'int8 off-by-1 {n1}/{nval} (>1: {nbad}), scale rel {wsc:.1e}, f16 rel {wf:.1e} {"OK" if good else "FAIL"}', flush=True)


def attn_case(T, pos0, nsplit, kq, vq, vrot, path, ctx=None, garbage=False, q=None, kv=None, tag=''):
    ctx = ctx or ((pos0 + T + 63) // 64) * 64 + 64
    if q is None:
        q = (rng.standard_normal((T, 16, 256)) * 0.15).astype(np.float16)
    if kv is None:
        kc = rng.standard_normal((2, ctx, 256)).astype(np.float32)
        kc[:, :, rng.integers(0, 256, 6)] *= 6            # a few outlier dims
        v = rng.standard_normal((2, ctx, 256)).astype(np.float32)
        kv = (kc, v)
    kc, v = kv
    q.tofile(f'{D}/q.f16')
    open(f'{D}/k.bin', 'wb').write(b''.join(cache_bytes(kc[h], True, kq) for h in range(2)))
    open(f'{D}/v.bin', 'wb').write(b''.join(cache_bytes(v[h], False, vq) for h in range(2)))
    open(f'{D}/meta.txt', 'w').write(f'{T} {pos0} {ctx} {nsplit} {kq} {vq} {vrot} {path}')
    run(['fattn-test', '--dir', D])
    return np.fromfile(f'{D}/out.f32', np.float32).reshape(T, 16, 256), q, (kc, v), ctx


if 'attn' in which:
    cases = [(1, 0, 1, 'p'), (5, 0, 1, 'p'), (33, 70, 1, 'p'), (64, 129, 1, 'p'), (7, 500, 2, 'p'),
             (33, 70, 1, 'c64'), (64, 129, 1, 'c128'), (7, 500, 1, 'c256'), (5, 2000, 1, 'c1024'),
             (1, 37, 16, 'd'), (1, 300, 4, 'd'), (4, 1000, 64, 'd'), (5, 3000, 8, 'd'), (3, 63, 4, 'd'), (2, 4095, 16, 'd')]
    for kq, vq, vrot in [(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 0), (0, 1, 1)]:
        for T, pos0, nsplit, path in cases:
            if path.startswith('c') and not (kq or vq): continue
            out, q, (kc, v), ctx = attn_case(T, pos0, nsplit, kq, vq, vrot, path)
            K = [cache_values(kc[h], kq) for h in range(2)]
            V = [cache_values(v[h], vq) for h in range(2)]
            ref = np.zeros((T, 16, 256))
            for t in range(T):
                nk = pos0 + t + 1
                for hh in range(16):
                    kv = hh // 8
                    s = K[kv][:nk] @ q[t, hh].astype(np.float64)
                    p = np.exp(s - s.max())
                    o = (p @ V[kv][:nk]) / p.sum()
                    if vrot: o = (H64 @ o.reshape(4, 64).T).T.reshape(256)
                    ref[t, hh] = 0.5 * o
            err = float(np.abs(out - ref).max() / np.abs(ref).max())
            good = err <= 2e-3
            ok &= good
            print(f'attn {"prefill" if path == "p" else "decode " if path == "d" else "chunked"} K {"q8 " if kq else "f16"} V {"q8 " if vq else "f16"} vrot {vrot} '
                  f'T={T:3d} pos0={pos0:4d} nsplit={nsplit:3d}: max|d|/max|ref| {err:.2e} {"OK" if good else "FAIL"}', flush=True)

if 'ident' in which:
    for kq, vq in [(0, 0), (1, 1), (1, 0), (0, 1)]:
        for NT, pos0, nsplit in [c for c in [(4, 100, 16), (4, 16382, 256), (5, 16380, 256), (3, 8000, 64), (2, 63, 4), (4, 65530, 256), (5, 200, 16), (5, 16379, 256)]
                                 if not os.environ.get('ONLY') or str(c[0]) + ',' + str(c[1]) in os.environ['ONLY'].split(';')]:
            ctx = max(((pos0 + NT + 255) // 256) * 256, 256 * nsplit if nsplit < 256 else 0)
            ctx = max(ctx, ((pos0 + NT + 63) // 64) * 64 + 64)
            ctx = ((ctx + 255) // 256) * 256
            kc = rng.standard_normal((2, ctx, 256)).astype(np.float32)
            v = rng.standard_normal((2, ctx, 256)).astype(np.float32)
            outb, q, _, _ = attn_case(NT, pos0, nsplit, kq, vq, 0, 'd', ctx=ctx, kv=(kc, v))
            nbad = 0
            for t in range(NT):
                # the 1-token call sees different (garbage) cache contents past its own position
                kc2, v2 = kc.copy(), v.copy()
                if not os.environ.get('NOGARB'):
                    kc2[:, pos0 + t + 1:] = rng.standard_normal(kc2[:, pos0 + t + 1:].shape) * 3
                    v2[:, pos0 + t + 1:] = rng.standard_normal(v2[:, pos0 + t + 1:].shape) * 3
                if os.environ.get('ZEROV'):
                    v2[:, pos0 + t + 1:] = 0
                o1, _, _, _ = attn_case(1, pos0 + t, nsplit, kq, vq, 0, 'd', ctx=ctx, q=q[t:t + 1].copy(), kv=(kc2, v2))
                nb = int((o1[0].view(np.uint32) != outb[t].view(np.uint32)).sum())
                if nb and os.environ.get('VERBOSE'):
                    print(f'   token {t}: {nb} differ, max|d| {np.abs(o1[0] - outb[t]).max():.3e}, nan batch {np.isnan(outb[t]).sum()} single {np.isnan(o1[0]).sum()}')
                nbad += nb
            good = nbad == 0
            ok &= good
            print(f'ident K {"q8 " if kq else "f16"} V {"q8 " if vq else "f16"} NT={NT} pos0={pos0:6d} nsplit={nsplit:3d}: '
                  f'{nbad} values differ from the 1-token calls {"OK" if good else "FAIL"}', flush=True)

print('ALL OK' if ok else 'SOME FAILED')
