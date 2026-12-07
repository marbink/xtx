#!/usr/bin/env python3
"""Summary of tools/r1_window.sh (docs/QWEN4.md section 25). Reads only the window's own outputs (mb_*.txt microbenchmark
stdout, calib.json, profile JSONs, steps.log) and writes summary.md next to them; the per-kernel roofline of the
profiles comes from tools/roofline_kernels.py. Medians over the alternating reps.

  python3 tools/r1_summary.py OUTDIR
"""
import glob, json, math, os, re, statistics as st, subprocess, sys
O = sys.argv[1].rstrip('/')
HERE = os.path.dirname(os.path.abspath(__file__))
md = []
def w(s=''): md.append(s)
def rd(p): return open(p, errors='replace').read() if os.path.exists(p) else ''
def med(v): return st.median(v) if v else None
calib = {}
try: calib = json.load(open(f'{O}/calib.json'))
except Exception: pass
BW = calib.get('read_gbs') or 917.0
PK = calib.get('wmma_tflops') or 115.0
w(f'# R1 window summary ({os.path.basename(O)})'); w()
w(f'Calibration (xtx prof-calib): DRAM read {BW} GB/s, WMMA f16 {PK} TFLOP/s, no-op launch in a hipGraph {calib.get("noop_graph_us")} us.'); w()

# ---- (1) calibrated streaming ceiling of a small kernel, by bytes per call and grid
lad = {}   # size MiB -> blocks -> [GB/s per rep (best)]
for f in glob.glob(f'{O}/mb_read_*MiB_*.txt'):
    s = int(re.search(r'mb_read_(\d+)MiB', f).group(1))
    for l in rd(f).splitlines():
        m = re.match(r'read ([0-9.]+) MB/call, set \d+ MB, (\d+) blocks x 256: best ([0-9.]+) us ([0-9.]+) GB/s \| median ([0-9.]+) us ([0-9.]+) GB/s', l)
        if m: lad.setdefault(s, {}).setdefault(int(m.group(2)), []).append((float(m.group(4)), float(m.group(6)), float(m.group(3))))
w('## Streaming ceiling of a small kernel by bytes per call and grid (bench-read, cold, median of reps; GB/s of the median call)'); w()
ceil_at = {}
if lad:
    bl = sorted({b for s in lad.values() for b in s})
    w('| MiB per call | ' + ' | '.join(f'{b} WGs' for b in bl) + ' | best grid | best GB/s | % of prof-calib | us at best |'); w('|' + '---|' * (len(bl) + 5))
    for s in sorted(lad):
        row = {b: med([x[1] for x in v]) for b, v in lad[s].items()}
        bb = max(row, key=row.get); ceil_at[s] = row[bb]
        us = s * 1048576 / row[bb] / 1e3
        w(f'| {s} | ' + ' | '.join(f'{row[b]:.0f}' if b in row else '-' for b in bl) + f' | {bb} | {row[bb]:.0f} | {100 * row[bb] / BW:.0f} % | {us:.1f} |')
else: w('no bench-read output.')
w()
def ceil_for(mb):
    """size-matched streaming ceiling (GB/s), log-linear interpolation over the ladder"""
    if not ceil_at: return BW
    xs = sorted(ceil_at); 
    if mb <= xs[0]: return ceil_at[xs[0]]
    if mb >= xs[-1]: return ceil_at[xs[-1]]
    for a, b in zip(xs, xs[1:]):
        if a <= mb <= b:
            t = (math.log(mb) - math.log(a)) / (math.log(b) - math.log(a)); return ceil_at[a] + t * (ceil_at[b] - ceil_at[a])

# ---- (2) real GEMV shapes
w('## Real GEMV shapes, cold, engine default configuration (bench-gemv; one call = one op of a step)'); w()
w('| shape | B | quant | K x rows | experts | MB / call | median us | GB/s | % of 917 | size-matched ceiling GB/s | % of that | min us at that ceiling | gap us |'); w('|' + '---|' * 13)
shapes = {}
for f in sorted(glob.glob(f'{O}/mb_gemv_*.txt')):
    m = re.search(r'mb_gemv_(.+)_b(\d)_(\d+)\.txt', f)
    if not m: continue
    nm, b = m.group(1), int(m.group(2))
    t = rd(f); h = re.search(r'bench \S+ (\S+) NB=(\d+) K=(\d+) rows=(\d+) experts/call=(\d+) weight bytes/call=(\d+)', t)
    ln = re.search(r'(?:q8x|f32x)[^\n]*median\s+([0-9.]+) us\s+([0-9.]+) GB/s', t)
    if not (h and ln): shapes.setdefault((nm, b), {'h': None, 'us': []}); continue
    e = shapes.setdefault((nm, b), {'h': None, 'us': []}); e['h'] = h.groups(); e['us'].append(float(ln.group(1)))
for (nm, b), e in sorted(shapes.items()):
    if not e['h'] or not e['us']: w(f'| {nm} | {b} | no result | | | | | | | | | | |'); continue
    q, nb, k, rows, ex, by = e['h']; by = int(by); us = med(e['us']); gbs = by / us / 1e3
    mb = by / 1048576; ce = ceil_for(mb); tmin = by / ce / 1e3
    w(f'| {nm} | {b} | {q} | {k} x {rows} | {ex} | {by / 1e6:.2f} | {us:.2f} | {gbs:.0f} | {100 * gbs / BW:.0f} % | {ce:.0f} | {100 * gbs / ce:.0f} % | {tmin:.2f} | {us - tmin:.2f} |')
w(); w('Events time back-to-back eager launches: the per-call time contains one launch boundary like the profiler\'s attributed time (no-op eager ~2.4 us).'); w()

# ---- (3) prefill GEMMs
w('## Prefill GEMMs at M = 2048 (gemm-bench; MoE grouped with random top-8 routing)'); w()
w('| tensor | quant | K x N | bm | median ms | TFLOP/s | % of WMMA peak |'); w('|---|---|---|---|---|---|---|')
gm = {}
for f in glob.glob(f'{O}/mb_gemm_*.txt'):
    for l in rd(f).splitlines():
        m = re.match(r'gemm-bench (\S+) (\S+) K=(\d+) N=(\d+) rows=(\d+) bm=(\d+): ([0-9.]+) ms, ([0-9.]+) TFLOP/s', l)
        if m: gm.setdefault(m.group(1, 2, 3, 4, 6), []).append((float(m.group(7)), float(m.group(8))))
for k, v in sorted(gm.items()):
    w(f'| {k[0]} | {k[1]} | {k[2]} x {k[3]} | {k[4]} | {med([x[0] for x in v]):.3f} | {med([x[1] for x in v]):.1f} | {100 * med([x[1] for x in v]) / PK:.0f} % |')
if not gm: w('| no gemm-bench output | | | | | | |')
w()

# ---- (4) attention kernels
w('## Attention kernels (fattn-bench, one full-model layer)'); w()
w('| case | us per layer | TFLOP/s | % of WMMA peak | KV GB/s (read once) | % of 917 |'); w('|---|---|---|---|---|---|')
fa = {}
for f in glob.glob(f'{O}/mb_fattn_*.txt'):
    nm = re.search(r'mb_fattn_(.+)_\d+\.txt', os.path.basename(f)).group(1)
    for l in rd(f).splitlines():
        m = re.search(r'fattn-bench .*?: ([0-9.]+) us per layer, ([0-9.]+) TFLOP/s, KV read once ([0-9.]+) GB/s', l)
        if m: fa.setdefault(nm, []).append(tuple(map(float, m.groups())))
for nm, v in sorted(fa.items()):
    u, t, g = (med([x[i] for x in v]) for i in range(3))
    w(f'| {nm} | {u:.1f} | {t:.1f} | {100 * t / PK:.0f} % | {g:.0f} | {100 * g / BW:.0f} % |')
if not fa: w('| no fattn-bench output | | | | | |')
w()

# ---- (5) per-kernel roofline of the profiles
w('# Per-kernel roofline of the window profiles'); w()
r = subprocess.run([sys.executable, f'{HERE}/roofline_kernels.py', '--window', O, '--depths', ','.join(sorted({re.search(r'prof_p1_(\d+)', p).group(1) for p in glob.glob(f'{O}/prof_p1_*.json')}, key=int)) or '2048', '--kernels'] + (['--calib', f'{O}/calib.json'] if os.path.exists(f'{O}/calib.json') else []), capture_output=True, text=True)
md.append(r.stdout if r.returncode == 0 else f'roofline_kernels failed: {r.stderr[-400:]}')
guards = [l for l in rd(f'{O}/steps.log').splitlines() if re.search(r'Error|panicked|guard|fault|TIMEOUT', l) and 'guard mode' not in l]
w(); w(f'guards / errors / timeouts in steps.log: {len(guards)}' + ('' if not guards else ': ' + ' | '.join(guards[:4])))
open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
