#!/usr/bin/env python3
"""Summary of tools/b1_window.sh (docs/QWEN4.md section 22): batched MTP verify attention, XTX_Q4_VATT=1 ("new") vs
=0 ("old"). Reads only this window's own outputs (generate / decode-bench stdout, stamp-profiler JSONs, prof-calib
JSON, steps.log). Writes summary.md next to them and prints it.

  python3 tools/b1_summary.py OUTDIR [--test]
"""
import glob, json, os, re, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import roofline_summary as rl

O = sys.argv[1]
TEST = '--test' in sys.argv
md = []
def w(s=''): md.append(s)
def rd(p): return open(p, errors='replace').read() if os.path.exists(p) else ''
calib = rl.load(f'{O}/calib.json') or {}

w(f'# {os.environ.get("SUMMARY_TITLE", "B1 window summary")} ({os.path.basename(O)}){" - TEST (partial model, numbers meaningless)" if TEST else ""}')
w()
if calib:
    w(f'Calibration (xtx prof-calib): DRAM read {calib.get("read_gbs")} GB/s, WMMA f16 {calib.get("wmma_tflops")} TFLOP/s, no-op launch in a '
      f'hipGraph {calib.get("noop_graph_us")} us.')
    w()

# ------------------------------------------------------------------------------------------------ identity
def gen_runs(txt):
    """per prompt: (name, plain ids or None, generated ids, rows compared, rows differing)"""
    out = []
    cur = None
    plain = None
    for l in txt.splitlines():
        if l.startswith('plain ids: '): plain = l[11:].split()
        elif l.startswith('=== prompt '):
            cur = {'name': l[11:].split(':')[0], 'plain': plain, 'rows': None}; plain = None; out.append(cur)
        elif l.startswith('verify logits rows vs decode steps:') and cur is not None:
            m = re.search(r'(\d+) compared, (\d+) differing', l); cur['rows'] = (int(m.group(1)), int(m.group(2)))
        elif l.startswith('generated ids: ') and cur is not None: cur['gen'] = l[15:].split()
        elif l.startswith('MTP: ') and cur is not None:
            m = re.search(r'drafted (\d+), accepted (\d+)', l)
            if m: cur['acc'] = (int(m.group(1)), int(m.group(2)))
    return out

w('## Identity (XTX_CHECK=1)')
w()
f2 = gen_runs(rd(f'{O}/ident_force2.txt'))
ref = {r['name']: r.get('plain') for r in f2}
ok = True
if f2:
    rows = [r['rows'] for r in f2 if r['rows']]
    same = sum(1 for r in f2 if r.get('plain') and r.get('gen') == r['plain'][:len(r.get('gen', []))] and r.get('gen'))
    rc, rdf = sum(x[0] for x in rows), sum(x[1] for x in rows)
    ok &= same == len(f2) and rdf == 0
    w(f'- new forced drafts (--mtp 2 --mtp-force, {len(f2)} prompts): {same} / {len(f2)} outputs equal to plain greedy; verify rows {rc} compared, {rdf} differing')
else:
    w('- new forced drafts: no output'); ok = False
for tag, lab in (('new2', 'new MTP2'), ('old2', 'old MTP2')):
    rr = gen_runs(rd(f'{O}/ident_{tag}.txt'))
    if not rr: w(f'- {lab}: no output'); ok = False; continue
    eq = sum(1 for r in rr if ref.get(r['name']) and r.get('gen') == ref[r['name']][:len(r.get('gen', []))])
    dr = sum(r.get('acc', (0, 0))[0] for r in rr); ac = sum(r.get('acc', (0, 0))[1] for r in rr)
    ok &= eq == len(rr)
    w(f'- {lab}: {eq} / {len(rr)} equal to plain greedy; acceptance {ac} / {dr} = {100 * ac / max(dr, 1):.1f} %')
for p in sorted(glob.glob(f'{O}/ident_qsa_*.txt')):
    r = gen_runs(rd(p))
    name = os.path.basename(p)[len('ident_qsa_'):-4]
    if not r or not r[0].get('rows'): w(f'- QSA boundary run {name}: no result'); ok = False; continue
    r = r[0]
    eq = r.get('plain') and r.get('gen') == r['plain'][:len(r['gen'])]
    ok &= bool(eq) and r['rows'][1] == 0
    w(f'- QSA boundary run {name} (prompt tokens _ forced draft count): output {"== plain" if eq else "DIFFERENT"}, verify rows {r["rows"][0]} compared, '
      f'{r["rows"][1]} differing')
# F1: fused vs separate MoE launches, every output word (tools/f1_window.sh step kident)
for p in sorted(glob.glob(f'{O}/kident_*.txt')):
    for l in rd(p).splitlines():
        m = re.match(r'ident moefuse layer (\d+) \((.*)\) B=(\d): fused vs separate, differing words (\d+)', l)
        if m: w(f'- moe-bench layer {m.group(1)} ({m.group(2)}) B={m.group(3)}: differing words {m.group(4)}'); ok &= m.group(4) == '0'
guards = [l for l in rd(f'{O}/steps.log').splitlines() if re.search(r'Error|panicked|guard|fault', l) and 'guard mode' not in l]
w(f'- guards / errors in steps.log: {len(guards)}' + ('' if not guards else ': ' + ' | '.join(guards[:3])))
w(f'- **identity: {"PASS" if ok and not guards else "FAIL"}**')
w()

# ------------------------------------------------------------------------------------------------ tg
w('## Decode speed (decode-bench, 128 tokens, PLE on, real-text prompt; new / old alternating processes)')
w()
def tg_nums(p):
    n = rl.stdout_nums(p)
    m = re.search(r'^VRAM: (\d+) MB used by this process', rd(p), re.M)
    if m: n['vram'] = int(m.group(1))
    return n
def stat(v): return (statistics.median(v), min(v), max(v)) if v else None
TG = {}
depths = sorted({int(re.search(r'tg_\w+?_(\d+)_\d+\.txt', p).group(1)) for p in glob.glob(f'{O}/tg_*_*_*.txt')})
w('| depth | mode | new tok/s median (min-max) | old tok/s median (min-max) | new / old | acceptance new / old | runs |')
w('|---|---|---|---|---|---|---|')
for d in depths:
    V = {}
    for v in ('new', 'old'):
        V[v] = [tg_nums(p) for p in sorted(glob.glob(f'{O}/tg_{v}_{d}_*.txt'))]
    TG[d] = V
    for mode in ('plain', 'mtp2'):
        s = {}
        acc = {}
        for v in ('new', 'old'):
            if mode == 'plain': vals = [1e3 / n['plain_ms'] for n in V[v] if 'plain_ms' in n]
            else: vals = [1e3 / n['mtp2']['ms_tok'] for n in V[v] if 'mtp2' in n]
            s[v] = stat(vals)
            a = [n['mtp2']['acc'] for n in V[v] if 'mtp2' in n]
            acc[v] = statistics.median(a) if a else None
        if not s['new'] or not s['old']: continue
        ratio = s['new'][0] / s['old'][0]
        at = f'{acc["new"]:.1f} / {acc["old"]:.1f} %' if mode == 'mtp2' and acc['new'] is not None else '-'
        w(f'| {d} | {mode} | {s["new"][0]:.1f} ({s["new"][1]:.1f}-{s["new"][2]:.1f}) | {s["old"][0]:.1f} ({s["old"][1]:.1f}-{s["old"][2]:.1f}) | '
          f'{ratio:.3f} | {at} | {len(V["new"])} + {len(V["old"])} |')
w()
vr = {v: max((n.get('vram', 0) for d in TG for n in TG[d][v]), default=0) for v in ('new', 'old')}
w(f'VRAM used by the decode-bench process (max over the tg runs): new {vr["new"]} MB, old {vr["old"]} MB.')
peaks = re.findall(r'end (\S+) rc=\d+.*VRAM peak (\d+) MiB', rd(f'{O}/steps.log'))
if peaks: w(f'Device VRAM peak over the window: {max(int(x[1]) for x in peaks)} MiB.')
w()

# ------------------------------------------------------------------------------------------------ prof (probe 1)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe_summary.py')).read()
exec(src[src.index('FAM_ORDER'):src.index('def tot(')])   # family(), agg()
ATT = 'attn per-token (prep/QSA/fdx/merge)'
ATT_ROLES = ('attn_prep', 'idx_proj', 'idx_prep', 'idx_score', 'idx_select', 'kv_gather', 'attn', 'attn_merge')
w('## Probe-1 profile: verify cost per extra token (MTP rounds with 0 / 1 / 2 drafts = verify of 1 / 2 / 3 tokens)')
w()
w('Attributed us per round (stamp profiler; site means: a single stall inflates them, see the per-kernel table).')
w()
w('| depth | variant | verify B=1 / 2 / 3 (ms) | verify d/token (ms) | attention family B=1 / 2 / 3 (us) | attention d/token (us) | round d/draft (ms) | launches d/token |')
w('|---|---|---|---|---|---|---|---|')
K = {}
for p in sorted(glob.glob(f'{O}/prof_p1_*_*.json'), key=lambda x: (int(re.search(r'_(\d+)\.json', x).group(1)), x)):
    v, d = re.search(r'prof_p1_(\w+)_(\d+)\.json', p).groups(); d = int(d)
    prof = rl.load(p)
    if not prof: continue
    R = {}
    for nd in (0, 1, 2):
        si = [s for s in prof['sites'] if s['seg'] == f'q4 mtp{nd} round']
        if si: R[nd] = (agg(si), agg([s for s in si if s['phase'] == 'verify']), si)
    if len(R) < 3: continue
    ver = [sum(x[0] for x in R[nd][1].values()) for nd in (0, 1, 2)]
    att = [R[nd][1].get(ATT, [0, 0])[0] for nd in (0, 1, 2)]
    rnd = [sum(x[0] for x in R[nd][0].values()) for nd in (0, 1, 2)]
    ln = [sum(x[1] for x in R[nd][1].values()) for nd in (0, 1, 2)]
    w(f'| {d} | {v} | {" / ".join(f"{x / 1e3:.3f}" for x in ver)} | {(ver[2] - ver[0]) / 2e3:+.3f} | {" / ".join(f"{x:.0f}" for x in att)} | '
      f'{(att[2] - att[0]) / 2:+.1f} | {(rnd[2] - rnd[0]) / 2e3:+.3f} | {(ln[2] - ln[0]) / 2:+.0f} |')
    # per kernel of the attention family: us per round (median of the per-site p50 x calls, robust to stalls)
    kk = {}
    for nd in (0, 1, 2):
        for s in R[nd][2]:
            if s['phase'] != 'verify' or s['role'] not in ATT_ROLES: continue
            a = kk.setdefault(s['role'], [0.0, 0.0, 0.0])
            a[nd] += s['per_call'] * s['us']['p50']
    K[(d, v)] = kk
w()
if K:
    w('Attention family per op, us per round from the per-site p50 (B = 1 / 2 / 3; d = mean increment per extra token):')
    w()
    w('| depth | variant | ' + ' | '.join(ATT_ROLES) + ' | sum d/token |')
    w('|---|---|' + '---|' * (len(ATT_ROLES) + 1))
    for (d, v), kk in sorted(K.items()):
        cells = []
        sd = 0.0
        for r in ATT_ROLES:
            a = kk.get(r)
            if not a: cells.append('-'); continue
            dd = (a[2] - a[0]) / 2; sd += dd
            cells.append(f'{a[0]:.0f}/{a[1]:.0f}/{a[2]:.0f} (d {dd:+.0f})')
        w(f'| {d} | {v} | ' + ' | '.join(cells) + f' | {sd:+.0f} |')
    w()

# ------------------------------------------------------------------------------------------------ distance from the limit
dec = []
for d in depths:
    for v in ('new', 'old'):
        prof = rl.load(f'{O}/prof_p1_{v}_{d}.json')
        ns = TG[d][v]
        pm = [n['plain_ms'] for n in ns if 'plain_ms' in n]
        m2 = [n['mtp2'] for n in ns if 'mtp2' in n]
        nums = {}
        if pm: nums['plain_ms'] = statistics.median(pm)
        if m2:
            nums['mtp2'] = {'ms_tok': statistics.median(x['ms_tok'] for x in m2), 'acc': statistics.median(x['acc'] for x in m2),
                            'tpr': statistics.median(x['tpr'] for x in m2)}
        dec.append((f'{d} {v}', prof, nums))
ceil = calib.get('read_gbs') or 917.0
md += ['## Distance from the limit', '']
w(f'Decode: measured tok/s (median of the tg runs above) vs the tok/s of reading the annotated bytes of a token (weights, distinct routed '
  f'experts, K / V, indexer keys; profiler) at the measured DRAM read ceiling ({ceil:.0f} GB/s). MTP2: the bytes of a profiled 2-draft '
  f'round / the measured tokens per round. Not a reachable target: it ignores launch boundaries, latency-bound kernels and compute.')
w()
md += rl.decode_section(dec, ceil)
w()
pf = rl.load(f'{O}/prof_p8.json')
if pf:
    peak = calib.get('wmma_tflops') or pf['method']['wmma_peak_tflops']
    w(f'Prefill (unchanged by B1; profile of a 34816-token prompt, ub 2048): annotated FLOPs per token x the warm PP vs the measured WMMA f16 '
      f'peak ({peak} TFLOP/s).')
    w()
    md += rl.prefill_section(pf, rl.stdout_nums(f'{O}/p8.txt'), peak)
    w()

open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
