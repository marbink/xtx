#!/usr/bin/env python3
"""(Historical: XTX_Q4_HCPF was removed in P1, see tools/hcpf_window.sh.)
Summary of tools/hcpf_window.sh (docs/QWEN4.md section 21): prefill hc mixers new (XTX_Q4_HCPF=1) vs old
(XTX_Q4_HCPF=0, same binary) vs the base commit. Reads only the window's own outputs (generate / decode-bench stdout,
stamp-profiler JSONs). Writes summary.md next to them and prints it.

  python3 tools/hcpf_summary.py OUTDIR [--test]
"""
import collections, glob, json, os, re, sys

O = sys.argv[1]
TEST = '--test' in sys.argv
md = []
def w(s=''): md.append(s)

def runs(f):
    """generate stdout -> {prompt: {plain, ids, dr, ac, rows}} (format of tools/q4opt_window.sh)"""
    r, cur, pl = {}, None, None
    if not os.path.exists(f): return r
    for l in open(f, errors='replace'):
        if l.startswith('plain ids:'): pl = l.split(':', 1)[1].split()
        elif l.startswith('=== prompt'):
            cur = {'plain': pl} if pl else {}; pl = None; r[l.split()[2].rstrip(':').split('/')[-1]] = cur
        elif cur is None: continue
        elif l.startswith('generated ids:') and 'ids' not in cur: cur['ids'] = l.split(':', 1)[1].split()
        elif l.startswith('MTP:'):
            g = re.search(r'drafted (\d+), accepted (\d+)', l)
            if g: cur['dr'], cur['ac'] = int(g.group(1)), int(g.group(2))
        elif l.startswith('verify logits rows'):
            g = re.search(r'(\d+) compared, (\d+) differing', l)
            if g: cur['rows'] = (int(g.group(1)), int(g.group(2)))
    return r

def bad_lines(f):
    if not os.path.exists(f): return ['missing']
    return [l.strip() for l in open(f, errors='replace') if re.search(r'^Error|panicked|guard fired|fault|MISMATCH', l)]

w(f'# hcpf window summary ({os.path.basename(O.rstrip("/"))}){" - TEST (numbers meaningless)" if TEST else ""}')
w()
steps = open(f'{O}/steps.log').read().splitlines() if os.path.exists(f'{O}/steps.log') else []
if steps: w(f'`{steps[0]}`'); w()
verdict = []

# ------------------------------------------------------------------------------------------------ ident
w('## Identity (XTX_CHECK=1, greedy, 128 tokens per prompt)')
w()
f2 = runs(f'{O}/ident_force2.txt')
plain = {k: v.get('plain') for k, v in f2.items()}
ident_ok = bool(plain)
if not plain: w('no forced-draft run (ident step not run or failed).')
else:
    rows = [v.get('rows', (0, 0)) for v in f2.values()]
    same = sum(v.get('ids') == plain[k] for k, v in f2.items())
    nd = sum(r[1] for r in rows)
    w(f'- new forced drafts: {same}/{len(plain)} identical to new plain; verify rows vs decode steps: {sum(r[0] for r in rows)} compared, {nd} differing')
    ident_ok &= same == len(plain) and nd == 0
    for tag, lab in (('new2', 'new MTP2'), ('old2', 'old MTP2 (XTX_Q4_HCPF=0)'), ('base2', 'base MTP2 (BASE_REV)')):
        r = runs(f'{O}/ident_{tag}.txt')
        if not r: w(f'- {lab}: missing'); ident_ok = False; continue
        s = sum(v.get('ids') == plain.get(k) for k, v in r.items())
        dr = sum(v.get('dr', 0) for v in r.values()); ac = sum(v.get('ac', 0) for v in r.values())
        w(f'- {lab}: {s}/{len(r)} identical to new plain; acceptance {ac}/{dr} = {100.0 * ac / max(dr, 1):.1f} %')
        ident_ok &= s == len(r) == len(plain)
    bl = [(os.path.basename(f), l) for f in sorted(glob.glob(f'{O}/ident_*.txt')) for l in bad_lines(f)]
    for f, l in bl[:6]: w(f'- {f}: `{l}`')
    ident_ok &= not bl
w()
verdict.append(f'identity: {"PASS" if ident_ok else "FAIL / incomplete"}')

# ------------------------------------------------------------------------------------------------ pp
w('## Prefill speed (decode-bench, warm prefills, ub as in the window)')
w()
def pp(f):
    if not os.path.exists(f): return None
    for l in open(f, errors='replace'):
        m = re.match(r'prefill reps: \d+ tokens, (\d+) warm runs: median ([0-9.]+) tok/s \(min ([0-9.]+), max ([0-9.]+)\)', l)
        if m: return float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(1))
    return None
depths = sorted({int(re.search(r'_(\d+)\.txt$', f).group(1)) for f in glob.glob(f'{O}/pp_*_*.txt')})
if not depths: w('no pp runs.')
else:
    w('| depth | new tok/s (min-max) | old tok/s (min-max) | base tok/s | new / old | new / base |'); w('|---|---|---|---|---|---|')
    for d in depths:
        n, o, b = pp(f'{O}/pp_new_{d}.txt'), pp(f'{O}/pp_old_{d}.txt'), pp(f'{O}/pp_base_{d}.txt')
        fmt = lambda x: f'{x[0]:.0f} ({x[1]:.0f}-{x[2]:.0f}, {x[3]} warm)' if x else '-'
        w(f'| {d} | {fmt(n)} | {fmt(o)} | {fmt(b)} | {n[0] / o[0]:.3f} |' if n and o else f'| {d} | {fmt(n)} | {fmt(o)} | {fmt(b)} | - |', )
        if n and b: md[-1] += f' {n[0] / b[0]:.3f} |'
        else: md[-1] += ' - |'
        if n and o: verdict.append(f'PP {d}: new / old {n[0] / o[0]:.3f}')
w()

# ------------------------------------------------------------------------------------------------ prof
w('## Profile of one prefill ubatch (stamp profiler; hc mixer roles, ms per ubatch)')
w()
def prof(f):
    try: return json.load(open(f))
    except Exception: return None
P = {v: prof(f'{O}/prof_p8_{v}.json') for v in ('new', 'old')}
if not all(P.values()): w('profiles missing.')
else:
    segs = [s['label'] for s in P['new']['segments'] if s['label'].startswith('prefill ub ')]
    want = ['d2k', 'd32k'] if not TEST else ['d0', 'd2k']
    for tag in want:
        lab = next((l for l in segs if l.endswith(' ' + tag)), None)
        if not lab: w(f'### {tag}: no segment (have {", ".join(segs)})'); continue
        res = {}
        for v, p in P.items():
            info = next((s for s in p['segments'] if s['label'] == lab), None)
            if not info: continue
            calls = max(info['calls'], 1)
            roles = collections.defaultdict(lambda: [0.0, 0.0])
            total = 0.0
            for s in p['sites']:
                if s['seg'] != lab: continue
                us = s['us']['mean'] * s['n'] / calls
                total += us
                if s['role'].startswith('hc_'):
                    a = roles[(s['role'], s['kernel'])]; a[0] += us; a[1] += s['n'] / calls
            res[v] = (roles, total)
        if len(res) < 2: continue
        (rn, tn), (ro, to) = res['new'], res['old']
        hn = sum(a[0] for a in rn.values()); ho = sum(a[0] for a in ro.values())
        w(f'### {lab}: ubatch {to / 1e3:.2f} -> {tn / 1e3:.2f} ms (x{to / tn:.3f}); hc mixers {ho / 1e3:.2f} -> {hn / 1e3:.2f} ms (x{ho / max(hn, 1e-9):.2f})')
        w()
        w('| role | old kernel | old ms | old launches | new kernel | new ms | new launches |'); w('|---|---|---|---|---|---|---|')
        byrole = collections.defaultdict(lambda: {'old': [], 'new': []})
        for (r, k), a in ro.items(): byrole[r]['old'].append((k, a))
        for (r, k), a in rn.items(): byrole[r]['new'].append((k, a))
        for r in sorted(byrole, key=lambda r: -sum(a[0] for k, a in byrole[r]['old'])):
            o, n = byrole[r]['old'], byrole[r]['new']
            w(f'| {r} | {"/".join(k for k, a in o)} | {sum(a[0] for k, a in o) / 1e3:.3f} | {sum(a[1] for k, a in o):.0f} | '
              f'{"/".join(k for k, a in n)} | {sum(a[0] for k, a in n) / 1e3:.3f} | {sum(a[1] for k, a in n):.0f} |')
        w()
        verdict.append(f'profile {tag}: hc mixers {ho / 1e3:.1f} -> {hn / 1e3:.1f} ms per ubatch, ubatch x{to / tn:.3f}')

# ------------------------------------------------------------------------------------------------ VRAM + verdict
w('## VRAM peaks and errors (steps.log)')
w()
for l in steps:
    if 'VRAM peak' in l or 'FAILED' in l or 'TIMEOUT' in l or 'skip' in l: w(f'- `{l}`')
w()
w('## Verdict')
w()
ratios = [float(m.group(1)) for v in verdict for m in [re.search(r'new / old ([0-9.]+)', v)] if m]
for v in verdict: w(f'- {v}')
if TEST: w('- TEST window: plumbing only, no decision.')
elif ident_ok and ratios and min(ratios) >= 1.0:
    w('- **default ON is justified (identical outputs, PP not lower at any depth)**: set hcpf_on() to default true.')
else:
    w('- **keep default OFF** (identity incomplete / failed or PP lower at some depth): see the tables above.')
open(f'{O}/summary.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
