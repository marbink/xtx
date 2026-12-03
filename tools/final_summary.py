#!/usr/bin/env python3
"""Summarise the final comparison window (tools/final_window.sh) into OUT/summary.md: L (llama.cpp reference build) / XF (xtx full
draft vocabulary) / XA0 (xtx adaptive 32k, cold start, state learned on the odd half) / XAC (adaptive 32k, corpus seed,
same learning) side by side, ratios vs L with run-to-run spread, quality, replay_diag categories, depth, VRAM, identity,
soak, and a comparison table. Reads only the window directory (aggregates written by the tools); prints the markdown.
  usage: python3 tools/final_summary.py out/final/window-<date> [--test]"""
import glob, json, os, re, statistics, subprocess, sys

O = sys.argv[1]
TEST = '--test' in sys.argv
CFG = ['L', 'XF', 'XA0', 'XAC']
DESC = {'L': 'llama.cpp reference build, same flags' + (' (TEST: xtx partial stand-in)' if TEST else ''),
        'XF': 'xtx, full draft vocabulary',
        'XA0': 'xtx adaptive 32k, cold start (no seed), state learned on the odd half, restarted from it, no learning while measured',
        'XAC': 'xtx adaptive 32k, corpus-ranked seed, same odd-half learning / restart / measurement'}
TOOLS = os.path.dirname(os.path.abspath(__file__))
md = []
def rf(n):
    p = os.path.join(O, n)
    return open(p, errors='replace').read() if os.path.exists(p) else ''
def js(n):
    try: return json.loads(rf(n))
    except Exception: return {}
def last_json(txt):
    for l in reversed(txt.splitlines()):
        if l.startswith('{'):
            try: return json.loads(l)
            except Exception: pass
    i = txt.rfind('\n{')
    if txt.startswith('{'): i = -1 if i < 0 else i
    for start in ([i + 1] if i >= 0 else []) + [0]:
        try:
            v = json.loads(txt[start:])
            if isinstance(v, dict): return v
        except Exception: pass
    return {}
med = lambda v: statistics.median(v) if v else None
def f(v, d=1): return f'{v:.{d}f}' if isinstance(v, (int, float)) else '-'
def spread(v, d=1): return f'{f(med(v), d)} [{f(min(v), d)}-{f(max(v), d)}]' if v else '-'
def ratio(a, b):   # median ratio [worst-best] from two samples
    if not a or not b: return '-'
    return f'{med(a) / med(b):.3f} [{min(a) / max(b):.3f}-{max(a) / min(b):.3f}]'
def row(*c): md.append('| ' + ' | '.join(str(x) for x in c) + ' |')
def head(*c): row(*c); row(*['---'] * len(c))

md += ['# Final window: llama.cpp reference build vs xtx (full / adaptive cold / adaptive corpus-seeded), MTP3, ctx 131072, ub 2048, f16 KV', '']
if TEST: md += ['**TEST MODE (partial models next to other GPU workloads): every number below is meaningless; plumbing only.**', '']
md += ['| config | meaning |', '|---|---|'] + [f'| {c} | {DESC[c]} |' for c in CFG] + ['']
st = rf('steps.log').splitlines()
if st: md += [f'Window: {st[0][st[0].find("working tree"):][:120] if "working tree" in st[0] else st[0]}; {st[-1].split("] ", 1)[-1]}', '']
skipped = [l.split('] ', 1)[-1] for l in st if ' skip ' in l or 'NOT healthy' in l or 'FAILED' in l]
if skipped: md += ['**Skipped / failed steps:** ' + '; '.join(skipped), '']
bad_rc = [l.split('] ', 1)[-1] for l in st if re.search(r'end \S+ rc=(?!0\b)', l)]
if bad_rc: md += ['Non-zero exit codes: ' + '; '.join(bad_rc), '']

# ---------------------------------------------------------------- replay passes
P = {}   # cfg -> kind -> list of summaries
for fn in sorted(glob.glob(f'{O}/rp_*.txt')):
    m = re.match(r'rp_([A-Z0-9]+)_(even|all|learn)(\d+)\.txt', os.path.basename(fn))
    if not m: continue
    s = last_json(open(fn, errors='replace').read())
    if s: P.setdefault(m[1], {}).setdefault(m[2], []).append((int(m[3]), s))
def vals(c, kind, key):
    return [s[key] for _, s in sorted(P.get(c, {}).get(kind, [])) if s.get(key) is not None]
def pct(v): return [100 * x for x in v]

md += ['## Agent replay (tools/opt6_replay.py: same body as replay_speed.py / replay_eval.py, greedy; median [min-max] over runs)', '',
       'even = the held-out half (XA0/XAC never learned these items; L/XF the identical requests); all = full set (XA0/XAC: odd items '
       'in-sample, no learning during the runs).', '']
head('config', 'set', 'runs', 'turns (err)', 'TG tok/s', 'TG vs L', 'PP tok/s', 'PP vs L', 'draft acc %', 'gen tokens')
for kind in ('even', 'all'):
    for c in CFG:
        if not P.get(c, {}).get(kind): row(c, kind, 0, '-', '-', '-', '-', '-', '-', '-'); continue
        tg, pp, acc = vals(c, kind, 'tg_tps'), vals(c, kind, 'pp_tps'), pct(vals(c, kind, 'draft_acc'))
        tl, pl = vals('L', kind, 'tg_tps'), vals('L', kind, 'pp_tps')
        turns = ','.join(f"{s['turns']}({s['errors']})" for _, s in sorted(P[c][kind]))
        row(c, kind, len(tg), turns, spread(tg), ratio(tg, tl) if c != 'L' else '1', spread(pp, 0), ratio(pp, pl) if c != 'L' else '1',
            spread(acc), ','.join(str(x) for x in vals(c, kind, 'gen_tokens')))
md.append('')
lp = [(c, s) for c in ('XA0', 'XAC') for _, s in sorted(P.get(c, {}).get('learn', []))]
if lp:
    md += ['Learning passes (odd half, learning on; before the restart): ' + '; '.join(f"{c} TG {f(s.get('tg_tps'))}, acc {f(100 * (s.get('draft_acc') or 0))}%" for c, s in lp), '']

# coverage of the measured passes (cumulative /draft-vocab counters, difference between readings)
cov = []
for c in ('XA0', 'XAC'):
    prev = js(f'dv_{c}_idle.json')
    tags = [t for k in ('even', 'all') for t in [f'{k}{n}' for n, _ in sorted(P.get(c, {}).get(k, []))]]
    for t in tags:
        d = js(f'dv_{c}_{t}.json')
        if not d or not prev: continue
        dn = d.get('seen_tokens', 0) - prev.get('seen_tokens', 0); dw = d.get('seen_windows3', 0) - prev.get('seen_windows3', 0)
        if dn > 0:
            cov.append(f"{c} {t}: {100 * (d['seen_hits'] - prev['seen_hits']) / dn:.2f}% [{100 * (d['seen_hits3'] - prev['seen_hits3']) / max(dw, 1):.1f}% 3-tok], rebuilds {d.get('rebuilds')}")
        prev = d
if cov: md += ['Draft-set coverage of the generated tokens per measured pass (set fixed: no learning): ' + '; '.join(cov), '']
for c in ('XA0', 'XAC'):
    e = re.search(r'fnv ([0-9a-f]+)', rf(f'export_{c}.txt')); s = re.search(r'load set fnv ([0-9a-f]+)', rf(f'server_{c}.log'))
    sl = re.search(r'state loaded from \S+ \((\d+) distinct ids, (\d+) counted tokens\)', rf(f'server_{c}.log'))
    if e or s:
        md.append(f"- {c}: restarted server's draft set fnv {s[1] if s else '?'} vs ranking exported for depth-bench {e[1] if e else '?'}: "
                  f"{'IDENTICAL' if e and s and e[1] == s[1] else 'DIFFERENT / missing'}" + (f'; state {sl[1]} distinct ids, {sl[2]} counted tokens' if sl else ''))
md.append('')

# ---------------------------------------------------------------- quality
QK = ('made_call', 'valid_name', 'valid_json', 'schema_ok', 'name_match', 'all_names_match', 'args_exact', 'leaked_markup', 'text_ok')
def q(c, kind):
    return [s['quality'] for _, s in sorted(P.get(c, {}).get(kind, [])) if s.get('quality')]
def qcell(qs, k):
    v = [x[k][0] for x in qs if x.get(k) and x[k][0] is not None]
    if not v: return '-'
    n = qs[0][k][1]
    return f'{100 * med(v):.1f}% (n {n}' + (')' if min(v) == max(v) else f', runs {100 * min(v):.1f}-{100 * max(v):.1f})')
md += ['## Quality (replay_eval.py metrics; call turns for the call metrics, text turns for text_ok; median over runs)', '']
for kind in ('even', 'all'):
    head(f'{kind}: config', *QK, 'args_sim')
    for c in CFG:
        qs = q(c, kind)
        if not qs: row(c, *['-'] * (len(QK) + 1)); continue
        row(c, *[qcell(qs, k) for k in QK], f(med([x['args_sim_mean'] for x in qs if x.get('args_sim_mean') is not None]), 3))
    md.append('')
# external replay harness ($BENCH_DIR) (full set, unchanged scripts)
real = []
for c in CFG:
    for fn in sorted(glob.glob(f'{O}/real_speed_{c}_*.txt')):
        r = fn.rsplit('_', 1)[1][:-4]
        s, e = last_json(rf(os.path.basename(fn))), last_json(rf(f'real_eval_{c}_{r}.txt'))
        rate = lambda k: f'{100 * e[k][0]:.0f}%' if isinstance(e.get(k), list) and e[k] and e[k][0] is not None else '-'
        real.append(f"| {c} | {r} | {f(s.get('tg_tps'))} | {f(s.get('pp_tps'), 0)} | {f(100 * s['draft_acc']) if s.get('draft_acc') else '-'} | "
                    f"{s.get('errors', '-')}/{e.get('errors', '-')} | " + ' | '.join(rate(k) for k in ('made_call', 'valid_name', 'valid_json', 'schema_ok', 'name_match', 'args_exact', 'text_ok')) + ' |')
if real:
    md += ['Cross-check with the unchanged external replay_speed.py / replay_eval.py (full set, after the measurements; XA0/XAC learn '
           'during these runs):', '', '| config | run | TG | PP | acc % | err s/e | made_call | valid_name | valid_json | schema_ok | name_match | args_exact | text_ok |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|'] + real + ['']

# ---------------------------------------------------------------- diag
DG = {c: (js(f'diag_{c}.json').get('counts') or {}) for c in CFG}
keys = sorted(set().union(*[set(v) for v in DG.values()]))
if keys:
    md += ['## replay_diag categories (full set, counts; XA0/XAC: learning on during this run, outputs unaffected)', '']
    head('category', *CFG)
    for k in keys: row(k, *[DG[c].get(k, 0) for c in CFG])
    md.append('')

# ---------------------------------------------------------------- depth
R = re.compile(r'RESULT (?:(\S+) )?depth (\d+)(?: \[([^\]]+)\])?: PP (\d+) tok/s \(min (\d+) max (\d+)\), TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)'
               r'(?:, acceptance ([\d.]+)% \(min ([\d.]+) max ([\d.]+)\))?(?:.*?round ([\d.]+) ms)?(?:.*?text identical to \[\w+\]: (\d+/\d+))?')
D = {}   # (row label, depth) -> match
for fn, lab in (('depth_xa0.txt', ('XF (run 1)', 'XA0 ranking')), ('depth_xac.txt', ('XF (run 2)', 'XAC ranking')), ('depth_L.txt', ('L', 'L'))):
    for m in R.finditer(rf(fn)):
        name = lab[0] if (m[3] in (None, 'full')) else lab[1]
        D[(name, int(m[2]))] = m
rows_d = ['L', 'XF (run 1)', 'XF (run 2)', 'XA0 ranking', 'XAC ranking']
depths = sorted({d for _, d in D})
if D:
    md += ['## PP / TG vs depth (real text = CORPUS files by path, identical ids; chunk 2048, gen 128; median [min-max] over reps)', '',
           'Rankings: "XF" = full draft vocabulary; "XA0 ranking" / "XAC ranking" = depth-bench --draft-vocab 32768 with the ranking exported '
           'from the learned state file (xtx draft-vocab-export: exactly the restarted server\'s top-32k set, static during the bench); XF '
           'and the ranking variant run interleaved on the same snapshots (depth_xa0.txt / depth_xac.txt), so XF has two samples. '
           'L = llama.cpp reference build with the same ids (tools/llama_depth.py).', '']
    head('depth', 'config', 'PP tok/s', 'PP vs L', 'TG tok/s', 'TG vs L [worst-best]', 'acceptance %', 'ms/round', 'text = full')
    for d in depths:
        ref = D.get(('L', d))
        for n in rows_d:
            m = D.get((n, d))
            if not m: continue
            pr = f'{int(m[4]) / int(ref[4]):.3f}' if ref and n != 'L' else ''
            tr = f'{float(m[7]) / float(ref[7]):.3f} [{float(m[8]) / float(ref[9]):.3f}-{float(m[9]) / float(ref[8]):.3f}]' if ref and n != 'L' else ''
            row(d, n, f'{m[4]} [{m[5]}-{m[6]}]', pr, f'{m[7]} [{m[8]}-{m[9]}]', tr, f'{m[10]} [{m[11]}-{m[12]}]' if m[10] else '-', m[13] or '-', m[14] or '-')
    md.append('')

# ---------------------------------------------------------------- VRAM
T = {}
for line in rf('telemetry.tsv').splitlines():
    p = line.split('\t')
    if len(p) < 3: continue
    try: T.setdefault(p[1], []).append(int(p[2]))
    except ValueError: pass
def cfg_of(step): return step.split(':')[0] if ':' in step else step
md += ['## VRAM (sysfs device total; xtx: hipMemGetInfo via /health)', '']
head('config', 'idle after load MiB (sampler median)', 'peak MiB (sampler, all its steps)', 'peak step', 'xtx after load MB', 'xtx peak MB (/health end)')
for c in CFG + ['MTP0', 'SOAK', 'depth']:
    steps = {k: v for k, v in T.items() if cfg_of(k) == c}
    if not steps: continue
    pk = max(steps, key=lambda k: max(steps[k]))
    idle = T.get(f'{c}:idle', [])
    h = (js(f'health_{c}_idle.json').get('xtx') or {}); he = (js(f'health_{c}_end.json').get('xtx') or {})
    row(c, med(idle) if idle else '-', max(steps[pk]), pk, h.get('xtx_vram_after_load_mb', '-'), he.get('xtx_vram_peak_mb', '-'))
md.append('')

# ---------------------------------------------------------------- identity / parity
def outs(n):
    try: return json.load(open(os.path.join(O, f'ident_{n}.json')))['out']
    except Exception: return None
md += ['## Identity and parity (tools/m4_prompts: 20 public prompts, greedy, 256 tokens)', '']
ref = outs('MTP0')
for c in ('XF', 'XA0'):
    a = outs(c)
    if a is not None and ref is not None:
        md.append(f'- {c} MTP3 vs xtx plain (MTP 0): {sum(x == y for x, y in zip(a, ref))}/{len(ref)} identical' + ('' if len(a) == len(ref) else ' (COUNT MISMATCH)'))
    else: md.append(f'- {c} MTP3 vs plain: n/a')
dv = js('dv_XA0_end.json')
if dv: md.append(f"  (XA0 server at the end of its session: {dv.get('rebuilds')} re-ranks, max stall {f(dv.get('max_rebuild_ms'), 2)} ms)")
a, b = outs('L'), outs('XF')
if a is not None and b is not None:
    md.append(f'- informative: L vs XF chat outputs identical {sum(x == y for x, y in zip(a, b))}/{len(a)} (greedy, different kernels: not expected to be 20/20)')
if os.path.exists(f'{O}/probe_L.json') and os.path.exists(f'{O}/probe_XF.json'):
    r = subprocess.run([sys.executable, os.path.join(TOOLS, 'kv_probe.py'), 'cmp', f'{O}/probe_L.json', f'{O}/probe_XF.json'], capture_output=True, text=True)
    md += ['- informative: server probe L (reference) vs XF (/completion greedy 32 tokens, top-20 logprobs):', '', '```'] + r.stdout.strip().splitlines() + ['```']
md.append('')

# ---------------------------------------------------------------- soak
t = rf('soak.txt')
if t:
    d0, d1 = js('dv_SOAK_idle.json'), js('dv_SOAK_end.json')
    soak = re.findall(r'soak: .*', t)
    md += ['## 300-request soak, XA0 config (restarted from a copy of the learned state; tools/m5_serve_test.py)', '',
           f'- {len(re.findall(r"^PASS", t, re.M))} PASS, {len(re.findall(r"^FAIL", t, re.M))} FAIL' + (': ' + '; '.join(l[:160] for l in t.splitlines() if l.startswith('FAIL')) if 'FAIL' in t else ''),
           f'- {soak[0] if soak else "no soak line"}',
           f"- re-ranks during the soak: {d1.get('rebuilds', 0) - d0.get('rebuilds', 0) if d1 else '?'}, max rebuild stall {f(d1.get('max_rebuild_ms'), 2)} ms, "
           f"last ranking {f(d1.get('last_rank_ms'), 2)} ms; xtx VRAM after load {(js('health_SOAK_idle.json').get('xtx') or {}).get('xtx_vram_after_load_mb', '-')} MB, "
           f"peak {(js('health_SOAK_end.json').get('xtx') or {}).get('xtx_vram_peak_mb', '-')} MB", '']

# ---------------------------------------------------------------- comparison table
md += ['## Comparison table (ratios vs L: median [worst-best over runs]; quality: percentage points vs L, median over runs)', '']
head('metric', *CFG)
def rcells(vfun):
    base = vfun('L')
    return [spread(base) if c == 'L' else (f'{spread(vfun(c))} = x{ratio(vfun(c), base)}' if vfun(c) else '-') for c in CFG]
row('TG replay held-out (even) tok/s', *rcells(lambda c: vals(c, 'even', 'tg_tps')))
row('TG replay full set tok/s', *rcells(lambda c: vals(c, 'all', 'tg_tps')))
row('PP replay held-out tok/s', *rcells(lambda c: vals(c, 'even', 'pp_tps')))
row('draft acceptance held-out %', *[spread(pct(vals(c, 'even', 'draft_acc'))) for c in CFG])
dmap = {'L': 'L', 'XF': 'XF (run 1)', 'XA0': 'XA0 ranking', 'XAC': 'XAC ranking'}
for d in [x for x in (0, 32768, 126976, 256) if x in depths]:
    cells = []
    for c in CFG:
        m, ref = D.get((dmap[c], d)), D.get(('L', d))
        if not m: cells.append('-'); continue
        cells.append(f'{m[7]}' + (f' = x{float(m[7]) / float(ref[7]):.3f}' if ref and c != 'L' else ''))
    row(f'depth TG at {d} tok/s', *cells)
for k in ('made_call', 'schema_ok', 'name_match', 'args_exact', 'text_ok'):
    def qv(c, k=k):
        v = [x[k][0] for x in q(c, 'even') if x.get(k) and x[k][0] is not None]
        return med(v)
    base = qv('L')
    row(f'quality {k} held-out', *[(f'{100 * qv(c):.1f}%' if qv(c) is not None else '-') + ('' if c == 'L' or qv(c) is None or base is None else f' ({100 * (qv(c) - base):+.1f} pp)') for c in CFG])
pk = {}
for k, v in T.items():
    c = cfg_of(k)
    if c in CFG: pk[c] = max(pk.get(c, 0), max(v))
row('VRAM peak MiB (device, sampler)', *[pk.get(c, '-') for c in CFG])
md.append('')
md.append('Reading: held-out (even) replay is the headline number for the adaptive variants; "all" adds in-sample items for XA0/XAC. '
          'Outputs are identical between XF / XA0 / XAC by construction (verification uses the full head): quality differences among the '
          'xtx configurations can only come from non-determinism, and are expected to be 0.')
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
