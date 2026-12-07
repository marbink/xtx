#!/usr/bin/env python3
"""Summarise an N1 window (tools/n1_window.sh): identity of n-gram drafting vs plain greedy / serve identity, speed of the
21 prompts (off / on, alternating processes), agent replay speed + quality (off / on), n-gram counters. Aggregates only.
  usage: python3 tools/n1_summary.py out/n1w/window-<date> [--ident]"""
import glob, json, os, re, statistics, sys

O = sys.argv[1]
def rf(n):
    p = os.path.join(O, n)
    return open(p, errors='replace').read() if os.path.exists(p) else ''
def last_json(txt):
    for l in reversed(txt.splitlines()):
        if l.startswith('{'):
            try: return json.loads(l)
            except Exception: pass
    return {}
med = lambda v: statistics.median(v) if v else None
def f(v, d=1): return f'{v:.{d}f}' if isinstance(v, (int, float)) else '-'
def spread(v, d=1): return f'{f(med(v), d)} [{f(min(v), d)}-{f(max(v), d)}]' if v else '-'

def runs(fn):
    r, cur, pl = {}, None, None
    for l in rf(fn).splitlines():
        if l.startswith('plain ids:'): pl = l.split(':', 1)[1].split()
        elif l.startswith('=== prompt'): cur = {'plain': pl} if pl else {}; pl = None; r[l.split()[2].rstrip(':').split('/')[-1]] = cur
        elif cur is None: continue
        elif l.startswith('generated ids:') and 'ids' not in cur: cur['ids'] = l.split(':', 1)[1].split()
        elif l.startswith('MTP:'):
            g = re.search(r'(\d+) rounds, drafted (\d+), accepted (\d+).*?([0-9.]+) tokens per round', l)
            if g: cur['rounds'], cur['dr'], cur['ac'], cur['tpr'] = int(g[1]), int(g[2]), int(g[3]), float(g[4])
        elif l.startswith('n-gram:'):
            g = re.search(r'(\d+) of (\d+) rounds.*histogram \[([0-9, ]+)\]', l)
            if g: cur['ng'], cur['hist'] = int(g[1]), [int(x) for x in g[3].split(',')]
        elif l.startswith('verify logits rows'):
            g = re.search(r'(\d+) compared, (\d+) differing', l)
            if g: cur['rows'] = (int(g[1]), int(g[2]))
        elif l.startswith('decode:'):
            g = re.search(r'= ([0-9.]+) tok/s', l)
            if g: cur['tps'] = float(g[1])
    return r

def ident_lines():
    out = []
    fz = runs('ident_force.txt')
    plain = {k: v.get('plain') for k, v in fz.items()}
    if fz:
        rows = [v.get('rows', (0, 0)) for v in fz.values()]
        out.append(f"forced drafts: {sum(v.get('ids') == plain[k] and plain[k] is not None for k, v in fz.items())}/{len(fz)} prompts identical to plain greedy; "
                   f"verify rows vs decode steps {sum(r[0] for r in rows)} compared, {sum(r[1] for r in rows)} differing")
    f4 = runs('ident_force4.txt')
    if f4:
        rows = [v.get('rows', (0, 0)) for v in f4.values()]
        out.append(f"forced drafts, --mtp 4 (B = 5 rows): {sum(v.get('ids') == plain.get(k) and plain.get(k) is not None for k, v in f4.items())}/{len(f4)} prompts identical to plain greedy; verify rows vs decode steps {sum(r[0] for r in rows)} compared, {sum(r[1] for r in rows)} differing")
    for fn, lab in (('ident_mtp.txt', 'MTP2'), ('ident_ng.txt', 'MTP2 + n-gram (gated)'), ('ident_ngalways.txt', 'MTP2 + n-gram (gate off, k down to 1: nearly every round is an n-gram round)')):
        m = runs(fn)
        if not m: out.append(f'{lab}: no output'); continue
        same = sum(v.get('ids') == plain.get(k) and v.get('ids') is not None for k, v in m.items())
        ngr = sum(v.get('ng', 0) for v in m.values()); rd = sum(v.get('rounds', 0) for v in m.values())
        out.append(f"{lab}: {same}/{len(m)} prompts identical to plain greedy; n-gram rounds {ngr} of {rd}")
        bad = [l for l in rf(fn).splitlines() if l.startswith('Error') or 'panicked' in l or 'XTX_CHECK' in l and 'bail' in l.lower()]
        if bad: out.append(f'{fn}: ' + '; '.join(bad[:3]))
    return out

if '--ident' in sys.argv:
    print('\n'.join('n1 ident ' + l for l in ident_lines()) or 'n1 ident: no output'); sys.exit()
md = ['# N1: n-gram drafting gated against MTP2', '', '## Identity (XTX_CHECK=1, 21 prompts, greedy)', ''] + ['- ' + l for l in ident_lines()]
md += ['- ' + rf('si_cmp.txt').strip() if rf('si_cmp.txt') else '- serve identity: not run', '']

# speed of the 21 prompts
sp = {}
for mode in ('off', 'on'):
    for fn in sorted(glob.glob(f'{O}/speed_{mode}_*.txt')):
        r = runs(os.path.basename(fn))
        if not r: continue
        sp.setdefault(mode, []).append(r)
if sp:
    md += ['## Speed, 21 prompts (alternating processes; decode tok/s per process = median over prompts; median [min-max] over processes)', '',
           '| mode | processes | decode tok/s | tokens / round | n-gram rounds % | accepted-length histogram of n-gram rounds |', '|---|---|---|---|---|---|']
    for mode in ('off', 'on'):
        ps = sp.get(mode, [])
        tps = [med([v['tps'] for v in r.values() if 'tps' in v]) for r in ps]
        tpr = [sum(v.get('tpr', 0) * v.get('rounds', 0) for v in r.values()) / max(sum(v.get('rounds', 0) for v in r.values()), 1) for r in ps]
        ngp = [100 * sum(v.get('ng', 0) for v in r.values()) / max(sum(v.get('rounds', 0) for v in r.values()), 1) for r in ps]
        h = [0] * 8
        for r in ps:
            for v in r.values():
                for i, x in enumerate(v.get('hist', [])): h[i] += x
        md.append(f"| {mode} | {len(ps)} | {spread(tps)} | {spread(tpr, 2)} | {spread(ngp)} | {h[:5] if any(h) else '-'} |")
    a, b = [med([v['tps'] for v in r.values() if 'tps' in v]) for r in sp.get('off', [])], [med([v['tps'] for v in r.values() if 'tps' in v]) for r in sp.get('on', [])]
    if a and b: md.append(f'\non / off decode tok/s (medians): {med(b) / med(a):.3f}')
    md.append('')

# replay
S, E, H = {}, {}, {}
for mode in ('off', 'on'):
    for fn in sorted(glob.glob(f'{O}/rs_{mode}_*.txt')):
        r = fn.rsplit('_', 1)[1][:-4]
        s, q = last_json(rf(os.path.basename(fn))), last_json(rf(f're_{mode}_{r}.txt'))
        if s: S.setdefault(mode, []).append(s)
        if q: E.setdefault(mode, []).append(q)
        try: H.setdefault(mode, []).append(json.loads(rf(f'health_replay_{mode}_{r}.json')))
        except Exception: pass
if S or E:
    sv = lambda m, k: [s[k] for s in S.get(m, []) if isinstance(s.get(k), (int, float))]
    qv = lambda m, k: [q[k][0] for q in E.get(m, []) if isinstance(q.get(k), list) and q[k] and q[k][0] is not None]
    md += ['## Agent replay (unchanged replay_speed.py + replay_eval.py; separate xtx serve processes, alternating)', '',
           '| mode | runs | TG tok/s | TG on/off | PP tok/s | draft acc % | errors speed/eval |', '|---|---|---|---|---|---|---|']
    for mode in ('off', 'on'):
        tg, pp, acc = sv(mode, 'tg_tps'), sv(mode, 'pp_tps'), [100 * x for x in sv(mode, 'draft_acc')]
        errs = ','.join(str(s.get('errors', '-')) for s in S.get(mode, [])) + '/' + ','.join(str(q.get('errors', '-')) for q in E.get(mode, []))
        rat = f'{med(tg) / med(sv("off", "tg_tps")):.3f}' if mode == 'on' and tg and sv('off', 'tg_tps') else '1'
        md.append(f'| {mode} | {len(S.get(mode, []))} | {spread(tg)} | {rat} | {spread(pp, 0)} | {spread(acc)} | {errs} |')
    md += ['', '| metric | off | on | on - off (points, medians) |', '|---|---|---|---|']
    for k in ('made_call', 'schema_ok', 'name_match', 'args_exact', 'text_ok'):
        x, y = qv('off', k), qv('on', k)
        md.append(f"| {k} | {spread([100 * v for v in x])} | {spread([100 * v for v in y])} | {f'{100 * (med(y) - med(x)):+.1f}' if x and y else '-'} |")
    ng = [(h.get('xtx', h).get('ngram') or {}) for h in H.get('on', [])]
    ng = [n for n in ng if n]
    if ng:
        r = [n['ng_rounds'] + n['mtp_rounds'] for n in ng]; tk = [n['ng_tokens'] + n['mtp_tokens'] for n in ng]
        md += ['', f"n-gram share of rounds {spread([100 * n['ng_rounds'] / max(n['ng_rounds'] + n['mtp_rounds'], 1) for n in ng])} %, tokens per round (all) "
               f"{spread([t / max(x, 1) for t, x in zip(tk, r)], 2)}; per n-gram round {spread([n['ng_tokens'] / max(n['ng_rounds'], 1) for n in ng], 2)}, "
               f"per MTP round {spread([n['mtp_tokens'] / max(n['mtp_rounds'], 1) for n in ng], 2)}", '']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
