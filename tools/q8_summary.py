#!/usr/bin/env python3
"""Summarise a Qwen4 Q8 window (tools/q8_window.sh) into OUT/summary.md: identity, PP/TG vs depth (xtx decode-bench; xtx serve vs
llama-server none / draft-mtp with identical ids), agent replay speed + quality (xtx serve vs llama-server, same flags; median
[min-max] over runs, ratios, quality deltas), replay_diag categories, upstream parse health, server tests / soak, VRAM peaks.
Reads only the window directory (aggregates written by the tools).
  usage: python3 tools/q8_summary.py out/q8w/window-<date> [--test] | --ident (identity lines only, stdout)"""
import glob, json, os, re, statistics, sys

O = sys.argv[1]
TEST = '--test' in sys.argv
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
    for start in ([i + 1] if i >= 0 else []) + [0]:
        try:
            v = json.loads(txt[start:])
            if isinstance(v, dict): return v
        except Exception: pass
    return {}
med = lambda v: statistics.median(v) if v else None
def f(v, d=1): return f'{v:.{d}f}' if isinstance(v, (int, float)) else '-'
def spread(v, d=1): return f'{f(med(v), d)} [{f(min(v), d)}-{f(max(v), d)}]' if v else '-'
def ratio(a, b):
    if not a or not b: return '-'
    return f'{med(a) / med(b):.3f} [{min(a) / max(b):.3f}-{max(a) / min(b):.3f}]'

# ---------------------------------------------------------------- identity
def runs(fn):
    r, cur, pl = {}, None, None
    for l in rf(fn).splitlines():
        if l.startswith('plain ids:'): pl = l.split(':', 1)[1].split()
        elif l.startswith('=== prompt'): cur = {'plain': pl} if pl else {}; pl = None; r[l.split()[2].rstrip(':').split('/')[-1]] = cur
        elif cur is None: continue
        elif l.startswith('generated ids:') and 'ids' not in cur: cur['ids'] = l.split(':', 1)[1].split()
        elif l.startswith('MTP:'):
            g = re.search(r'drafted (\d+), accepted (\d+)', l)
            if g: cur['dr'], cur['ac'] = int(g[1]), int(g[2])
        elif l.startswith('verify logits rows'):
            g = re.search(r'(\d+) compared, (\d+) differing', l)
            if g: cur['rows'] = (int(g[1]), int(g[2]))
        elif l.startswith('decode:'):
            g = re.search(r'= ([0-9.]+) tok/s', l)
            if g: cur['tps'] = float(g[1])
    return r
def ident_lines():
    out = []
    fz = runs('ident_force2.txt')
    plain = {k: v.get('plain') for k, v in fz.items()}
    if fz:
        rows = [v.get('rows', (0, 0)) for v in fz.values()]
        out.append(f"forced drafts (--mtp 2 --mtp-force): {sum(v.get('ids') == plain[k] and plain[k] is not None for k, v in fz.items())}/{len(fz)} prompts identical to plain greedy; "
                   f"verify rows vs decode steps: {sum(r[0] for r in rows)} compared, {sum(r[1] for r in rows)} differing")
    m = runs('ident_mtp2.txt')
    if m:
        same = sum(v.get('ids') == plain.get(k) and v.get('ids') is not None for k, v in m.items())
        dr = sum(v.get('dr', 0) for v in m.values()); ac = sum(v.get('ac', 0) for v in m.values())
        tps = sorted(v.get('tps', 0) for v in m.values())
        out.append(f"MTP2 (real drafts): {same}/{len(m)} prompts identical to plain greedy; acceptance {ac}/{dr} = {100 * ac / max(dr, 1):.1f} %; "
                   f"decode tok/s median {tps[len(tps) // 2]:.1f}")
    for fn in ('ident_force2.txt', 'ident_mtp2.txt'):
        bad = [l for l in rf(fn).splitlines() if l.startswith('Error') or 'panicked' in l or 'guard' in l.lower() and 'fail' in l.lower()]
        if bad: out.append(f'{fn}: ' + '; '.join(bad[:3]))
    return out
if '--ident' in sys.argv:
    print('\n'.join('ident ' + l for l in ident_lines()) or 'ident: no output')
    sys.exit(0)

md = ['# Qwen4 Q8 window: xtx vs llama.cpp upstream master, same GGUF and server flags', '']
if TEST: md += ['**TEST MODE (partial xtx model next to other GPU workloads, llama = xtx partial stand-in): every number is meaningless; plumbing only.**', '']
st = rf('steps.log').splitlines()
if st: md += [st[0].split('] ', 1)[-1] + f'; {len(st)} log lines up to {st[-1][1:9]}', '']
bad = [l.split('] ', 1)[-1] for l in st if re.search(r'end \S+ rc=(?!0\b)', l) or ' skip ' in l or 'NOT healthy' in l or 'FAILED' in l]
if bad: md += ['**Failed / skipped steps:** ' + '; '.join(bad), '']
md += ['## Identity (XTX_CHECK=1, the 21 prompts, 128 greedy tokens; TEST: 2 prompts, 16 tokens)', ''] + ['- ' + l for l in ident_lines()] + ['']

# ---------------------------------------------------------------- depth
md += ['## PP / TG vs depth', '', '### xtx decode-bench (engine level, real text ids; PP median of warm prefills, TG median of runs)', '']
md += ['| depth | mode | TG tok/s | acceptance % | PP tok/s | identity vs plain |', '|---|---|---|---|---|---|']
for fn in sorted(glob.glob(f'{O}/db_*.txt'), key=lambda p: int(re.search(r'db_(\d+)', p)[1])):
    d = re.search(r'db_(\d+)', fn)[1]; pp = '-'; ident = '-'
    txt = open(fn, errors='replace').read()
    for l in txt.splitlines():
        m = re.match(r'prefill reps: \d+ tokens, (\d+) warm runs: median ([0-9.]+) tok/s \(min ([0-9.]+), max ([0-9.]+)\)', l)
        if m: pp = f'{float(m[2]):.0f} [{float(m[3]):.0f}-{float(m[4]):.0f}]'
        m = re.match(r'MTP\d identity vs plain greedy \((\d+) tokens\): (\S+)', l)
        if m: ident = m[2]
    for l in txt.splitlines():
        m = re.match(r'decode \d+ tokens after a \d+-token prompt \(PLE on.*readback per token\): .* -> ([0-9.]+) tok/s', l)
        if m: md.append(f'| {d} | plain | {float(m[1]):.1f} | - | {pp} | - |')
        m = re.match(r'(MTP\d) decode .* -> ([0-9.]+) tok/s; acceptance \S+ = ([0-9.]+) %', l)
        if m: md.append(f'| {d} | {m[1]} | {float(m[2]):.1f} | {m[3]} | {pp} | {ident} |')
    if 'Error' in txt or 'panicked' in txt: md.append(f'| {d} | ERROR | see {os.path.basename(fn)} | | | |')
md.append('')
R = re.compile(r'RESULT (\S+) depth (\d+): PP (\d+) tok/s \(min (\d+) max (\d+)\), TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)(?:, acceptance ([\d.]+)%)?')
D = {}
for lab, fn in (('xtx serve MTP2', 'ds_X.txt'), ('llama none', 'ds_L_none.txt'), ('llama draft-mtp', 'ds_L_draft-mtp.txt')):
    for m in R.finditer(rf(fn)): D[(lab, int(m[2]))] = m
if D:
    md += ['### Servers, identical ids (tools/llama_depth.py: cached D-token prefix + new 2048-token chunk + 128 greedy tokens; median [min-max] of reps)', '',
           '| depth | engine | PP tok/s | PP vs llama draft-mtp | TG tok/s | TG vs llama draft-mtp [worst-best] | TG vs llama none | acceptance % |', '|---|---|---|---|---|---|---|---|']
    for d in sorted({d for _, d in D}):
        ref, ref0 = D.get(('llama draft-mtp', d)), D.get(('llama none', d))
        for lab in ('xtx serve MTP2', 'llama draft-mtp', 'llama none'):
            m = D.get((lab, d))
            if not m: continue
            pr = f'{int(m[3]) / int(ref[3]):.3f}' if ref and m is not ref else ''
            tr = f'{float(m[6]) / float(ref[6]):.3f} [{float(m[7]) / float(ref[8]):.3f}-{float(m[8]) / float(ref[7]):.3f}]' if ref and m is not ref else ''
            t0 = f'{float(m[6]) / float(ref0[6]):.3f}' if ref0 and m is not ref0 else ''
            md.append(f'| {d} | {lab} | {m[3]} [{m[4]}-{m[5]}] | {pr} | {m[6]} [{m[7]}-{m[8]}] | {tr} | {t0} | {m[9] or "-"} |')
    md.append('')

# ---------------------------------------------------------------- replay
QK = ('made_call', 'schema_ok', 'name_match', 'args_exact', 'text_ok')
S, E = {}, {}
for e in ('X', 'L'):
    for fn in sorted(glob.glob(f'{O}/rs_{e}_*.txt')):
        r = fn.rsplit('_', 1)[1][:-4]
        s, q = last_json(rf(os.path.basename(fn))), last_json(rf(f're_{e}_{r}.txt'))
        if s: S.setdefault(e, []).append(s)
        if q: E.setdefault(e, []).append(q)
def sv(e, k): return [s[k] for s in S.get(e, []) if isinstance(s.get(k), (int, float))]
def qv(e, k): return [q[k][0] for q in E.get(e, []) if isinstance(q.get(k), list) and q[k] and q[k][0] is not None]
if S or E:
    md += ['## Agent replay (unchanged $BENCH_DIR replay_speed.py + replay_eval.py, full set; X = xtx serve, L = llama-server, same flags; median [min-max] over runs)', '',
           '| engine | runs | TG tok/s | TG X/L | PP tok/s | PP X/L | draft acc % | errors speed/eval |', '|---|---|---|---|---|---|---|---|']
    for e in ('X', 'L'):
        tg, pp, acc = sv(e, 'tg_tps'), sv(e, 'pp_tps'), [100 * x for x in sv(e, 'draft_acc')]
        errs = ','.join(f"{s.get('errors', '-')}" for s in S.get(e, [])) + '/' + ','.join(f"{q.get('errors', '-')}" for q in E.get(e, []))
        md.append(f"| {e} | {len(S.get(e, []))} | {spread(tg)} | {ratio(tg, sv('L', 'tg_tps')) if e == 'X' else '1'} | {spread(pp, 0)} | "
                  f"{ratio(pp, sv('L', 'pp_tps')) if e == 'X' else '1'} | {spread(acc)} | {errs} |")
    md += ['', '| metric | X | L | X - L (points, medians) |', '|---|---|---|---|']
    for k in QK:
        x, l = qv('X', k), qv('L', k)
        n = next((q[k][1] for q in E.get('X', []) + E.get('L', []) if isinstance(q.get(k), list) and len(q[k]) > 1), '-')
        dlt = f'{100 * (med(x) - med(l)):+.1f}' if x and l else '-'
        md.append(f"| {k} (n {n}) | {spread([100 * v for v in x])} | {spread([100 * v for v in l])} | {dlt} |")
    md.append('')
DG = {e: (js(f'diag_{e}.json').get('counts') or {}) for e in ('X', 'L')}
keys = sorted(set(DG['X']) | set(DG['L']))
if keys:
    md += ['## replay_diag categories (full set, counts)', '', '| category | X | L |', '|---|---|---|'] + [f'| {k} | {DG["X"].get(k, 0)} | {DG["L"].get(k, 0)} |' for k in keys] + ['']
# upstream parse health: tool-call markup left in content / unparsed calls / server errors under llama.cpp
for e, name in (('L', 'llama.cpp upstream'), ('X', 'xtx')):
    c = DG[e]
    probs = {k: c.get(k, 0) for k in ('markup_in_content', 'exp_call_no_tool_calls') if c.get(k)}
    errs = sum(s.get('errors', 0) or 0 for s in S.get(e, [])) + sum(q.get('errors', 0) or 0 for q in E.get(e, []))
    leak = qv(e, 'leaked_markup')
    if probs or errs or (leak and max(leak) > 0):
        md.append(f'- **{name}: parsing / serving problems on Qwen4**: {probs}, request errors {errs}, leaked_markup {spread([100 * v for v in leak]) if leak else "-"} %')
    elif c or S.get(e):
        md.append(f'- {name}: no tool-call markup in content, no request errors')
md.append('')

# ---------------------------------------------------------------- server tests / soak
srv = rf('serve.txt')
if srv:
    md += ['## Server tests + soak (tools/q7_serve_test.sh)', '']
    md += ['    ' + l for l in srv.splitlines() if re.search(r'(FAIL|soak|VRAM|ALL PASS|FAILURES|passed|identical)', l, re.I)][:40] + ['']
hs = js('health_X_replay_end.json').get('xtx', {})
if hs: md += [f"xtx serve after the replay: VRAM now {hs.get('vram_now_mb')} MB, peak {hs.get('vram_peak_mb')} MB, prompt cache {hs.get('prompt_cache')}, "
              f"grammar fix-ups {hs.get('grammar_fixups')}, roll-backs {hs.get('grammar_rollbacks')}, errors {hs.get('errors')}", '']

# ---------------------------------------------------------------- VRAM per step
md += ['## VRAM peaks per step (device, all processes, MiB)', ''] + ['- ' + l.split('] ', 1)[-1] for l in st if 'VRAM peak' in l] + ['']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
