"""Summarise the M5 full-GPU window (out/m5_full) into summary.md.
Inputs (tools/m5_full_gpu.sh): telemetry.tsv, xtx_depth_*.txt / llama_depth_mtp3.txt (RESULT lines), replay_*.txt (aggregate JSON
of external replay_speed.py / replay_eval.py), replay_diag_*.json (aggregate counts), grammar_replay.txt, serve test logs.
usage: python3 tools/m5_summary.py out/m5_full"""
import json, os, re, statistics, sys

O = sys.argv[1]
LIMIT = 20480
md = ['# M5 full-GPU window: xtx vs llama.cpp (reference build, same flags, MTP3)', '']
def rf(n):
    p = os.path.join(O, n)
    return open(p, errors='replace').read() if os.path.exists(p) else ''
def last_json(txt):
    try:
        v = json.loads(txt)
        if isinstance(v, dict): return v
    except Exception: pass
    for line in reversed(txt.splitlines()):
        try:
            v = json.loads(line)
            if isinstance(v, dict): return v
        except Exception: pass
    i = txt.rfind('\n{')
    try:
        v = json.loads(txt[i + 1:]) if i >= 0 else None
        return v if isinstance(v, dict) else None
    except Exception: return None
def med(v): return statistics.median(v) if v else None
def f1(v): return f'{v:.1f}' if isinstance(v, (int, float)) else '-'
def spread(v): return f'{f1(med(v))} [{f1(min(v))}-{f1(max(v))}]' if v else '-'

# ---------------------------------------------------------------- VRAM
steps = {}
for line in rf('telemetry.tsv').splitlines():
    f = line.split('\t')
    if len(f) < 7: continue
    try:
        s = steps.setdefault(f[1], {'vram': [], 'sclk': [], 'pw': []})
        s['vram'].append(int(f[2]))
        if int(f[6] or 0) > 50: s['sclk'].append(int(f[3])); s['pw'].append(int(f[4]))
    except ValueError: pass
md += [f'## VRAM per step (sysfs, whole device; VRAM limit for xtx steps {LIMIT} MiB)', '',
       '| step | VRAM peak MiB | VRAM min MiB | sclk mean MHz (busy) | power W (busy) | xtx step within limit |', '|---|---|---|---|---|---|']
for k, s in steps.items():
    x = k.startswith(('xtx', 'replay_speed_xtx', 'replay_eval_xtx', 'replay_diag_xtx'))
    m = lambda v: f'{statistics.mean(v):.0f}' if v else '-'
    md.append(f'| {k} | {max(s["vram"])} | {min(s["vram"])} | {m(s["sclk"])} | {m(s["pw"])} | {("YES" if max(s["vram"]) <= LIMIT else "NO") if x else ""} |')
xs = [max(s['vram']) for k, s in steps.items() if k.startswith(('xtx', 'replay_speed_xtx', 'replay_eval_xtx', 'replay_diag_xtx'))]
md += ['', f'xtx peak over all xtx steps: {max(xs) if xs else "n/a"} MiB (limit {LIMIT}). /health after replays: {rf("xtx_health.json").strip()[:500] or "n/a"}', '']
soak = re.findall(r'soak: .*', rf('serve_test_full_mtp3.log'))
md += ['Soak (300 varied requests, full model, MTP3): ' + (soak[0] if soak else 'n/a'), '']
for t in ('serve_test_full_mtp3.log', 'serve_test_full_mtp0.log'):
    txt = rf(t)
    md.append(f'{t}: {txt.count(chr(10) + "PASS") + txt.startswith("PASS")} PASS, {txt.count("FAIL")} FAIL; ' + '; '.join(l for l in txt.splitlines() if l.startswith('FAIL'))[:600])
md.append('')

md += ['Greedy MTP3 vs no-MTP (xtx generate, 20 prompts x 256 tokens): ' + (rf('parity.txt').strip() or 'n/a'), '']
# ---------------------------------------------------------------- depth
R = re.compile(r'RESULT (?:(\S+) )?depth (\d+): PP (\d+) tok/s \(min (\d+) max (\d+)\), TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)(?:, acceptance ([\d.]+)% \(min ([\d.]+) max ([\d.]+)\))?')
D = {}
for f, lab in [('xtx_depth_mtp3.txt', 'xtx MTP3'), ('xtx_depth_plain.txt', 'xtx no-MTP'), ('llama_depth_mtp3.txt', 'llama.cpp MTP3')]:
    for m in R.finditer(rf(f)): D.setdefault(int(m[2]), {})[lab] = m
md += ['## PP / TG vs depth (real text, identical ids, chunk 2048, gen 128, 5 reps + 1 warmup: median [min-max])', '',
       '| depth | engine | PP tok/s | TG tok/s | acceptance | PP ratio xtx/llama | TG ratio xtx/llama [worst-best] |', '|---|---|---|---|---|---|---|']
for d in sorted(D):
    ll = D[d].get('llama.cpp MTP3')
    for lab, m in D[d].items():
        acc = f'{m[9]}% [{m[10]}-{m[11]}]' if m[9] else '-'
        pr = tr = ''
        if ll is not None and lab == 'xtx MTP3':
            pr = f'{int(m[3]) / int(ll[3]):.2f}'
            tr = f'{float(m[6]) / float(ll[6]):.2f} [{float(m[7]) / float(ll[8]):.2f}-{float(m[8]) / float(ll[7]):.2f}]'
        md.append(f'| {d} | {lab} | {m[3]} [{m[4]}-{m[5]}] | {m[6]} [{m[7]}-{m[8]}] | {acc} | {pr} | {tr} |')
md.append('')

# ---------------------------------------------------------------- replay
rate = lambda v: f'{100 * v[0]:.0f}% ({v[1]})' if isinstance(v, list) and v and v[0] is not None else '-'
md += ['## Agent replay (aggregates only)', '', '| engine | run | TG tok/s | PP tok/s | draft acc | errors | made_call | valid_name | valid_json | schema_ok | name_match | args_exact | text_ok |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
agg = {}
for eng in ('xtx', 'llama'):
    for r in range(1, 10):
        s = last_json(rf(f'replay_speed_{eng}_{r}.txt')); e = last_json(rf(f'replay_eval_{eng}_{r}.txt'))
        if not s and not e: continue
        s = s or {}; e = e or {}
        a = agg.setdefault(eng, {'tg': [], 'pp': []})
        if s.get('tg_tps'): a['tg'].append(s['tg_tps'])
        if s.get('pp_tps'): a['pp'].append(s['pp_tps'])
        md.append(f'| {eng} | {r} | {f1(s.get("tg_tps"))} | {f1(s.get("pp_tps"))} | {f1(100 * s["draft_acc"]) if s.get("draft_acc") else "-"} | {s.get("errors", "-")}/{e.get("errors", "-")} | '
                  + ' | '.join(rate(e.get(k)) for k in ('made_call', 'valid_name', 'valid_json', 'schema_ok', 'name_match', 'args_exact', 'text_ok')) + ' |')
md.append('')
if 'xtx' in agg and 'llama' in agg and agg['llama']['tg'] and agg['xtx']['tg']:
    x, l = agg['xtx'], agg['llama']
    md.append(f'Replay TG xtx {spread(x["tg"])} vs llama {spread(l["tg"])}: ratio {med(x["tg"]) / med(l["tg"]):.2f} [{min(x["tg"]) / max(l["tg"]):.2f}-{max(x["tg"]) / min(l["tg"]):.2f}]; '
              f'PP xtx {spread(x["pp"])} vs llama {spread(l["pp"])}: ratio {med(x["pp"]) / med(l["pp"]):.2f}')
    md.append('')

# ---------------------------------------------------------------- diag + grammar identity
dx = (json.loads(rf('replay_diag_xtx.json') or '{}').get('counts') or {})
dl = (json.loads(rf('replay_diag_llama.json') or '{}').get('counts') or {})
md += ['## replay_diag failure categories (counts; identical requests)', '', '| category | xtx | llama.cpp | delta |', '|---|---|---|---|']
for k in sorted(set(dx) | set(dl)):
    a, b = dx.get(k, 0), dl.get(k, 0)
    md.append(f'| {k} | {a} | {b} | {a - b:+d} |')
md += ['', '## Tool-call GBNF identity on the replay tools (xtx vs reference libllama-common)', '', '```'] + rf('grammar_replay.txt').splitlines()[-4:] + ['```', '']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
