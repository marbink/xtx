"""Summarise the M6 full-GPU window (out/m6_full) into summary.md.
Inputs (tools/m6_full_gpu.sh): telemetry.tsv, kvq_*.txt (xtx kv-eval), parity_*.txt, xtx_depth_*.txt / llama_*_depth_mtp3.txt
(RESULT lines), xtx_forced_f16.txt + llama_f16_depth_mtp3.txt (per-rep acceptance), replay_*.txt (aggregate JSON of
external replay_speed.py / replay_eval.py), replay_diag_*.json, probe_*.json (tools/kv_probe.py), serve test logs,
*_health*.json, prof_kernels.txt.     usage: python3 tools/m6_summary.py out/m6_full"""
import json, os, re, statistics, subprocess, sys

O = sys.argv[1]
LIMIT = 20480
CFG = ['xtx_f16', 'xtx_q8', 'llama_f16', 'llama_q8']
md = ['# M6 full-GPU window: xtx (f16 / q8_0 KV) vs llama.cpp reference build (f16 / q8_0 KV), MTP3, ctx 131072, ub 2048', '']
def rf(n):
    p = os.path.join(O, n)
    return open(p, errors='replace').read() if os.path.exists(p) else ''
def last_json(txt):
    for cand in [txt] + list(reversed(txt.splitlines())):
        try:
            v = json.loads(cand)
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
def is_xtx(step): return step.startswith(('xtx', 'replay_speed_xtx', 'replay_eval_xtx', 'replay_diag_xtx', 'probe_xtx', 'kvq', 'gen_', 'prof'))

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
    m = lambda v: f'{statistics.mean(v):.0f}' if v else '-'
    md.append(f'| {k} | {max(s["vram"])} | {min(s["vram"])} | {m(s["sclk"])} | {m(s["pw"])} | {("YES" if max(s["vram"]) <= LIMIT else "NO") if is_xtx(k) else ""} |')
xs = [max(s['vram']) for k, s in steps.items() if is_xtx(k)]
md += ['', f'xtx peak over all xtx steps: {max(xs) if xs else "n/a"} MiB (limit {LIMIT}).', '']
# hipMemGetInfo: depth-bench (xtx share), servers (/health)
md += ['### VRAM by KV type (hipMemGetInfo)', '', '| source | f16 KV | q8_0 KV | saved |', '|---|---|---|---|']
def vline(txt):
    m = re.search(r'peak during bench (\d+) MB .*?xtx share ~(\d+) MB', txt)
    return (int(m[1]), int(m[2])) if m else None
for tag in ('mtp3', 'plain'):
    a, b = vline(rf(f'xtx_depth_{tag}_f16.txt')), vline(rf(f'xtx_depth_{tag}_q8.txt'))
    if a and b: md.append(f'| depth-bench {tag} (xtx share of the device, peak) | {a[1]} MB | {b[1]} MB | {a[1] - b[1]} MB |')
def hj(n):
    try: return json.loads(rf(n))['xtx']
    except Exception: return {}
a, b = hj('xtx_f16_health.json'), hj('xtx_q8_health.json')
for k in ('xtx_vram_after_load_mb', 'xtx_vram_peak_mb'):
    if a.get(k) and b.get(k): md.append(f'| xtx serve {k} | {a[k]} MB | {b[k]} MB | {a[k] - b[k]} MB |')
for c in ('llama_f16', 'llama_q8'):
    kvi = rf(f'{c}_kvinfo.txt').strip()
    if kvi: md.append(f'| {c} server log | {kvi.splitlines()[0][:120]} | | |')
md.append('')

# ---------------------------------------------------------------- KV quality (xtx kv-eval) + identity
md += ['## KV q8_0 quality and decode-path tolerance (xtx kv-eval, full logits; reference = xtx f16 KV, M6 decode path)', '',
       'Per prompt: logits at the prompt end + 31 teacher-forced steps (the reference greedy tokens as input); KL(ref||test) of the '
       'softmax, relL2 of the logits, top-1 agreement; greedy: 32 tokens from the prompt end.', '', '```']
for f, lab in (('kvq_q8.txt', 'q8_0 K+V, Hadamard rotation (llama.cpp default)'), ('kvq_q8_norot.txt', 'q8_0 K+V, no rotation'),
               ('kvq_k8_vf16.txt', 'q8_0 K, f16 V, rotation'), ('kvq_fdq_f16.txt', 'f16, M5 decode attention (dot2) vs M6 (WMMA)')):
    t = rf(f)
    md.append(f'{lab}:')
    md += ['  ' + l for l in t.splitlines() if l.startswith('SUMMARY')] or ['  n/a']
    md += ['    ' + l for l in t.splitlines() if re.match(r'.*(L\d_\d+k|p6_long)', l) and 'relL2' in l]
md += ['```', '']
for kv in ('f16', 'q8_0'):
    md.append(f'Greedy MTP3 vs no-MTP (xtx generate, {kv} KV, prompt set x 256 tokens): ' + (rf(f'parity_{kv}.txt').strip() or 'n/a'))
md.append('')

# ---------------------------------------------------------------- depth
R = re.compile(r'RESULT (?:(\S+) )?depth (\d+): PP (\d+) tok/s \(min (\d+) max (\d+)\), TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)(?:, acceptance ([\d.]+)% \(min ([\d.]+) max ([\d.]+)\))?')
D = {}
for f, lab in [('xtx_depth_mtp3_f16.txt', 'xtx f16 MTP3'), ('xtx_depth_mtp3_q8.txt', 'xtx q8 MTP3'), ('xtx_depth_plain_f16.txt', 'xtx f16 no-MTP'),
               ('xtx_depth_plain_q8.txt', 'xtx q8 no-MTP'), ('llama_f16_depth_mtp3.txt', 'llama f16 MTP3'), ('llama_q8_depth_mtp3.txt', 'llama q8 MTP3')]:
    for m in R.finditer(rf(f)): D.setdefault(int(m[2]), {})[lab] = m
md += ['## PP / TG vs depth (real text, identical ids, chunk 2048, gen 128, 5 reps + 1 warmup: median [min-max])', '',
       'Ratios: xtx vs llama.cpp with the same KV type; worst-best from the per-engine min/max.', '',
       '| depth | engine | PP tok/s | TG tok/s | acceptance | PP ratio | TG ratio [worst-best] |', '|---|---|---|---|---|---|---|']
for d in sorted(D):
    for lab, m in D[d].items():
        acc = f'{m[9]}% [{m[10]}-{m[11]}]' if m[9] else '-'
        pr = tr = ''
        ref = D[d].get('llama ' + lab.split()[1] + ' MTP3') if lab.startswith('xtx') and 'no-MTP' not in lab else None
        if ref is not None:
            pr = f'{int(m[3]) / int(ref[3]):.2f}'
            tr = f'{float(m[6]) / float(ref[6]):.2f} [{float(m[7]) / float(ref[8]):.2f}-{float(m[8]) / float(ref[7]):.2f}]'
        md.append(f'| {d} | {lab} | {m[3]} [{m[4]}-{m[5]}] | {m[6]} [{m[7]}-{m[8]}] | {acc} | {pr} | {tr} |')
md.append('')

# ---------------------------------------------------------------- forced-text acceptance
RR = re.compile(r'd=(\d+) rep (\d+)(?: \(warmup\))?: .*?(?:forced-text )?draft acceptance ([\d.]+)%')
fx = {(int(a), int(b)): float(c) for a, b, c in RR.findall(rf('xtx_forced_f16.txt'))}
lx = {(int(a), int(b)): float(c) for a, b, c in RR.findall(rf('llama_f16_depth_mtp3.txt'))}
xx = {(int(a), int(b)): float(c) for a, b, c in RR.findall(rf('xtx_depth_mtp3_f16.txt'))}
if fx:
    md += ['## MTP draft acceptance on the SAME text (llama.cpp f16 greedy output forced into xtx)', '',
           'xtx forced = xtx MTP drafts scored against llama.cpp\'s own generated tokens (identical text per rep); llama = its own '
           'acceptance on that text; xtx own = xtx on its own greedy text (different text).', '',
           '| depth | rep | xtx forced % | llama % | xtx own % |', '|---|---|---|---|---|']
    for (d, r) in sorted(fx):
        if r == 0: continue
        md.append(f'| {d} | {r} | {fx[(d, r)]:.1f} | {lx.get((d, r), float("nan")):.1f} | {xx.get((d, r), float("nan")):.1f} |')
    for d in sorted({d for d, _ in fx}):
        a = [fx[k] for k in fx if k[0] == d and k[1] > 0]; b = [lx[k] for k in lx if k[0] == d and k[1] > 0]
        if a and b: md.append(f'| {d} | median | {med(a):.1f} | {med(b):.1f} | {med([xx[k] for k in xx if k[0] == d and k[1] > 0] or [0]):.1f} |')
    md.append('')

# ---------------------------------------------------------------- replay
rate = lambda v: f'{100 * v[0]:.0f}% ({v[1]})' if isinstance(v, list) and v and v[0] is not None else '-'
md += ['## Agent replay (aggregates only)', '', '| config | run | TG tok/s | PP tok/s | draft acc | errors | made_call | valid_name | valid_json | schema_ok | name_match | args_exact | text_ok |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
agg = {}
for c in CFG:
    for r in range(1, 10):
        s = last_json(rf(f'replay_speed_{c}_{r}.txt')); e = last_json(rf(f'replay_eval_{c}_{r}.txt'))
        if not s and not e: continue
        s = s or {}; e = e or {}
        a = agg.setdefault(c, {'tg': [], 'pp': []})
        if s.get('tg_tps'): a['tg'].append(s['tg_tps'])
        if s.get('pp_tps'): a['pp'].append(s['pp_tps'])
        md.append(f'| {c} | {r} | {f1(s.get("tg_tps"))} | {f1(s.get("pp_tps"))} | {f1(100 * s["draft_acc"]) if s.get("draft_acc") else "-"} | {s.get("errors", "-")}/{e.get("errors", "-")} | '
                  + ' | '.join(rate(e.get(k)) for k in ('made_call', 'valid_name', 'valid_json', 'schema_ok', 'name_match', 'args_exact', 'text_ok')) + ' |')
md.append('')
for x, l in (('xtx_f16', 'llama_f16'), ('xtx_q8', 'llama_q8'), ('xtx_q8', 'xtx_f16'), ('llama_q8', 'llama_f16')):
    if x in agg and l in agg and agg[x]['tg'] and agg[l]['tg']:
        A, B = agg[x], agg[l]
        md.append(f'- replay TG {x} {spread(A["tg"])} vs {l} {spread(B["tg"])}: ratio {med(A["tg"]) / med(B["tg"]):.2f} '
                  f'[{min(A["tg"]) / max(B["tg"]):.2f}-{max(A["tg"]) / min(B["tg"]):.2f}]; PP {spread(A["pp"])} vs {spread(B["pp"])}: '
                  f'ratio {med(A["pp"]) / med(B["pp"]):.2f}')
md.append('')

# ---------------------------------------------------------------- diag
DG = {c: (json.loads(rf(f'replay_diag_{c}.json') or '{}').get('counts') or {}) for c in CFG}
md += ['## replay_diag categories (counts; identical requests)', '', '| category | ' + ' | '.join(CFG) + ' |', '|---|' + '---|' * len(CFG)]
for k in sorted(set().union(*[set(v) for v in DG.values()])):
    md.append(f'| {k} | ' + ' | '.join(str(DG[c].get(k, 0)) for c in CFG) + ' |')
md.append('')

# ---------------------------------------------------------------- server-side probe (first-token distributions, greedy)
pf = {c: os.path.join(O, f'probe_{c}.json') for c in CFG if os.path.exists(os.path.join(O, f'probe_{c}.json'))}
pairs = [('xtx_f16', 'xtx_q8'), ('llama_f16', 'llama_q8'), ('llama_f16', 'xtx_f16'), ('llama_q8', 'xtx_q8')]
lines = []
for a, b in pairs:
    if a in pf and b in pf:
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'kv_probe.py'), 'cmp', pf[a], pf[b]], capture_output=True, text=True)
        lines += r.stdout.strip().splitlines()
if lines:
    md += ['## Server probe (/completion n_probs 20, greedy 32 tokens, same prompt set; KL over the reference top-20 only)', '', '```'] + lines + ['```', '']

# ---------------------------------------------------------------- server tests, profile
for t in ('serve_test_f16_mtp3.log', 'serve_test_f16_mtp0.log', 'serve_test_q8_mtp3.log', 'serve_test_q8_mtp0.log'):
    txt = rf(t)
    if not txt: continue
    soak = re.findall(r'soak: .*', txt)
    md.append(f'- {t}: {len(re.findall(r"^PASS", txt, re.M))} PASS, {len(re.findall(r"^FAIL", txt, re.M))} FAIL'
              + ('; ' + '; '.join(l for l in txt.splitlines() if l.startswith('FAIL'))[:400] if 'FAIL' in txt else '') + (f'; {soak[0]}' if soak else ''))
pk = rf('prof_kernels.txt')
if 'TOTAL' in pk:
    md += ['', '## Decode kernel profile (rocprofv3, MTP3, ctx 8192, as M5)', '', '```'] + pk[pk.index('TOTAL'):].splitlines()[:16] + ['```']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
