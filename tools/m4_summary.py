"""Summarise the M4 full-GPU window (out/m4_full) into summary.md + vram_<step>.txt.
Inputs (all written by tools/m4_full_gpu.sh): telemetry.tsv, *_depth*.txt (RESULT lines), replay_*.txt (stdout of
external replay_speed.py / replay_eval.py: aggregate JSON only), parity.txt, *_server.log (prompt token counts only).
usage: python3 tools/m4_summary.py out/m4_full"""
import glob, json, os, re, statistics, sys

O = sys.argv[1]
md = ['# M4 full-GPU window: xtx vs llama.cpp (reference build, MTP3)', '']


def rf(name):
    p = os.path.join(O, name)
    return open(p, errors='replace').read() if os.path.exists(p) else ''


# ---------------------------------------------------------------- telemetry per step
steps = {}
for line in rf('telemetry.tsv').splitlines():
    f = line.split('\t')
    if len(f) < 7:
        continue
    try:
        st = steps.setdefault(f[1], {'vram': [], 'sclk': [], 'pw': [], 'temp': []})
        st['vram'].append(int(f[2])); st['temp'].append(int(f[5]))
        if int(f[6] or 0) > 50:          # clocks/power only while the GPU is busy
            st['sclk'].append(int(f[3])); st['pw'].append(int(f[4]))
    except ValueError:
        pass
md += ['## VRAM and clocks per step (sysfs sampler, 0.5 s; whole device incl. any other process)', '',
       '| step | VRAM peak MiB | VRAM min MiB | sclk mean MHz (busy) | power mean W (busy) | temp max C |', '|---|---|---|---|---|---|']
for k, s in steps.items():
    m = lambda v, f=statistics.mean: f'{f(v):.0f}' if v else '-'
    md.append(f'| {k} | {max(s["vram"])} | {min(s["vram"])} | {m(s["sclk"])} | {m(s["pw"])} | {max(s["temp"])} |')
    open(os.path.join(O, f'vram_{k}.txt'), 'w').write(f'step {k}: VRAM peak {max(s["vram"])} MiB, min {min(s["vram"])} MiB, samples {len(s["vram"])}\n')
xv = re.findall(r'VRAM after load: device used (\d+) MB, xtx (\d+) MB', rf('xtx_server.log'))
hv = rf('xtx_health.json')
md += ['', f'xtx serve hipMemGetInfo: {xv[0][1] + " MB xtx after load (device " + xv[0][0] + " MB)" if xv else "n/a"}; /health after replay: {hv.strip()[:400] or "n/a"}', '']

# ---------------------------------------------------------------- depth
R = re.compile(r'RESULT (?:(\S+) )?depth (\d+): PP (\d+) tok/s \(min (\d+) max (\d+)\), TG ([\d.]+) tok/s \(min ([\d.]+) max ([\d.]+)\)(?:, acceptance ([\d.]+)% \(min ([\d.]+) max ([\d.]+)\))?')
rows = {}
for f, lab in [('xtx_depth_mtp3.txt', 'xtx MTP3'), ('xtx_depth_plain.txt', 'xtx no-MTP'), ('xtx_depth_mtp3_dv32k.txt', 'xtx MTP3 draft-vocab 32k'),
               ('llama_depth_mtp3.txt', 'llama.cpp MTP3')]:
    for m in R.finditer(rf(f)):
        rows.setdefault(int(m[2]), []).append((lab, m))
md += ['## PP / TG vs depth (real text from the CORPUS files, identical token ids, chunk 2048, gen 128, 5 reps + 1 warmup: median [min-max])', '',
       '| depth | engine | PP tok/s | TG tok/s | draft acceptance |', '|---|---|---|---|---|']
for d in sorted(rows):
    for lab, m in rows[d]:
        acc = f'{m[9]}% [{m[10]}-{m[11]}]' if m[9] else '-'
        md.append(f'| {d} | {lab} | {m[3]} [{m[4]}-{m[5]}] | {m[6]} [{m[7]}-{m[8]}] | {acc} |')
md.append('')

# ---------------------------------------------------------------- replay
def last_json(txt):
    i = txt.rfind('\n{')
    for start in ([i + 1] if i >= 0 else []) + [txt.find('{')]:
        try:
            return json.loads(txt[start:])
        except Exception:
            continue
    for line in reversed(txt.splitlines()):
        try:
            return json.loads(line)
        except Exception:
            pass
    return None


md += ['## Agent replay (external replay_speed.py / replay_eval.py, aggregates only)', '',
       '| engine | run | TG tok/s | PP tok/s | draft acc | wall s | errors | made_call | schema_ok | name_match | args_exact | text_ok |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
fmt = lambda v: f'{v:.1f}' if isinstance(v, (int, float)) else '-'
rate = lambda v: f'{100 * v[0]:.0f}% ({v[1]})' if isinstance(v, list) and v and v[0] is not None else '-'
for eng in ['xtx', 'llama']:
    for run in (1, 2):
        s = last_json(rf(f'replay_speed_{eng}_{run}.txt')) or {}
        e = last_json(rf(f'replay_eval_{eng}_{run}.txt')) or {}
        md.append(f'| {eng} | {run} | {fmt(s.get("tg_tps"))} | {fmt(s.get("pp_tps"))} | {fmt(100 * s["draft_acc"]) if s.get("draft_acc") else "-"} | '
                  f'{fmt(s.get("wall_s"))} | {s.get("errors", "-")}/{e.get("errors", "-")} | {rate(e.get("made_call"))} | {rate(e.get("schema_ok"))} | '
                  f'{rate(e.get("name_match"))} | {rate(e.get("args_exact"))} | {rate(e.get("text_ok"))} |')
md.append('')
# prompt tokens per turn (aggregates from server logs only)
def dist(v):
    return f'n={len(v)} min {min(v)} median {statistics.median(v):.0f} max {max(v)}' if v else 'n/a'
xp = [int(x) for x in re.findall(r'request: prompt (\d+) tokens', rf('xtx_server.log'))]
lp = [int(x) for x in re.findall(r'stop processing: n_tokens = (\d+)', rf('llama_server.log'))]
md += [f'Prompt tokens per request (server logs): xtx {dist(xp)}; llama.cpp sequence length at stop (prompt + generated) {dist(lp)}', '']

# ---------------------------------------------------------------- parity
par = rf('parity.txt')
md += ['## Greedy parity (22 prompts x 256 tokens; token ids only)', '', '```'] + par.splitlines() + ['```', '']
md += ['Full per-prompt details: parity.txt. Step log: steps.log.']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
