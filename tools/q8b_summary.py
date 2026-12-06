#!/usr/bin/env python3
"""Summary of a tools/q8b_window.sh window: appends the Q8b sections (identity, sampling, serve checks, host cache,
soak, replay vs the Q8 baseline, VRAM) to O/summary.md (written first by tools/q8_summary.py: identity, replay tables, VRAM peaks per step).
Usage: python3 tools/q8b_summary.py O [BASE [BASE_B]]   (BASE: the Q8 window directory with its summary.md; BASE_B: a previous
q8b window, compared too)"""
import json, os, re, sys

O = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ''
BASE_B = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] and os.path.abspath(sys.argv[3]) != os.path.abspath(O) else ''
def rf(n):
    p = os.path.join(O, n)
    return open(p, errors='replace').read() if os.path.exists(p) else ''
def js(n):
    try: return json.load(open(os.path.join(O, n)))
    except Exception: return None
def grep(txt, pat): return [l for l in txt.splitlines() if re.search(pat, l)]

md = ['', '# Q8b: sampled serving + host-RAM prompt cache (tools/q8b_window.sh)', '']
st = rf('steps.log').splitlines()
if st: md += [st[0].split('] ', 1)[-1], '']
bad = [l.split('] ', 1)[-1] for l in st if re.search(r'rc=[1-9]|TIMEOUT|NOT healthy|skip |FAILED', l)]
if bad: md += ['**Failed / skipped steps:** ' + '; '.join(bad), '']

md += ['## Greedy identity (engine: see the identity section above; serve:)', '']
for n in ('serve_mtp2.txt', 'serve_mtp0cold.txt', 'grammar_vs_before.txt'):
    for l in grep(rf(n), r'identical'): md.append(f'- {n.split(".")[0]}: {l}')
md.append('')

md += ['## Sampling (xtx q4-sample-test, full model, MTP 2)', '']
for n in ('sample_a', 'sample_b'):
    t = rf(n + '.txt')
    for l in grep(t, r'^q4-sample-test: prompt|^\(|^different|^q4-sample-test: (PASS|FAIL)'): md.append(f'    {n}: {l}')
md.append('')
md += ['## Serve checks (tools/q8b_serve_check.py)', '']
for n in ('serve_old', 'serve_mtp2', 'serve_mtp0cold'):
    t = rf(n + '.txt')
    if not t: continue
    fails = grep(t, r'^FAIL')
    md.append(f'- {n}: {len(grep(t, r"^PASS"))} PASS, {len(fails)} FAIL' + (f' ({"; ".join(f[:150] for f in fails)})' if fails else '')
              + ('' if n != 'serve_old' or 'FAIL sampled' not in rf(n + '.txt') else ' (previous build without sampling: its sampled checks are expected to fail)'))
    for l in grep(t, r'^INFO'): md.append(f'    {l}')
md.append('')

md += ['## Host-RAM prompt cache + anchors (tools/q8b_cache_check.py, interleaved multi-turn conversations)', '']
for n, lab in (('cache_mtp2', 'MTP2, --cache-ram 1024, anchors on'), ('cache_cold', 'MTP0, no prompt cache (cold reference)')):
    s = js(n + '_stats.json')
    t = rf(n + '.txt')
    if not s: continue
    rows = s['rows']
    md += [f'### {lab}', '', '| request | prompt tokens | cached | prefilled | TTFT ms |', '|---|---|---|---|---|']
    md += [f"| {r['req']} | {r['prompt']} | {r['cached']} | {r['prefilled']} | {r['ttft_ms']} |" for r in rows]
    tot = sum(r['ttft_ms'] for r in rows)
    md += ['', f'- total TTFT {tot / 1e3:.2f} s over {len(rows)} requests; ' + '; '.join(grep(t, r'^cache:|^host RAM|^PASS|^FAIL')), '']

md += ['## Soak (tools/q7_serve_test.sh full)', '']
for l in grep(rf('soak.txt'), r'soak|VRAM flat|host RAM|ALL PASS|FAIL|identical|VRAM after load|q4: 40'): md.append('    ' + l)
md.append('')

md += ['## Replay (default greedy settings, Q8 flags incl. --cache-ram 1024) vs the Q8 window', '']
cur = rf('summary.md')
def xrows(txt):
    out = []
    sec = txt.split('## Agent replay', 1)
    if len(sec) < 2: return out
    for l in sec[1].splitlines():
        if l.startswith('| X |') or re.match(r'\| (made_call|schema_ok|name_match|args_exact|text_ok)', l): out.append(l)
        if l.startswith('## ') and out: break
    return out
if BASE and os.path.exists(os.path.join(BASE, 'summary.md')):
    b = open(os.path.join(BASE, 'summary.md')).read()
    md += [f'Q8 baseline ({BASE}):', ''] + ['    ' + l for l in xrows(b)] + ['']
if BASE_B and os.path.exists(os.path.join(BASE_B, 'summary.md')):
    md += [f'Previous q8b window ({BASE_B}):', ''] + ['    ' + l for l in xrows(open(os.path.join(BASE_B, 'summary.md')).read())] + ['']
md += ['This window:', ''] + ['    ' + l for l in xrows(cur)] + ['']
h = js('health_X_replay_end.json')
if h:
    x = h.get('xtx', {})
    pc = x.get('prompt_cache', {})
    md.append(f"- xtx serve after the replay: VRAM now {x.get('vram_now_mb')} MB, peak {x.get('vram_peak_mb')} MB; RssAnon growth {x.get('rss_anon_growth_mb')} MB, "
              f"host cache {x.get('host_cache_mb')} MB; prompt cache hits {pc.get('hits')}, host saves {pc.get('host_saves')} / restores {pc.get('host_restores')}, "
              f"save {pc.get('host_save_ms')} ms / restore {pc.get('host_restore_ms')} ms total, reuse rate {pc.get('reuse_rate')}, errors {x.get('errors')}")
# equal-work view (docs/QWEN4.md section 19): replay PP = sum prompt_n / sum prompt_ms over the requests, so a cache that
# prefills fewer (shallow, fast) tokens lowers PP while the prompt time drops. Per request (same request set in both
# windows): prefilled tokens (server log), prompt time = prefilled / PP, wall per run (steps.log)
def logstats(path):
    if not os.path.exists(path): path = path.replace('serve_X_replay.log', 'serve_replay.log')
    if not os.path.exists(path): return None
    n = pf = 0; ms = []; sv = []
    for l in open(path, errors='replace'):
        m = re.match(r'request: prompt (\d+) tokens \(reused (\d+)\)', l)
        if m:
            n += 1; pf += int(m.group(1)) - int(m.group(2))
            t = re.search(r'; prompt ([\d.]+) ms \(prepare ([\d.]+): host save ([\d.]+)', l)
            if t: ms.append(float(t.group(1))); sv.append(float(t.group(3)))
    return (n, pf, ms, sv) if n else None
def pp_med(txt):
    for l in xrows(txt):
        if l.startswith('| X |'):
            m = re.match(r'\| X \| \d+ \| [^|]+\| [^|]+\| ([\d.]+)', l)
            if m: return float(m.group(1))
def walls(d): return [int(x) for x in re.findall(r'end rs_X_\d+ rc=0 in (\d+) s', open(os.path.join(d, 'steps.log')).read())] if os.path.exists(os.path.join(d, 'steps.log')) else []
for tag, d, logn, txt in (('Q8 baseline', BASE, 'serve_X_replay.log', open(os.path.join(BASE, 'summary.md')).read() if BASE and os.path.exists(os.path.join(BASE, 'summary.md')) else ''),
                          ('previous q8b window', BASE_B, 'serve_replay.log', open(os.path.join(BASE_B, 'summary.md')).read() if BASE_B else ''),
                          ('this window', O, 'serve_replay.log', cur)):
    st_ = logstats(os.path.join(d, logn)) if d else None
    pp = pp_med(txt)
    if not st_ or not pp: continue
    n, pf, ms, sv = st_
    extra = f"; server prompt time {sum(ms) / len(ms):.0f} ms per request, host saves {len([x for x in sv if x > 0])} totalling {sum(sv):.0f} ms" if ms else ''
    md.append(f"- equal work, {tag}: {n} requests, {pf / n:.0f} prefilled tokens per request, prompt time {pf / n / pp * 1e3:.0f} ms per request "
              f"(= prefilled / PP {pp:.0f}); replay_speed wall per run {walls(d)} s{extra}")
md += ['', '(VRAM peaks per step: see the section above.)']
with open(os.path.join(O, 'summary.md'), 'a') as f: f.write('\n'.join(md) + '\n')
print('\n'.join(md))
