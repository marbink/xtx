#!/usr/bin/env python3
"""Host-RAM prompt cache + anchors of xtx serve (Qwen4; docs/QWEN4.md section 17): a synthetic multi-turn agent workload
(synthetic text only). Several conversations share a long system + tools head and are interleaved (A1 B1 C1 A2 B2 ...), so
a return to a conversation finds the device on another one: its prefix comes back from host RAM (host hit), from a head
anchor, or is prefilled again (miss). Greedy outputs are saved (--save F) or compared (--compare F) with a reference run,
e.g. a server with --cache-ram 0 --snapshots 0 --anchors off (every request prefilled cold): restored outputs must equal
cold ones. Prints per request the prompt / cached / prefilled tokens and the prompt time (TTFT), and the cache counters.
Usage: python3 tools/q8b_cache_check.py URL [--convs 3] [--turns 4] [--words 900] [--save F | --compare F] [--json OUT]"""
import json, sys, time, urllib.request

U = sys.argv[1]; A = sys.argv
def arg(k, d): return type(d)(A[A.index(k) + 1]) if k in A else d
NC, NT, NW = arg('--convs', 3), arg('--turns', 4), arg('--words', 900)
def post(p, b):
    r = urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600)
    return json.loads(r.read())
def health(): return json.loads(urllib.request.urlopen(U + '/health', timeout=60).read())['xtx']

W = ('river stone cloud lantern harbor meadow copper violet orbit canyon ember glacier quartz falcon willow prism '
     'thunder saffron beacon marble cedar tundra opal comet').split()
def text(seed, n):
    x = seed * 2654435761 % 4294967296
    out = []
    for _ in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out.append(W[x % len(W)])
    return ' '.join(out)
TOOLS = [{'type': 'function', 'function': {'name': f'tool_{i}', 'description': text(100 + i, 40), 'parameters': {'type': 'object',
          'properties': {'path': {'type': 'string', 'description': text(200 + i, 12)}, 'n': {'type': 'integer'}}, 'required': ['path']}}}
         for i in range(6)]
SYSTEM = 'You are a careful agent. ' + text(1, NW)
convs = [[{'role': 'system', 'content': SYSTEM}] for _ in range(NC)]
outs, rows = {}, []
h0 = health().get('prompt_cache', {})
for t in range(NT):
    for c in range(NC):
        convs[c].append({'role': 'user', 'content': f'Task {c}.{t}: ' + text(1000 * c + t, NW // 3)})
        b = {'model': 'x', 'messages': convs[c], 'tools': TOOLS, 'temperature': 0, 'max_tokens': 24,
             'chat_template_kwargs': {'enable_thinking': False}}
        t0 = time.time()
        r = post('/v1/chat/completions', b)
        wall = time.time() - t0
        m = r['choices'][0]['message']
        tm = r.get('timings', {})
        outs[f'{c}.{t}'] = {'content': m.get('content'), 'calls': [(x['function']['name'], x['function']['arguments']) for x in m.get('tool_calls') or []]}
        rows.append({'req': f'{c}.{t}', 'prompt': tm.get('prompt_n', 0) + tm.get('cache_n', 0), 'cached': tm.get('cache_n'), 'prefilled': tm.get('prompt_n'),
                     'ttft_ms': round(tm.get('prompt_ms', 0), 1), 'wall_s': round(wall, 2)})
        print(f"req {c}.{t}: prompt {rows[-1]['prompt']} tokens, cached {tm.get('cache_n')}, prefilled {tm.get('prompt_n')}, TTFT {tm.get('prompt_ms', 0):.1f} ms", flush=True)
        # the assistant turn goes back into the conversation as plain text (keeps the prefix chain growing)
        convs[c].append({'role': 'assistant', 'content': (m.get('content') or '') or 'ok'})
hx = health()
pc = hx.get('prompt_cache', {})
print('cache:', json.dumps({k: pc.get(k) for k in ('hits', 'host_saves', 'host_restores', 'host_entries', 'host_mb', 'host_budget_mb', 'anchors_taken',
      'reuse_rate', 'host_save_ms', 'host_restore_ms', 'snapshot_mb', 'snapshots')}), flush=True)
print(f"host RAM: host_cache_mb {hx.get('host_cache_mb')}, RssAnon {hx.get('rss_anon_mb')} MB (growth since load {hx.get('rss_anon_growth_mb')} MB), "
      f"VRAM now {hx.get('vram_now_mb')} MB, errors {hx.get('errors')}", flush=True)
ok = hx.get('errors', 0) == 0
if '--json' in A: json.dump({'rows': rows, 'cache': pc, 'health': {k: hx.get(k) for k in ('rss_anon_mb', 'rss_anon_growth_mb', 'host_cache_mb', 'vram_now_mb')}},
                            open(A[A.index('--json') + 1], 'w'))
if '--save' in A: json.dump(outs, open(A[A.index('--save') + 1], 'w'))
if '--compare' in A:
    ref = json.load(open(A[A.index('--compare') + 1]))
    diff = [k for k in ref if json.loads(json.dumps(outs.get(k))) != ref[k]]
    print(('PASS' if not diff else 'FAIL') + f' greedy outputs identical to the cold reference ({len(ref)} requests)' + (f'  differing: {diff}' if diff else ''))
    ok &= not diff
if '--expect-host-hits' in A:
    hh = (pc.get('hits') or {}).get('host', 0)
    print(('PASS' if hh > 0 else 'FAIL') + f' host-RAM hits {hh}')
    ok &= hh > 0
print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
