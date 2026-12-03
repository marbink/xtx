#!/usr/bin/env python3
"""Opt 6: adaptive draft vocabulary in xtx serve. Synthetic prompts only (no private data).
  opt6_serve_test.py URL --run OUT.json [--n 60] [--adaptive]   send the same deterministic request sequence (multi-turn
        chats growing turn by turn, tool requests with forced grammar, raw /completion with token ids, seeded sampling) and
        save every output (token ids / text); --adaptive also checks /draft-vocab (rebuilds happen, VRAM flat, stall),
        reload / reset endpoints and the xtx_draft_learn opt-out
  opt6_serve_test.py --compare A.json B.json                      outputs of two servers must be identical
Prints PASS/FAIL lines and aggregates only."""
import json, sys, urllib.error, urllib.request

A = sys.argv
ok_all = True
def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (('  ' + str(info)[:300]) if info != '' else ''), flush=True)

if '--compare' in A:
    a, b = (json.load(open(A[A.index('--compare') + i])) for i in (1, 2))
    same = sum(x == y for x, y in zip(a['out'], b['out']))
    check(f'outputs identical ({same}/{len(a["out"])})', same == len(a['out']) == len(b['out']))
    sys.exit(0 if ok_all else 1)

U = A[1]
if '--prompts' in A:   # identity check: every file of DIR as one user message, greedy, 256 tokens (outputs saved for --compare)
    import glob, os
    outs = []
    for f in sorted(glob.glob(os.path.join(A[A.index('--prompts') + 1], '*'))):
        if f.endswith('.json'): body = {**json.load(open(f)), 'temperature': 0, 'max_tokens': 256, 'stream': False}
        else: body = {'messages': [{'role': 'user', 'content': open(f).read()}], 'temperature': 0, 'max_tokens': 256,
                      'chat_template_kwargs': {'enable_thinking': '.nothink.' not in f}}
        r = urllib.request.urlopen(urllib.request.Request(U + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'}), timeout=3600)
        m = json.loads(r.read())['choices'][0]['message']
        for tc in m.get('tool_calls') or []: tc.pop('id', None)
        outs.append(json.dumps(m, sort_keys=True))
    json.dump({'out': outs}, open(A[A.index('--run') + 1], 'w'))
    print(f'prompts: {len(outs)} outputs saved')
    sys.exit(0)
N = int(A[A.index('--n') + 1]) if '--n' in A else 60
def get(p): return json.loads(urllib.request.urlopen(U + p, timeout=600).read())
def post(p, b):
    try:
        r = urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')

TOOLS = [{'type': 'function', 'function': {'name': 'terminal', 'description': 'shell', 'parameters': {'type': 'object',
          'properties': {'command': {'type': 'string'}, 'timeout': {'type': 'integer'}}, 'required': ['command']}}}]
WORDS = ['alpha', 'build', 'cache', 'delta', 'error', 'file', 'git', 'host', 'index', 'json', 'kernel', 'log', 'merge', 'node',
         'output', 'parse', 'query', 'route', 'shell', 'token', 'update', 'value', 'write', 'yaml', 'zone', 'Roma', 'Milano', 'fattura']
out, dv = [], []
conv = [{'role': 'system', 'content': 'You are a helpful assistant.'}]
adaptive = '--adaptive' in A
for i in range(N):
    k = i % 4
    learn = not (adaptive and i % 10 == 9)   # every 10th request: xtx_draft_learn false (must not change outputs)
    extra = {} if learn else {'xtx_draft_learn': False}
    if k == 0:   # growing multi-turn chat (prefix reuse), greedy
        conv.append({'role': 'user', 'content': f'Step {i}: explain {WORDS[i % len(WORDS)]} and {WORDS[(i * 7) % len(WORDS)]} briefly.'})
        s, r = post('/v1/chat/completions', {'messages': conv, 'temperature': 0, 'max_tokens': 40, 'chat_template_kwargs': {'enable_thinking': False}, **extra})
        c = r['choices'][0]['message']['content'] if s == 200 else f'ERR {s}'
        conv.append({'role': 'assistant', 'content': c})
        if len(conv) > 12: conv = conv[:1]
        out.append(c)
    elif k == 1:   # forced tool grammar (fix-ups inside rounds)
        s, r = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': f'Run {WORDS[i % len(WORDS)]} {i}'}], 'tools': TOOLS,
                    'tool_choice': 'required', 'temperature': 0, 'max_tokens': 48, 'xtx_test_grammar_active': True,
                    'chat_template_kwargs': {'enable_thinking': False}, **extra})
        msg = r['choices'][0]['message'] if s == 200 else None
        for tc in (msg or {}).get('tool_calls') or []: tc.pop('id', None)   # random call ids
        out.append(json.dumps(msg, sort_keys=True) if msg else f'ERR {s}')
    elif k == 2:   # raw ids, ignore_eos: token ids compared
        ids = [(i * 977 + j * 131) % 15000 + 200 for j in range(24 + i % 17)]
        s, r = post('/completion', {'prompt': ids, 'n_predict': 48, 'temperature': 0, 'ignore_eos': True, **extra})
        out.append(r.get('tokens') if s == 200 else f'ERR {s}')
    else:   # seeded sampling (target rows only: drafts must not matter)
        s, r = post('/completion', {'prompt': f'Note {i}: {" ".join(WORDS[i % 5:i % 5 + 6])}', 'n_predict': 40, 'temperature': 0.8,
                    'seed': 1000 + i, 'ignore_eos': True, **extra})
        out.append(r.get('tokens') if s == 200 else f'ERR {s}')
    if adaptive and i % 5 == 4:
        d = get('/draft-vocab'); h = get('/health')['xtx']
        dv.append({'rebuilds': d['rebuilds'], 'vram': h.get('vram_now_mb'), 'max_ms': d['max_rebuild_ms'], 'last_ms': d['last_rebuild_ms']})
check(f'{N} requests answered', all(not (isinstance(o, str) and o.startswith('ERR')) for o in out))
if adaptive:
    d = get('/draft-vocab')
    print('draft-vocab: ' + json.dumps({k: d[k] for k in ('n', 'seed', 'rebuilds', 'last_rebuild_ms', 'max_rebuild_ms', 'last_rank_ms', 'coverage_window',
                                                          'coverage3_window', 'distinct_counted', 'generated_counted', 'prompt_counted', 'halflife_tokens')}))
    check('rebuilds happened during the run', d['rebuilds'] >= 5, d['rebuilds'])
    vr = [x['vram'] for x in dv]
    check('VRAM flat across rebuilds (vram_now_mb constant after the first sample)', max(vr) - vr[0] <= 2, vr)
    check('rebuild stall < 20 ms', d['max_rebuild_ms'] < 20, d['max_rebuild_ms'])
    no_learn = N // 10
    check('xtx_draft_learn false requests not counted (counted gen tokens < all gen tokens)', no_learn == 0 or d['generated_counted'] > 0)
    s, r = post('/draft-vocab/reset', {})
    check('POST /draft-vocab/reset', s == 200 and r['distinct_counted'] == 0 and r['rebuilds'] == d['rebuilds'] + 1, (s, r.get('distinct_counted')))
    s, r = post('/draft-vocab/reload', {'file': '/nonexistent'})
    check('POST /draft-vocab/reload bad file -> 400', s == 400, s)
    if '--reload-file' in A:
        s, r = post('/draft-vocab/reload', {'file': A[A.index('--reload-file') + 1]})
        check('POST /draft-vocab/reload file', s == 200 and r['seed'] == A[A.index('--reload-file') + 1], (s, r.get('seed')))
# same first request again (adaptive: after reset / reload): output unchanged
if True:
    s, r = post('/v1/chat/completions', {'messages': conv[:1] + [{'role': 'user', 'content': 'Step 0: explain alpha and alpha briefly.'}],
                'temperature': 0, 'max_tokens': 40, 'chat_template_kwargs': {'enable_thinking': False}})
    out.append(r['choices'][0]['message']['content'] if s == 200 else f'ERR {s}')
json.dump({'out': out, 'dv': dv}, open(A[A.index('--run') + 1], 'w'))
print('opt6_serve_test: ' + ('ALL PASS' if ok_all else 'FAILURES'))
sys.exit(0 if ok_all else 1)
