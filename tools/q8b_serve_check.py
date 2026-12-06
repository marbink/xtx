#!/usr/bin/env python3
"""Greedy identity + sampled-mode checks of xtx serve (Qwen4; docs/QWEN4.md section 16). Synthetic prompts only.
Usage: python3 tools/q8b_serve_check.py URL [--save F | --compare F] [--forced] [--n-seeds 3]
  greedy  : fixed temperature-0 requests (chat thinking on / off, /completion with token ids, logprobs, tool calls); the
            outputs (text, tool calls, token ids, logprob ids) are saved / compared: --compare against a run of another
            build (greedy unchanged) or another --spec-draft-n-max (MTP2 vs MTP0)
  sampled : seeded requests (temperature 0.8 / 1.2, top_k / top_p / min_p, penalties): the same seed twice -> identical,
            different seeds -> not all identical, no errors; the seeded outputs are part of the saved set, so MTP2 vs MTP0
            must also give the same sampled tokens (RNG = f(seed, position))
  tools   : sampled tool-call requests (tool_choice required; --forced: the test hook that forces the first token to
            <tool_call>, for partial models): every call well-formed (known name, JSON-object arguments, required keys)
Exit status 0 only if every check passed."""
import json, sys, urllib.error, urllib.request

U = sys.argv[1]
A = sys.argv
ok_all = True
def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (('  ' + str(info)[:300]) if info != '' else ''), flush=True)
def post(p, b):
    try:
        r = urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')
def health(): return json.loads(urllib.request.urlopen(U + '/health', timeout=60).read())

TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather of a city', 'parameters': {'type': 'object',
          'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}}},
         {'type': 'function', 'function': {'name': 'run_shell', 'description': 'Run a shell command', 'parameters': {'type': 'object',
          'properties': {'cmd': {'type': 'string'}}, 'required': ['cmd']}}}]
REQ = {n: t['function']['parameters'].get('required', []) for t in TOOLS for n in [t['function']['name']]}
PROMPTS = ['Write a haiku about a lighthouse.', 'Explain in three sentences why the sky is blue.', 'List five prime numbers and their sum.']
FORCED = '--forced' in A
def chat(content, think=False, **kw):
    return {'model': 'x', 'messages': [{'role': 'user', 'content': content}], 'max_tokens': 48,
            'chat_template_kwargs': {'enable_thinking': think}, **kw}
def summary(r):
    c = r['choices'][0]
    m = c.get('message') or {}
    return {'content': m.get('content'), 'reasoning': m.get('reasoning_content'), 'finish': c.get('finish_reason'),
            'calls': [(t['function']['name'], t['function']['arguments']) for t in m.get('tool_calls') or []],
            'n': r.get('usage', {}).get('completion_tokens'),
            'lp': [x['id'] for x in ((c.get('logprobs') or {}).get('content') or [])]}

out = {}
errors = 0
# ---- greedy
for i, pr in enumerate(PROMPTS):
    for think in (False, True):
        s, r = post('/v1/chat/completions', chat(pr, think, temperature=0, max_tokens=64 if think else 48))
        errors += s != 200
        out[f'greedy_chat_{i}_{int(think)}'] = summary(r) if s == 200 else {'error': s}
s, r = post('/completion', {'prompt': 'The history of the printing press', 'n_predict': 40, 'temperature': 0, 'return_tokens': True})
errors += s != 200
out['greedy_completion'] = {'content': r.get('content'), 'tokens': r.get('tokens')} if s == 200 else {'error': s}
s, r = post('/v1/chat/completions', chat(PROMPTS[0], temperature=0, logprobs=True, top_logprobs=3, max_tokens=12))
errors += s != 200
out['greedy_logprobs'] = summary(r) if s == 200 else {'error': s}
for i, pr in enumerate(['What is the weather in Rome for the next 3 days?', 'Show the files in /tmp.']):
    b = chat(pr, temperature=0, tools=TOOLS, tool_choice='required', max_tokens=96, **({'xtx_test_grammar_active': True} if FORCED else {}))
    s, r = post('/v1/chat/completions', b)
    errors += s != 200
    out[f'greedy_tools_{i}'] = summary(r) if s == 200 else {'error': s}
check('greedy requests without errors', errors == 0, errors)

# ---- sampled
errors = 0
SAMP = [dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05), dict(temperature=1.2, top_k=0, top_p=1.0, min_p=0.0),
        dict(temperature=0.7, top_k=20, top_p=0.9, min_p=0.0, repeat_penalty=1.15, presence_penalty=0.4, frequency_penalty=0.2)]
nseeds = int(A[A.index('--n-seeds') + 1]) if '--n-seeds' in A else 3
for j, sp in enumerate(SAMP):
    texts = []
    for sd in range(nseeds):
        s1, r1 = post('/v1/chat/completions', chat(PROMPTS[1], seed=100 + sd, **sp))
        s2, r2 = post('/v1/chat/completions', chat(PROMPTS[1], seed=100 + sd, **sp))
        errors += (s1 != 200) + (s2 != 200)
        if s1 == 200 and s2 == 200:
            check(f'sampled {j} seed {100 + sd}: same seed -> same output', summary(r1) == summary(r2))
            out[f'sampled_{j}_{sd}'] = summary(r1)
            texts.append(r1['choices'][0]['message']['content'])
    check(f'sampled {j}: different seeds differ (any of {nseeds})', len(set(texts)) > 1, len(set(texts)))
s, r = post('/completion', {'prompt': 'Once upon a time', 'n_predict': 32, 'temperature': 0.9, 'seed': 7, 'return_tokens': True})
errors += s != 200
out['sampled_completion'] = {'content': r.get('content'), 'tokens': r.get('tokens')} if s == 200 else {'error': s}
check('sampled requests without errors', errors == 0, errors)

# ---- sampled tool calls (grammar-constrained sampling)
bad = []
ncalls = 0
for sd in range(6):
    pr = ['What is the weather in Rome for the next 3 days?', 'Show the files in /tmp.'][sd % 2]
    b = chat(pr, temperature=0.8, top_k=40, top_p=0.95, seed=500 + sd, tools=TOOLS, tool_choice='required', max_tokens=128,
             **({'xtx_test_grammar_active': True} if FORCED else {}))
    s, r = post('/v1/chat/completions', b)
    if s != 200: bad.append(('status', s)); continue
    sm = summary(r)
    out[f'sampled_tools_{sd}'] = sm
    if sm['finish'] == 'length' and FORCED: continue   # (a partial model runs out of tokens inside a string: unfinished call)
    for name, args in sm['calls']:
        ncalls += 1
        try:
            a = json.loads(args)
            if name not in REQ or not isinstance(a, dict) or any(k not in a for k in REQ[name]): bad.append((name, args))
        except Exception:
            bad.append((name, args))
    if not sm['calls']: bad.append(('no call', sm['finish'], (sm['content'] or '')[:80]))
check(f'sampled tool calls well-formed ({ncalls} finished calls)', not bad and (ncalls > 0 or FORCED), bad)

hx = health().get('xtx', {})
print(f"INFO grammar fix-ups {hx.get('grammar_fixups')}, roll-backs {hx.get('grammar_rollbacks')}, server errors {hx.get('errors')}", flush=True)
check('no server errors', hx.get('errors', 0) == 0, hx.get('errors'))
out = json.loads(json.dumps(out))
if '--save' in A: json.dump(out, open(A[A.index('--save') + 1], 'w'))
if '--compare' in A:
    ref = json.load(open(A[A.index('--compare') + 1]))
    keys = [k for k in ref if k.startswith('greedy') or k.startswith('sampled')]
    diff = [k for k in keys if ref.get(k) != out.get(k)]
    gd = [k for k in diff if k.startswith('greedy')]
    check(f'greedy outputs identical to the reference ({len([k for k in keys if k.startswith("greedy")])} requests)', not gd, gd)
    if '--greedy-only-compare' not in A:
        sd = [k for k in diff if not k.startswith('greedy')]
        check(f'seeded sampled outputs identical to the reference ({len([k for k in keys if not k.startswith("greedy")])} requests)', not sd, sd)
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
