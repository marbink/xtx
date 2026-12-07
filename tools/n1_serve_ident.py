#!/usr/bin/env python3
"""N1 serve-level identity: the same requests (synthetic prompts only), seeded sampling + greedy + forced tool-call grammar,
against a server; the outputs of two servers (XTX_Q4_NGRAM off / on) must be identical.
  python3 tools/n1_serve_ident.py collect URL OUT.json [--n 96]     python3 tools/n1_serve_ident.py compare A.json B.json
Prints aggregates only (counts of identical requests)."""
import json, sys, urllib.request

def post(url, body):
    r = urllib.request.Request(url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=3600).read())

REP = "Repeat the following list exactly three times, then summarise it: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu."
CODE = "Write a Python function fib(n) with a docstring, then a second function fib_list(n) that calls fib for every i in range(n), with type hints."
CHAT = "Explain in two short paragraphs why the sky is blue and why sunsets are red."
JSON_ = "Output a JSON array of 8 objects with keys id, name and tags (a list of three strings); use synthetic values."
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather', 'parameters': {'type': 'object', 'properties': {
    'city': {'type': 'string'}, 'unit': {'type': 'string'}}, 'required': ['city']}}}]

def requests(n):
    out = []
    for i, p in enumerate([REP, CODE, CHAT, JSON_]):
        base = {'model': 'x', 'messages': [{'role': 'user', 'content': p}], 'max_tokens': n, 'chat_template_kwargs': {'enable_thinking': False}}
        out.append(('greedy%d' % i, {**base, 'temperature': 0}))
        for sd in (1, 42):
            out.append(('seed%d_%d' % (i, sd), {**base, 'temperature': 0.8, 'top_k': 40, 'top_p': 0.95, 'min_p': 0.05, 'seed': sd}))
        out.append(('seedpen%d' % i, {**base, 'temperature': 1.0, 'top_k': 100, 'repeat_penalty': 1.1, 'seed': 7}))
    tb = {'model': 'x', 'messages': [{'role': 'user', 'content': 'What is the weather in Paris and in Rome?'}], 'tools': TOOLS, 'max_tokens': n,
          'chat_template_kwargs': {'enable_thinking': False}, 'xtx_test_grammar_active': True}
    out.append(('grammar_greedy', {**tb, 'temperature': 0}))
    out.append(('grammar_seed', {**tb, 'temperature': 0.9, 'top_k': 50, 'seed': 5}))
    return out

if sys.argv[1] == 'collect':
    url, fn = sys.argv[2], sys.argv[3]
    n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 96
    res = {}
    for name, body in requests(n):
        r = post(url, body)
        c = r['choices'][0]
        res[name] = {'text': c['message'].get('content'), 'tools': [{k: v for k, v in t.items() if k != 'id'} for t in (c['message'].get('tool_calls') or [])], 'finish': c.get('finish_reason'),
                     'n': r.get('usage', {}).get('completion_tokens')}
    json.dump(res, open(fn, 'w'))
    print(f'collected {len(res)} requests, {sum(v["n"] or 0 for v in res.values())} tokens')
else:
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    same = [k for k in a if k in b and a[k] == b[k]]
    bad = [k for k in a if k not in same]
    print(f'n1 serve identity: {len(same)}/{len(a)} requests identical (greedy, seeded sampling, penalties, grammar)' + (f'; DIFFERENT: {bad}' if bad else ''))
    sys.exit(1 if bad or len(a) != len(b) else 0)
