#!/usr/bin/env python3
"""Opt 10: synthetic shared-prefix agent workload for the prompt cache (public/synthetic data only, generated here).
A long system + tools prefix (synthetic tool schemas, --tools N, ~6-10k tokens) shared by every conversation; the
schedule mixes the patterns of an agent: a main conversation growing turn by turn, sub-agents (same tools, their own
system message) spawned from it, the parent resuming after them, new conversations, a retried turn (same history, a
different last tool result). Requests are fixed (recorded-style assistant messages, like the replay), so two servers get
byte-identical bodies. Each request (non-stream, greedy, --max-tokens, logprobs top 1); per request: TTFT (server
prompt_ms: lookup / restore + prefill + first token), wall (client), prompt_n / cache_n / prompt_ms (server timings), and the generated tokens + logprobs (identity).
  run:     opt10_prefix_test.py --url URL --label L --out DIR [--tools 26] [--rounds 2]
  compare: opt10_prefix_test.py --compare A.json B.json   (identity of tokens and logprobs, TTFT / wall / prefill sums)
  m4:      opt10_prefix_test.py --url URL --label L --out DIR --prompts F1,F2,... [--n-predict 256]  (greedy identity run)
Prints aggregates only."""
import argparse, json, os, random, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:8080'); ap.add_argument('--label', default='run'); ap.add_argument('--out', default='.')
ap.add_argument('--tools', type=int, default=26); ap.add_argument('--rounds', type=int, default=2); ap.add_argument('--max-tokens', type=int, default=8)
ap.add_argument('--result-scale', type=float, default=1.0); ap.add_argument('--compare', nargs=2)
ap.add_argument('--prompts', help='identity mode: comma-separated m4 prompt files (.txt -> /completion, .json -> chat), greedy')
ap.add_argument('--n-predict', type=int, default=256)
a = ap.parse_args()

def summarize(rows):
    ok = [r for r in rows if 'ttft' in r]
    by = {}
    for r in ok: by.setdefault(r['kind'], []).append(r)
    s = {'requests': len(rows), 'errors': len(rows) - len(ok), 'ttft_s': sum(r['ttft'] for r in ok), 'wall_s': sum(r['wall'] for r in ok),
         'prompt_tokens': sum(r['pn'] + r['cache'] for r in ok), 'prefill_tokens': sum(r['pn'] for r in ok), 'cache_tokens': sum(r['cache'] for r in ok),
         'prompt_ms': sum(r['pms'] for r in ok)}
    s['by_kind'] = {k: {'n': len(v), 'ttft_s': round(sum(r['ttft'] for r in v), 3), 'prefill_tokens': sum(r['pn'] for r in v),
                        'cache_tokens': sum(r['cache'] for r in v)} for k, v in sorted(by.items())}
    return s

if a.compare:
    A, B = (json.load(open(f)) for f in a.compare)
    ra, rb = A['rows'], B['rows']
    same_tok = sum(x.get('toks') == y.get('toks') for x, y in zip(ra, rb))
    same_lp = sum(x.get('lps') == y.get('lps') for x, y in zip(ra, rb))
    sa, sb = A['summary'], B['summary']
    print(json.dumps({'a': A['label'], 'b': B['label'], 'requests': [len(ra), len(rb)], 'tokens_identical': same_tok, 'logprobs_identical': same_lp,
                      'ttft_s': [round(sa['ttft_s'], 3), round(sb['ttft_s'], 3)], 'ttft_ratio': round(sb['ttft_s'] / sa['ttft_s'], 3) if sa['ttft_s'] else None,
                      'wall_s': [round(sa['wall_s'], 3), round(sb['wall_s'], 3)], 'wall_ratio': round(sb['wall_s'] / sa['wall_s'], 3) if sa['wall_s'] else None,
                      'prefill_tokens': [sa['prefill_tokens'], sb['prefill_tokens']], 'cache_tokens': [sa['cache_tokens'], sb['cache_tokens']],
                      'prompt_ms': [round(sa['prompt_ms']), round(sb['prompt_ms'])]}))
    sys.exit(0 if same_tok == len(ra) == len(rb) and same_lp == len(ra) else 1)

def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())
if a.prompts:   # m4 prompts in order through the server's prompt cache: generated tokens + logprobs for identity
    rows = []
    for f in a.prompts.split(','):
        t0 = time.perf_counter()
        try:
            if f.endswith('.json'):
                b = json.load(open(f)); b.update({'temperature': 0, 'max_tokens': a.n_predict, 'stream': False, 'logprobs': True, 'top_logprobs': 1})
                r = post('/v1/chat/completions', b); lp = (r['choices'][0].get('logprobs') or {}).get('content') or []
            else:
                r = post('/completion', {'prompt': open(f).read(), 'n_predict': a.n_predict, 'temperature': 0, 'n_probs': 1, 'ignore_eos': True})
                lp = r.get('completion_probabilities') or []
            tim = r.get('timings') or {}
            rows.append({'kind': os.path.basename(f), 'ttft': tim.get('prompt_ms', 0.0) / 1e3, 'wall': time.perf_counter() - t0, 'pn': tim.get('prompt_n', 0),
                         'cache': tim.get('cache_n', 0), 'pms': tim.get('prompt_ms', 0.0), 'toks': [x.get('token') for x in lp], 'lps': [x.get('logprob') for x in lp]})
        except Exception as e: rows.append({'kind': os.path.basename(f), 'error': type(e).__name__ + str(getattr(e, 'code', ''))})
    s = summarize(rows); s['label'] = a.label
    os.makedirs(a.out, exist_ok=True)
    json.dump({'label': a.label, 'summary': s, 'rows': rows}, open(os.path.join(a.out, f'pt-{a.label}.json'), 'w'))
    print(json.dumps({k: v for k, v in s.items() if k != 'by_kind'}))
    sys.exit(0)

R = random.Random(1234)
SYL = ['ka', 'lo', 'mi', 'ne', 'ru', 'sa', 'ti', 'vo', 'ze', 'pa', 'qui', 'den', 'mar', 'tol', 'bri', 'fen', 'gor', 'hal', 'jun', 'wex']
def word(r): return ''.join(r.choice(SYL) for _ in range(r.randint(1, 3)))
def sent(r, n): return ' '.join(word(r) for _ in range(n)).capitalize() + '.'
def para(r, n): return ' '.join(sent(r, r.randint(6, 14)) for _ in range(n))
def tool(r, i):
    props, req = {}, []
    for k in range(r.randint(3, 7)):
        nm = f'{word(r)}_{k}'
        t = r.choice(['string', 'integer', 'boolean', 'number', 'enum', 'array'])
        if t == 'enum': props[nm] = {'type': 'string', 'enum': [word(r) for _ in range(r.randint(2, 5))], 'description': sent(r, r.randint(5, 12))}
        elif t == 'array': props[nm] = {'type': 'array', 'items': {'type': 'string'}, 'description': sent(r, r.randint(5, 12))}
        else: props[nm] = {'type': t, 'description': sent(r, r.randint(5, 14))}
        if r.random() < 0.5: req.append(nm)
    return {'type': 'function', 'function': {'name': f'{word(r)}_{word(r)}_{i}', 'description': para(r, r.randint(2, 5)),
                                             'parameters': {'type': 'object', 'properties': props, 'required': req}}}
TOOLS = [tool(R, i) for i in range(a.tools)]
SYS_MAIN = 'You are an autonomous engineering agent. ' + para(R, 12)
SYS_SUB = 'You are a focused sub-agent working for a parent agent. ' + para(R, 6)
def call(r):
    t = r.choice(TOOLS)['function']
    args = {k: (word(r) if v.get('type') in ('string', None) else 3 if v.get('type') in ('integer', 'number') else True if v.get('type') == 'boolean' else [word(r)])
            for k, v in list(t['parameters']['properties'].items())[:3]}
    return {'role': 'assistant', 'content': sent(r, 8), 'tool_calls': [{'id': f'c{r.randint(0, 1 << 30)}', 'type': 'function',
            'function': {'name': t['name'], 'arguments': json.dumps(args)}}]}
def result(r): return {'role': 'tool', 'content': '\n'.join(f'{n:4d}  {sent(r, r.randint(4, 16))}' for n in range(int(r.randint(30, 160) * a.result_scale)))}
class Conv:
    def __init__(self, seed, sys_msg):
        self.r = random.Random(seed)
        self.m = [{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': para(self.r, 3)}]
        self.n = 0
    def turn(self):   # the request of the next turn: history + previous call + its result
        if self.n > 0: self.m += [call(self.r), result(self.r)]
        self.n += 1
        return [dict(x) for x in self.m]
sched = []   # (kind, messages)
seed = 100
for rnd in range(a.rounds):
    A = Conv(seed := seed + 1, SYS_MAIN)
    for t in range(4): sched.append(('new_conv' if t == 0 else 'continue', A.turn()))
    for s in range(2):   # two sub-agents spawned from A, then A resumes
        S = Conv(seed := seed + 1, SYS_SUB)
        for t in range(3): sched.append(('subagent_first' if t == 0 else 'continue', S.turn()))
        sched.append(('parent_resume', A.turn()))
    # a retried turn: same history, another result for the last call
    retry = [dict(x) for x in A.m[:-1]] + [result(random.Random(seed + 7))]
    sched.append(('retry', retry))
    sched.append(('parent_resume', A.turn()))
    for c in range(2):   # new conversations sharing the prefix
        C = Conv(seed := seed + 1, SYS_MAIN)
        for t in range(2): sched.append(('new_conv' if t == 0 else 'continue', C.turn()))
    sched.append(('parent_resume', A.turn()))

def run_one(kind, msgs):
    # non-stream (llama-server rejects logprobs with tools + stream): TTFT = the server's prompt_ms (request start to the
    # first sampled token: cache lookup / restore + prefill), wall = client round trip
    body = {'model': 'x', 'messages': msgs, 'tools': TOOLS, 'tool_choice': 'auto', 'temperature': 0, 'max_tokens': a.max_tokens, 'stream': False,
            'logprobs': True, 'top_logprobs': 1, 'chat_template_kwargs': {'enable_thinking': False}}
    t0 = time.perf_counter()
    req = urllib.request.Request(a.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    wall = time.perf_counter() - t0
    tim = r.get('timings') or {}
    lp = ((r['choices'][0].get('logprobs') or {}).get('content') or [])
    return {'kind': kind, 'ttft': tim.get('prompt_ms', 0.0) / 1e3, 'wall': wall, 'pn': tim.get('prompt_n', 0), 'cache': tim.get('cache_n', 0),
            'pms': tim.get('prompt_ms', 0.0), 'toks': [x.get('token') for x in lp], 'lps': [x.get('logprob') for x in lp]}

rows = []
for i, (kind, msgs) in enumerate(sched):
    try: rows.append(run_one(kind, msgs))
    except Exception as e: rows.append({'kind': kind, 'error': type(e).__name__ + str(getattr(e, 'code', ''))})
try: pc = json.loads(urllib.request.urlopen(a.url + '/slots', timeout=60).read())[0].get('prompt_cache')
except Exception: pc = None
s = summarize(rows); s['label'] = a.label
os.makedirs(a.out, exist_ok=True)
json.dump({'label': a.label, 'summary': s, 'rows': rows, 'prompt_cache': pc}, open(os.path.join(a.out, f'pt-{a.label}.json'), 'w'))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
if pc: print(json.dumps({k: v for k, v in pc.items() if k != 'pool'}))
