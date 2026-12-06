#!/usr/bin/env python3
"""Functional + robustness test of xtx serve (works on a partial model: text is garbage, the protocol is what is tested).
Synthetic prompts only. Usage: python3 tools/m5_serve_test.py URL [--save F | --compare F] [--soak N] [--vram-tol-mb 16] [--greedy-only]
  --greedy-only   : a greedy-only server: different seeds / temperatures must give the greedy text (no longer used)
  --rss-budget-mb N: the soak also samples /health rss_anon_mb (anonymous resident host memory): its growth since
                    the end of the load must stay <= N MB (the --cache-ram budget + slack) and host_cache_mb <= the budget
  --save/--compare: greedy outputs of the forced-grammar tool-call requests (run once against --mtp 3 and once against
                    --mtp 0: identical tokens prove that grammar fix-ups inside speculative rounds keep greedy identity)
  --soak N        : N varied requests (prefix reuse, divergence, host-cache save/restore, streaming, cancels, errors,
                    tools) while /health vram_now_mb (hipMemGetInfo) must stay flat after the first 10 requests"""
import json, socket, sys, threading, time, urllib.error, urllib.request

U = sys.argv[1]
A = sys.argv
ok_all = True
def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (('  ' + str(info)[:240]) if info != '' else ''), flush=True)
def get(p): return json.loads(urllib.request.urlopen(U + p, timeout=600).read())
def post(p, b, timeout=3600):
    try:
        r = urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=timeout)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')
def post_raw(p, data):
    try:
        r = urllib.request.urlopen(urllib.request.Request(U + p, data, {'Content-Type': 'application/json'}), timeout=600)
        return r.status
    except urllib.error.HTTPError as e:
        return e.code
def stream(p, b):
    req = urllib.request.Request(U + p, json.dumps({**b, 'stream': True}).encode(), {'Content-Type': 'application/json'})
    out = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith('data: '):
                d = line[6:]
                if d == '[DONE]': out.append('[DONE]'); break
                out.append(json.loads(d))
    return out

TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather', 'parameters': {'type': 'object',
          'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}, 'verbose': {'type': 'boolean'}}, 'required': ['city']}}},
         {'type': 'function', 'function': {'name': 'run', 'description': 'shell', 'parameters': {'type': 'object',
          'properties': {'cmd': {'type': 'string'}, 'n': {'type': 'number'}}, 'required': ['cmd']}}}]
MSGS = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': 'What is the weather in Rome?'}]
def chat(**kw): return {'model': 'x', 'messages': MSGS, 'temperature': 0, 'max_tokens': 24, 'chat_template_kwargs': {'enable_thinking': False}, **kw}
def health(): return get('/health')

h0 = health(); check('health ok', h0.get('status') == 'ok', h0.get('xtx', {}).get('xtx_vram_after_load_mb'))
check('models', get('/v1/models')['data'][0]['id'])
check('props', 'default_generation_settings' in get('/props'))
s, t = post('/tokenize', {'content': 'Hello world'}); check('tokenize', s == 200 and t['tokens'])

# non-stream vs stream content equality (greedy)
s, r1 = post('/v1/chat/completions', chat())
check('chat non-stream', s == 200 and r1['choices'][0]['message']['role'] == 'assistant' and 'timings' in r1 and 'usage' in r1, r1.get('usage'))
ev = stream('/v1/chat/completions', chat(stream_options={'include_usage': True}))
txt = ''.join(e['choices'][0]['delta'].get('content') or '' for e in ev if isinstance(e, dict) and e.get('choices'))
check('stream == non-stream content', txt == r1['choices'][0]['message']['content'], (len(txt), len(r1['choices'][0]['message']['content'])))
check('stream first chunk role', ev[0]['choices'][0]['delta'].get('role') == 'assistant')
fins = [e['choices'][0]['finish_reason'] for e in ev if isinstance(e, dict) and e.get('choices')]
check('stream finish chunk + usage chunk + [DONE]', fins[-1] in ('length', 'stop') and 'usage' in ev[-2] and ev[-2]['choices'] == [] and ev[-1] == '[DONE]', fins[-1])
check('max_tokens -> length', r1['choices'][0]['finish_reason'] == 'length' and r1['usage']['completion_tokens'] == 24, r1['choices'][0]['finish_reason'])

# stop sequence: a substring of the greedy text
c = r1['choices'][0]['message']['content']
if len(c) > 12:
    stop = c[6:10]
    s, r2 = post('/v1/chat/completions', chat(stop=[stop]))
    check('stop string', s == 200 and r2['choices'][0]['message']['content'] == c[:c.find(stop)] and r2['choices'][0]['finish_reason'] == 'stop',
          r2['choices'][0]['finish_reason'])
    ev = stream('/v1/chat/completions', chat(stop=[stop]))
    st = ''.join(e['choices'][0]['delta'].get('content') or '' for e in ev if isinstance(e, dict) and e.get('choices'))
    check('stop string (stream, no leaked partial stop)', st == c[:c.find(stop)], (st[-20:], c[:c.find(stop)][-20:]))

# seeds: same seed -> same text; different seeds -> at least one of 3 differs (an open-ended prompt at temperature 1.2,
# 48 tokens: a confident full model can produce the same short answer for several seeds, as llama-server does)
SEEDQ = [{'role': 'user', 'content': 'Invent a name for a fantasy town and describe it in two sentences.'}]
b = chat(messages=SEEDQ, temperature=1.2, top_k=100, top_p=1.0, min_p=0.0, seed=1234, max_tokens=48)
_, x1 = post('/v1/chat/completions', b); _, x2 = post('/v1/chat/completions', b)
others = [post('/v1/chat/completions', {**b, 'seed': sd})[1]['choices'][0]['message']['content'] for sd in (99, 7, 31337)]
check('seed determinism', x1['choices'][0]['message']['content'] == x2['choices'][0]['message']['content'])
if '--greedy-only' in A:   # Qwen4 serving is greedy: sampling fields are accepted and ignored
    check('greedy server: seeds / temperature ignored', all(o == x1['choices'][0]['message']['content'] for o in others), len(set(others)))
else:
    check('different seeds differ (any of 3)', any(o != x1['choices'][0]['message']['content'] for o in others), len(set(others)))

# logprobs
s, lp = post('/v1/chat/completions', chat(logprobs=True, top_logprobs=3, max_tokens=4))
lc = (lp['choices'][0].get('logprobs') or {}).get('content') or []
check('logprobs', s == 200 and len(lc) == 4 and len(lc[0]['top_logprobs']) == 3 and lc[0]['logprob'] <= 0, lc[0]['logprob'] if lc else lp)

# errors must not poison the state
greedy_ref = r1['choices'][0]['message']['content']
check('invalid JSON -> 400', post_raw('/v1/chat/completions', b'{"messages": [') == 400)
s, e = post('/v1/chat/completions', {'model': 'x'}); check('missing messages -> 400', s == 400, e)
s, e = post('/completion', {'prompt': [1, 2, 999999999], 'n_predict': 2}); check('bad token id -> 400', s == 400, e)
s, e = post('/v1/chat/completions', chat(tools=[{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'bogus'}}}]))
check('bad tool schema -> 400', s == 400, e)
ctx = h0['xtx']['ctx']
s, e = post('/completion', {'prompt': [9707] * (ctx + 8), 'n_predict': 2})
check('prompt over ctx -> 400 exceed_context_size_error', s == 400 and e['error']['type'] == 'exceed_context_size_error', e.get('error', {}).get('message'))
s, r3 = post('/v1/chat/completions', chat())
check('state not poisoned (same greedy output after errors)', r3['choices'][0]['message']['content'] == greedy_ref)

# concurrency: 4 requests at once queue on the single slot, results equal to the sequential greedy output
res = [None] * 4
def worker(i): res[i] = post('/v1/chat/completions', chat())
th = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
[t.start() for t in th]; [t.join() for t in th]
check('4 concurrent requests', all(r[0] == 200 and r[1]['choices'][0]['message']['content'] == greedy_ref for r in res))

# cancellation: open a long stream, read one event, drop the connection; the server must cancel and stay usable
def cancel_once(body, read_events=1):
    host, port = U.split('//')[1].split(':')
    sk = socket.create_connection((host, int(port)))
    data = json.dumps({**body, 'stream': True}).encode()
    sk.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(data) + data)
    got = b''
    while got.count(b'data: ') < read_events: got += sk.recv(4096)
    sk.close()
c0 = health()['xtx'].get('cancelled', 0)
t0 = time.time(); cancel_once(chat(max_tokens=100000, ignore_eos=True, xtx_test_delay_ms=20)); time.sleep(1.5)
s, r4 = post('/v1/chat/completions', chat())
check('client disconnect cancels generation', health()['xtx'].get('cancelled', 0) > c0 and r4['choices'][0]['message']['content'] == greedy_ref, time.time() - t0)
# non-streaming client that disconnects
host, port = U.split('//')[1].split(':')
sk = socket.create_connection((host, int(port))); data = json.dumps(chat(max_tokens=100000, ignore_eos=True, xtx_test_delay_ms=20)).encode()
sk.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n' % len(data) + data); time.sleep(0.5); sk.close(); time.sleep(1.5)
check('non-stream disconnect cancels', health()['xtx'].get('cancelled', 0) > c0 + 1, health()['xtx'].get('cancelled'))

# tool calls with the grammar forced active (the partial model never emits <tool_call> on its own)
outs = {}
for i, mt in enumerate([24, 48, 96]):
    s, r = post('/v1/chat/completions', chat(tools=TOOLS, max_tokens=mt, xtx_test_grammar_active=True, temperature=0))
    m = r['choices'][0]['message']
    outs[str(i)] = {'content': m['content'], 'calls': [(c['function']['name'], c['function']['arguments']) for c in m.get('tool_calls', [])],
                    'finish': r['choices'][0]['finish_reason'], 'n': r['usage']['completion_tokens']}
    check(f'forced-grammar call {i}: well-formed', s == 200 and (m.get('tool_calls') or r['choices'][0]['finish_reason'] == 'length'), outs[str(i)])
    ev = stream('/v1/chat/completions', chat(tools=TOOLS, max_tokens=mt, xtx_test_grammar_active=True, temperature=0))
    calls = {}
    for e in ev:
        if not isinstance(e, dict) or not e.get('choices'): continue
        for tc in e['choices'][0]['delta'].get('tool_calls') or []:
            d = calls.setdefault(tc['index'], ['', ''])
            if 'function' in tc:
                d[0] += tc['function'].get('name', ''); d[1] += tc['function'].get('arguments', '')
    sc = [tuple(calls[k]) for k in sorted(calls)]
    check(f'forced-grammar call {i}: stream deltas rebuild the calls', sc == [tuple(x) for x in outs[str(i)]['calls']], (sc, outs[str(i)]['calls']))
hx = health()['xtx']
# the partial model (garbage text) needs fix-ups to produce a call; the full model usually emits valid calls by itself
if '--expect-fixups' in A: check('grammar fix-ups happened', hx.get('grammar_fixups', 0) > 0, (hx.get('grammar_fixups'), hx.get('grammar_rollbacks')))
else: print(f"INFO grammar fix-ups {hx.get('grammar_fixups')}, roll-backs {hx.get('grammar_rollbacks')}", flush=True)
outs = json.loads(json.dumps(outs))   # tuples -> lists, as the saved reference
if '--save' in A: json.dump(outs, open(A[A.index('--save') + 1], 'w'))
if '--compare' in A:
    ref = json.load(open(A[A.index('--compare') + 1]))
    check('forced-grammar outputs identical to the reference run (MTP vs no MTP)', ref == outs, [(k, ref[k]['n'], outs[k]['n']) for k in outs])

# VRAM soak
if '--soak' in A:
    n = int(A[A.index('--soak') + 1]); tol = int(A[A.index('--vram-tol-mb') + 1]) if '--vram-tol-mb' in A else 16
    words = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau'.split()
    vr = []; rss = []; hcm = []; errs = 0
    long_base = ' '.join(words[i % len(words)] for i in range(int(A[A.index('--long-words') + 1]) if '--long-words' in A else 1500))
    for i in range(n):
        k = i % 7
        try:
            if k == 0:   # prefix-sharing conversation that grows
                msgs = MSGS + [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': ' '.join(words[:(i % 19) + 1])}]
                post('/v1/chat/completions', {**chat(), 'messages': msgs})
            elif k == 1:  # long diverging prompts (host-cache save / restore)
                for j in (i % 3, (i + 1) % 3):  # two long prompts diverging early: save to / restore from host RAM
                    post('/v1/chat/completions', chat(messages=[{'role': 'user', 'content': f'{j} ' + long_base}], max_tokens=8))
            elif k == 2: stream('/v1/chat/completions', chat(max_tokens=(i % 40) + 1))
            elif k == 3: post('/v1/chat/completions', chat(tools=TOOLS, xtx_test_grammar_active=(i % 2 == 0), max_tokens=32))
            elif k == 4: post('/completion', {'prompt': ' '.join(words[i % 5:]), 'n_predict': 20, 'temperature': 0.7, 'seed': i})
            elif k == 5: cancel_once(chat(max_tokens=100000, ignore_eos=True, xtx_test_delay_ms=5)) if i % 2 else post('/completion', {'prompt': [1, -5], 'n_predict': 1})
            else: post('/v1/chat/completions', chat(logprobs=True, top_logprobs=2, max_tokens=5))
        except Exception as ex:
            errs += 1
        if i % 7 == 6 or i == n - 1:
            time.sleep(0.3)
            hx_ = health()['xtx']
            vr.append(hx_.get('vram_now_mb')); rss.append(hx_.get('rss_anon_growth_mb')); hcm.append(hx_.get('host_cache_mb'))
    base = vr[1] if len(vr) > 2 else vr[0]
    hx = health()['xtx']
    print(f'soak: {n} requests, client errors {errs}, vram_now_mb samples min {min(vr)} max {max(vr)} (after warmup {base}), '
          f'peak {hx.get("vram_peak_mb")}, host cache {hx.get("host_cache_mb")} MB, cancelled {hx.get("cancelled")}, server errors {hx.get("errors")}')
    check(f'VRAM flat during soak (max - first sample <= {tol} MB)', max(vr[1:] or vr) - base <= tol, vr)
    if '--rss-budget-mb' in A and rss and rss[0] is not None:
        rb = int(A[A.index('--rss-budget-mb') + 1])
        hc = hx.get('prompt_cache', {}).get('host_budget_mb')
        print(f'soak host RAM: RssAnon growth since load: samples min {min(rss)} max {max(rss)} MB (first {rss[0]}), host_cache_mb max {max(hcm)} (budget {hc}), '
              f'host saves {hx.get("prompt_cache", {}).get("host_saves")}, restores {hx.get("prompt_cache", {}).get("host_restores")}', flush=True)
        check(f'host RAM bounded during soak (RssAnon growth since load <= {rb} MB, host cache <= its budget)',
              max(rss) <= rb and (hc is None or max(hcm) <= hc), rss)
    s, r5 = post('/v1/chat/completions', chat())
    check('greedy output unchanged after soak', r5['choices'][0]['message']['content'] == greedy_ref)
print('ALL PASS' if ok_all else 'SOME FAILED')
sys.exit(0 if ok_all else 1)
