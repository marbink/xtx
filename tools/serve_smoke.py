"""Protocol smoke test of an OpenAI-compatible server (xtx serve or llama-server): endpoints, fields used by
replay/benchmark clients (timings, usage, tool_calls), streaming, prompt cache reuse. Synthetic prompts only.
usage: python3 tools/serve_smoke.py http://127.0.0.1:18555"""
import json, sys, urllib.request
U = sys.argv[1]
def get(p): return json.loads(urllib.request.urlopen(U + p, timeout=600).read())
def post(p, b, raw=False):
    r = urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=3600)
    return r.read().decode() if raw else json.loads(r.read())
ok = True
def check(name, cond, info=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name + (' ' + str(info)[:300] if info else ''))
h = get('/health'); check('health', h.get('status') == 'ok', h)
m = get('/v1/models'); check('models', m['data'][0]['id'], m['data'][0]['id'])
t = post('/tokenize', {'content': 'Hello world', 'add_special': False}); check('tokenize', t['tokens'], t)
tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'weather', 'parameters': {'type': 'object',
         'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}}}]
msgs = [{'role': 'system', 'content': 'You are a helpful assistant.'}, {'role': 'user', 'content': 'What is the weather in Rome?'}]
at = post('/apply-template', {'messages': msgs, 'tools': tools}); check('apply-template', '<tools>' in at['prompt'])
c = post('/completion', {'prompt': t['tokens'] * 3, 'n_predict': 16, 'temperature': 0, 'top_k': 1, 'ignore_eos': True, 'cache_prompt': True})
tm = c['timings']
check('completion timings', all(k in tm for k in ['cache_n', 'prompt_n', 'prompt_ms', 'predicted_n', 'predicted_ms']), tm)
check('completion n_predict', tm['predicted_n'] == 16, tm['predicted_n'])
body = {'model': 'x', 'messages': msgs, 'tools': tools, 'tool_choice': 'auto', 'temperature': 0, 'max_tokens': 40, 'stream': False,
        'chat_template_kwargs': {'enable_thinking': False}}
r1 = post('/v1/chat/completions', body)
check('chat non-stream shape', r1['choices'][0]['message']['role'] == 'assistant' and 'usage' in r1 and 'timings' in r1, r1['timings'])
check('chat draft fields', 'draft_n' in r1['timings'] and 'predicted_per_second' in r1['timings'], r1['timings'])
r2 = post('/v1/chat/completions', body)
check('prompt cache reuse', r2['timings']['cache_n'] >= r2['usage']['prompt_tokens'] - 1, (r2['timings']['cache_n'], r2['usage']['prompt_tokens']))
check('greedy repeatable', r1['choices'][0]['message'] == r2['choices'][0]['message'] or 'tool_calls' in r1['choices'][0]['message'],
      (r1['choices'][0]['message'].get('content', '')[:60], r2['choices'][0]['message'].get('content', '')[:60]))
body2 = dict(body, messages=msgs + [{'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'and in Paris?'}])
r3 = post('/v1/chat/completions', body2)
check('prefix reuse on extension', r3['timings']['cache_n'] > 0, r3['timings'])
s = post('/v1/chat/completions', dict(body, stream=True, temperature=0.7, seed=5), raw=True)
lines = [l[6:] for l in s.split('\n') if l.startswith('data: ')]
check('stream ends with [DONE]', lines and lines[-1] == '[DONE]', lines[-1:] if lines else s[:200])
chunks = [json.loads(l) for l in lines[:-1]]
check('stream final chunk', chunks and chunks[-1]['choices'][0]['finish_reason'] in ('stop', 'length', 'tool_calls') and 'timings' in chunks[-1], chunks[-1] if chunks else None)
txt = ''.join(c['choices'][0]['delta'].get('content') or '' for c in chunks)
check('stream content', isinstance(txt, str), len(txt))
think = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Hi'}], 'max_tokens': 20, 'temperature': 0})
check('thinking request ok', 'choices' in think, think['choices'][0]['message'].keys())
samp = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Hi'}], 'max_tokens': 20, 'temperature': 1.0, 'top_k': 0, 'top_p': 0.9,
                                     'min_p': 0.0, 'repeat_penalty': 1.1, 'presence_penalty': 0.5, 'frequency_penalty': 0.2, 'seed': 1})
check('sampling with penalties', samp['usage']['completion_tokens'] > 0, samp['usage'])
print('ALL PASS' if ok else 'SOME FAILED')
if '--host-cache' in sys.argv:
    # A (long), B (different), A again: the third request must restore A from host RAM and give the same greedy text
    wordsA = ' '.join(f'alpha{i} beta{i*7 % 13}' for i in range(260))
    wordsB = ' '.join(f'gamma{i} delta{i*5 % 11}' for i in range(260))
    mk = lambda w: {'messages': [{'role': 'user', 'content': w}], 'max_tokens': 24, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}
    a1 = post('/v1/chat/completions', mk(wordsA)); b1 = post('/v1/chat/completions', mk(wordsB)); a2 = post('/v1/chat/completions', mk(wordsA))
    check('host cache restore', a2['timings']['cache_n'] >= a2['usage']['prompt_tokens'] - 1, (a1['timings']['cache_n'], b1['timings']['cache_n'], a2['timings']['cache_n'], a2['usage']['prompt_tokens']))
    check('host cache same output', a1['choices'][0]['message'] == a2['choices'][0]['message'], (a1['choices'][0]['message'].get('content'), a2['choices'][0]['message'].get('content')))
    print('ALL PASS' if ok else 'SOME FAILED')
