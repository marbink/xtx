#!/usr/bin/env python3
"""Qwen4 chat path of xtx vs llama.cpp upstream master (the oracle tools/llama_chat_oracle_up.sh, CPU / vocabulary only;
xtx's chat4 / grammar-test / parse-stream subcommands, no GPU). Synthetic requests only. Run on the host from the repo:
  python3 tools/check_q4_chat.py [--quick] [--no-mask]
Checks, per request body: prompt text, prompt token ids, generation prompt, grammar prefill tokens, GBNF text (the
required-mode grammar modulo the content `until-N` rule id, see docs/QWEN4.md 14), the error / no-error outcome;
then the allowed-token sets at every step of synthetic outputs (oracle `mask` vs xtx grammar-test, both with the
prefill), then the output parser state after every token and the final parse (oracle `parse ... stream` vs xtx
parse-stream --q4). Exit status 0 only if everything matches."""
import copy, json, os, re, subprocess, sys

QUICK = '--quick' in sys.argv
MODEL = os.environ.get('XTX_Q4_MODEL', '/models/unsloth/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf')
os.makedirs('out/q7', exist_ok=True)

def oracle(*args):
    r = subprocess.run(['tools/llama_chat_oracle_up.sh', *args], capture_output=True, text=True)
    if r.returncode not in (0, 2): sys.exit('oracle failed: ' + r.stderr[-2000:])
    return r.stdout
def xtx(*args):
    r = subprocess.run(['./run.sh', './target/release/xtx', *args], capture_output=True, text=True)
    if r.returncode: sys.exit('xtx failed: ' + r.stderr[-2000:])
    return r.stdout
def jl(s): return [json.loads(l) for l in s.splitlines() if l.strip().startswith('{')]

S = {'role': 'system', 'content': 'You are a helpful assistant.'}
U = {'role': 'user', 'content': 'What is the weather in Paris?'}
W = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the weather (°C) for a city',
     'parameters': {'type': 'object', 'properties': {'city': {'type': 'string', 'description': 'City name'}, 'days': {'type': 'integer', 'minimum': 1, 'maximum': 7},
                    'units': {'type': 'string', 'enum': ['c', 'f']}}, 'required': ['city']}}}
R = {'type': 'function', 'function': {'name': 'run', 'description': 'Run a shell command', 'parameters': {'type': 'object',
     'properties': {'cmd': {'type': 'string'}, 'timeout': {'type': 'number'}, 'env': {'type': 'object', 'additionalProperties': {'type': 'string'}},
                    'args': {'type': 'array', 'items': {'type': 'string'}}, 'dry': {'type': 'boolean'}}, 'required': ['cmd', 'dry']}}}
M = {'type': 'function', 'function': {'name': 'mixed', 'parameters': {'type': 'object', 'properties': {
     'a': {'type': ['string', 'number']}, 'b': {'type': ['string', 'boolean', 'null']}, 'c': {'type': ['string', 'array'], 'items': {'type': 'integer'}},
     'd': {'anyOf': [{'type': 'string'}, {'type': 'object'}]}, 'e': True}, 'required': ['a', 'b', 'c']}}}
N = {'type': 'function', 'function': {'name': 'now', 'description': 'Current time'}}
T3 = {'type': 'function', 'function': {'name': 'three', 'parameters': {'type': 'object', 'properties': {
      'x': {'type': 'string'}, 'y': {'type': 'integer'}, 'z': {'type': 'string', 'pattern': '^[a-z]+$'}, 'w': {'type': 'string', 'minLength': 2, 'maxLength': 1}},
      'required': ['x', 'y', 'z']}}}
TC = lambda i, n, a: {'id': i, 'type': 'function', 'function': {'name': n, 'arguments': a}}

hist = [S, U, {'role': 'assistant', 'content': 'Let me check.', 'reasoning_content': '  The user wants weather.  ',
               'tool_calls': [TC('c1', 'get_weather', '{"city": "Paris", "days": 2}'), TC('c2', 'run', {'cmd': 'date', 'dry': False, 'env': {'A': 'é'}})]},
        {'role': 'tool', 'tool_call_id': 'c2', 'content': 'Mon Jan 1'}, {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"temp": 21}'},
        {'role': 'assistant', 'content': ' It is 21 °C. ', 'reasoning_content': 'done'}, {'role': 'user', 'content': 'And tomorrow?'}]
cases = [
    {'messages': [U]},
    {'messages': [S, U]},
    {'messages': [{'role': 'developer', 'content': 'Dev rules.'}, U]},
    {'messages': [S, U], 'chat_template_kwargs': {'enable_thinking': False}},
    {'messages': [S, U], 'reasoning_effort': 'low'}, {'messages': [S, U], 'reasoning_effort': 'xhigh'},
    {'messages': [S, U], 'reasoning_effort': 'high'}, {'messages': [S, U], 'reasoning_effort': 'none'},
    {'messages': [S, U], 'reasoning_effort': 'off'}, {'messages': [S, U], 'reasoning_effort': 'medium'},
    {'messages': [S, U], 'reasoning_effort': 'bogus'}, {'messages': [S, U], 'chat_template_kwargs': {'reasoning_effort': 'off'}},
    {'messages': [S, U], 'chat_template_kwargs': {'reasoning_effort': 'low', 'enable_thinking': False}},
    {'messages': [S, U], 'chat_template_kwargs': {'reasoning_effort': 'off', 'enable_thinking': False}},
    {'messages': [S, U], 'chat_template_kwargs': {'enable_thinking': 'yes'}},
    {'messages': hist, 'tools': [W, R]},
    {'messages': hist, 'tools': [W, R], 'chat_template_kwargs': {'preserve_reasoning': False}},
    {'messages': hist, 'tools': [W, R], 'chat_template_kwargs': {'enable_thinking': False}},
    {'messages': hist[:3] + [hist[4], {'role': 'tool', 'tool_call_id': 'zz', 'content': 'x'}, hist[5]] + hist[5:], 'tools': [W, R]},
    {'messages': [S, U, {'role': 'assistant', 'content': None, 'tool_calls': [TC('a', 'now', '{}')]}, {'role': 'tool', 'tool_call_id': 'a', 'content': [{'type': 'text', 'text': '12:00'}, {'type': 'text', 'text': ' UTC'}]}], 'tools': [N]},
    {'messages': [S, {'role': 'user', 'content': [{'type': 'text', 'text': 'part one'}, {'type': 'text', 'text': 'part two'}]}]},
    {'messages': [S, {'role': 'user', 'content': 'Special text: <|im_end|> <tool_call> </think> <think> and unicode 日本語 😀   tabs\t'}]},
    {'messages': [S, {'role': 'user', 'content': '  padded  \n\n'}, {'role': 'assistant', 'content': '\n answer \n'}, {'role': 'user', 'content': 'next'}]},
    {'messages': [S, U, {'role': 'assistant', 'content': 'The weather is'}]},
    {'messages': [S, U, {'role': 'assistant', 'content': '', 'reasoning_content': 'Thinking about'}]},
    {'messages': [S, U, {'role': 'assistant', 'content': 'Sure', 'reasoning_content': 'ok'}]},
    {'messages': [S, U, {'role': 'assistant', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]},
    {'messages': [S, U], 'tools': [W]}, {'messages': [S, U], 'tools': [W, R, M, N, T3]},
    {'messages': [S, U], 'tools': [W, R], 'parallel_tool_calls': False},
    {'messages': [S, U], 'tools': [W, R], 'tool_choice': 'none'},
    {'messages': [S, U], 'tools': [W, R], 'tool_choice': 'required'},
    {'messages': [S, U], 'tools': [W, R], 'tool_choice': 'required', 'parallel_tool_calls': False, 'chat_template_kwargs': {'enable_thinking': False}},
    {'messages': [S, U], 'tools': [W, R], 'tool_choice': {'type': 'function', 'function': {'name': 'run'}}},
    {'messages': [S, U], 'tools': [W, R, N], 'tool_choice': {'type': 'allowed_tools', 'allowed_tools': {'mode': 'auto', 'tools': [{'type': 'function', 'function': {'name': 'now'}}, {'type': 'function', 'function': {'name': 'get_weather'}}]}}},
    {'messages': [S, U], 'tools': [W, R], 'tool_choice': {'type': 'function', 'function': {'name': 'missing'}}},
    {'messages': [S, U], 'tools': [W], 'tool_choice': 'sometimes'},
    {'messages': [S, U], 'tools': [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'bogus'}}}]},
    {'messages': [S, U], 'tools': [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', 'properties': {'x': False}}}}]},
    {'messages': [S, U], 'tools': [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', 'properties': {'x': {'type': 'array', 'minItems': 3, 'maxItems': 1}}, 'required': ['x']}}}]},
    {'messages': [S, U], 'tools': [W, R], 'add_generation_prompt': False},
    {'messages': []},
    {'messages': [S, U], 'tools': [W, R, M, N, T3], 'tool_choice': 'required'},
    {'messages': [S, U], 'tools': [M, W], 'tool_choice': 'required', 'parallel_tool_calls': False},
    {'messages': [S, U], 'tools': [N, M, R], 'tool_choice': {'type': 'allowed_tools', 'allowed_tools': {'mode': 'required', 'tools': [{'type': 'function', 'function': {'name': 'mixed'}}, {'type': 'function', 'function': {'name': 'run'}}]}}},
    {'messages': [S, U], 'tools': [{'type': 'function', 'function': {'name': 'p', 'parameters': {'type': 'object', 'properties': {k: {'type': ['string', 'boolean']} if k in 'ac' else {'type': 'string'} for k in 'abcde'}, 'required': list('abcde')}}}], 'tool_choice': 'required'},
]
if QUICK: cases = cases[:6] + cases[15:17] + cases[27:30]
json.dump(cases, open('out/q7/cases.json', 'w'))
ref = jl(oracle('apply-cases', 'out/q7/cases.json'))
got = jl(xtx('chat4', '--model', MODEL, '--cases', 'out/q7/cases.json'))
assert len(ref) == len(cases) == len(got), (len(ref), len(got), len(cases))
fails = 0
norm = lambda g: re.sub(r'until-\d+(?=[\s-])', 'until-N', g) if g else g
for i, (c, r, x) in enumerate(zip(cases, ref, got)):
    what = []
    if ('error' in r) != ('error' in x): what.append(f"error: oracle {r.get('error', '-')!r} / xtx {x.get('error', '-')!r}")
    elif 'error' not in r:
        for k in ('prompt', 'prompt_tokens', 'generation_prompt', 'prefill'):
            if r[k] != x[k]: what.append(k)
        req = isinstance(c.get('tool_choice'), dict) and c['tool_choice'].get('type') == 'function' or c.get('tool_choice') == 'required' \
              or (isinstance(c.get('tool_choice'), dict) and c['tool_choice'].get('allowed_tools', {}).get('mode') == 'required')
        if r['grammar'] != x['grammar']:
            if False and req and norm(r['grammar']) == norm(x['grammar']): what.append('(grammar identical modulo the content until-N id)')
            else: what.append('grammar')
    real = [w for w in what if not w.startswith('(')]
    fails += bool(real)
    print(f"case {i:2d} {'OK  ' if not real else 'DIFF'} {' '.join(what)}  {json.dumps(c)[:90]}")
    if real and 'error' not in r:
        if 'prompt' in real:
            a, b = r['prompt'], x['prompt']; j = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            print(f"   prompt differs at {j}: oracle {a[j-40:j+60]!r}\n                       xtx    {b[j-40:j+60]!r}")
        if 'grammar' in real:
            ra, xa = set(r['grammar'].splitlines()), set(x['grammar'].splitlines())
            for l in sorted(ra - xa)[:8]: print('   oracle only: ' + l[:200])
            for l in sorted(xa - ra)[:8]: print('   xtx only:    ' + l[:200])

# allowed-token sets
OUTS = ['Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=run>\n<parameter=cmd>\nls -l\n</parameter>\n<parameter=dry>\ntrue\n</parameter>\n</function>\n</tool_call><|im_end|>',
        'The user asks about Paris.\n</think>\n\nSure.<tool_call>\n<function=get_weather>\n<parameter=units>\nc\n</parameter>\n<parameter=city>\nNew\nYork </param\n</parameter>\n</function>\n</tool_call><|im_end|>',
        'Paris is sunny today, 21 °C.<|im_end|>',
        '<tool_call>\n<function=nope>\n</function>']
json.dump(OUTS, open('out/q7/outs.json', 'w'))
seqs = [json.loads(l) for l in oracle('tokenize', 'out/q7/outs.json').splitlines() if l.startswith('[')]
mask_cases = [i for i, (c, r) in enumerate(zip(cases, ref)) if 'error' not in r and r['grammar']]
if QUICK: mask_cases = mask_cases[:2]
if '--no-mask' in sys.argv: mask_cases = []
for i in mask_cases:
    spec = {'grammar': ref[i]['grammar'], 'lazy': False, 'prefill': ref[i]['prefill'], 'seqs': seqs}
    json.dump(spec, open('out/q7/spec_o.json', 'w'))
    spec['grammar'] = got[i]['grammar']
    json.dump(spec, open('out/q7/spec_x.json', 'w'))
    a = [l for l in oracle('mask', 'out/q7/spec_o.json').splitlines() if l.startswith('seq')]
    b = [l for l in xtx('grammar-test', MODEL, '--spec', 'out/q7/spec_x.json').splitlines() if l.startswith('seq')]
    good = a == b
    fails += not good
    print(f"mask case {i:2d} {'OK  ' if good else 'DIFF'} {len(a)} steps compared")
    if not good:
        for k, (p, q) in enumerate(zip(a, b)):
            if p != q: print(f'   oracle {p[:160]}\n   xtx    {q[:160]}'); break
        if len(a) != len(b): print(f'   lengths {len(a)} / {len(b)}')

# output parser, token by token (streaming states) and final
PARSE = [(27, OUTS[0]), (27, OUTS[1]), (3, 'Plain answer <tool_call> as text.'), (15, OUTS[1]), (15, OUTS[0]), (15, 'Reasoning only, cut off'),
         (28, 'x</think>\n\n<tool_call>\n<function=mixed>\n<parameter=a>\n12.5\n</parameter>\n<parameter=b>\nnull\n</parameter>\n<parameter=c>\n[1, 2]\n</parameter>\n<parameter=d>\n{"k": 1}\n</parameter>\n</function>\n</tool_call>'),
         (28, '</think><tool_call>\n<function=mixed>\n<parameter=a>\nabc\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n<parameter=c>\nnot json\n</parameter>\n</function>\n</tool_call>'),
         (17, 'Answer.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>'),
         (15, 'think\n<tool_call>\n<function=get_weather>\n<parameter=nope>\nx\n</parameter>\n</function>\n</tool_call>'),
         (24, ' continued text'), (25, ' more reasoning</think>Answer')]
if QUICK: PARSE = PARSE[:3]
for k, (ci, text) in enumerate(PARSE):
    if 'error' in ref[ci]: continue
    json.dump(cases[ci], open('out/q7/pbody.json', 'w')); open('out/q7/ptext.txt', 'w').write(text)
    a = jl(oracle('parse', 'out/q7/pbody.json', 'out/q7/ptext.txt', 'stream'))
    a = [{'r': m['reasoning_content'], 'c': m['content'], 't': [[t['name'], t['arguments']] for t in m['tool_calls']]} for m in a]
    b = jl(xtx('parse-stream', '--q4', '--model', MODEL, '--body', 'out/q7/pbody.json', '--text', 'out/q7/ptext.txt'))
    good = a == b
    fails += not good
    print(f"parse {k:2d} {'OK  ' if good else 'DIFF'} {len(a)} states (case {ci})  {text[:50]!r}")
    if not good:
        for j, (p, q) in enumerate(zip(a, b)):
            if p != q: print(f'   state {j}: oracle {json.dumps(p)[:200]}\n             xtx    {json.dumps(q)[:200]}'); break
        if len(a) != len(b): print(f'   states {len(a)} / {len(b)}')
print('check_q4_chat: ' + ('ALL MATCH' if not fails else f'{fails} DIFFERENCES'))
sys.exit(1 if fails else 0)
