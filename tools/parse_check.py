#!/usr/bin/env python3
"""xtx chat output parser vs the reference llama.cpp parser, state by state while feeding token by token (streaming)
plus the final parse. Synthetic texts only. Usage: python3 tools/parse_check.py [-v]"""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, 'out', 'gram'); os.makedirs(W, exist_ok=True)
MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
S, I = {'type': 'string'}, {'type': 'integer'}
def fn(name, props, req=()):
    return {'type': 'function', 'function': {'name': name, 'parameters': {'type': 'object', 'properties': props, 'required': list(req)}}}
TOOLS = [fn('get_weather', {'city': S, 'days': I, 'units': {'type': 'string', 'enum': ['c', 'f']}, 'verbose': {'type': 'boolean'}}, ['city']),
         fn('get', {'k': S}),
         fn('run', {'cmd': S, 'opts': {'type': 'object'}, 'list': {'type': 'array', 'items': S}, 't': {'type': ['string', 'integer']}, 'n': {'type': 'number'}}, ['cmd', 'list'])]
CALL1 = '<tool_call>\n<function=get_weather>\n<parameter=city>\nNew "York"\\path\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n</function>\n</tool_call>'
CALL2 = '<tool_call>\n<function=run>\n<parameter=cmd>\nls -la\n\nx </parameter> y\n</parameter>\n<parameter=list>\n["a", "b"]\n</parameter>\n<parameter=t>\n12\n</parameter>\n<parameter=t>\ntext 12\n</parameter>\n<parameter=opts>\n{"cwd":  "/tmp"}\n</parameter>\n<parameter=n>\n1.50\n</parameter>\n</function>\n</tool_call>'
CALL3 = '<tool_call>\n<function=get>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>'
TEXTS = [
    ('nothink', 'Let me check.\n\n' + CALL1), ('nothink', CALL1 + '\n' + CALL2), ('nothink', 'a\n' + CALL3 + CALL3),
    ('nothink', 'Hello world.\nSecond line <b>bold</b>\n'), ('nothink', '\n\n  leading ws\n'), ('nothink', 'x <tool_call> y'),
    ('nothink', CALL1[:60]), ('nothink', CALL2[:150]), ('nothink', '<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>'),
    ('think', 'Hmm, think.\nMore.\n</think>\n\nAnswer.'), ('think', 'plan</think>' + CALL3), ('think', 'plan\n' + CALL1),
    ('think', 'unfinished thought\n'), ('think', 'r\n</think>\n\ncontent\n\n' + CALL2 + '\n' + CALL3),
    ('notools', 'Plain answer <tool_call> here\n'), ('nothink', CALL1 + ' trailing'),
]
def run(cmd): return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
tot = same = 0; bad_texts = 0
for k, (mode, text) in enumerate(TEXTS):
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'chat_template_kwargs': {'enable_thinking': mode == 'think'}}
    if mode != 'notools': body['tools'] = TOOLS
    json.dump(body, open(f'{W}/pb.json', 'w')); open(f'{W}/pt.txt', 'w').write(text)
    a = [l for l in run(['tools/llama_chat_oracle.sh', 'parse', 'out/gram/pb.json', 'out/gram/pt.txt', 'stream']).splitlines() if l.startswith('{')]
    b = [l for l in run(['./run.sh', './target/release/xtx', 'parse-stream', '--model', MODEL, '--body', 'out/gram/pb.json', '--text', 'out/gram/pt.txt']).splitlines() if l.startswith('{')]
    n = sum(json.loads(x) == json.loads(y) for x, y in zip(a, b))
    tot += max(len(a), len(b)); same += n if len(a) == len(b) else 0
    ok = n == len(a) == len(b); bad_texts += not ok
    print(f'text {k:2d} ({mode}): {len(a)} states, {n} identical{"" if ok else "  <-- DIFFERS"}')
    if not ok and '-v' in sys.argv:
        for i, (x, y) in enumerate(zip(a, b)):
            if json.loads(x) != json.loads(y): print(f'   state {i}\n   llama: {x}\n   xtx  : {y}'); break
print(f'parser states identical: {same}/{tot}; texts fully identical: {len(TEXTS) - bad_texts}/{len(TEXTS)}')
