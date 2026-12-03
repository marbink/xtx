#!/usr/bin/env python3
"""xtx tool-call grammar vs the reference llama.cpp build (tools/llama_chat_oracle.sh, CPU only, no GPU).

  python3 tools/grammar_check.py              synthetic tool sets: GBNF text identity (parallel on/off, tool_choice
                                              auto/required) + allowed-token sets per step on tokenised tool-call texts
  python3 tools/grammar_check.py --replay P   the tools array of a replay set (JSON list of chat requests): GBNF
                                              identity only; prints aggregate results, never schema or message contents
Work files go to out/gram/ (mode 700) and are removed for --replay.
"""
import json, os, subprocess, sys, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, 'out', 'gram')
MODEL = '/models/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf'
os.makedirs(W, exist_ok=True); os.chmod(W, 0o700)


def sh(cmd):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return r.stdout


def oracle(*args):
    return sh(['tools/llama_chat_oracle.sh', *args])


def xtx(*args):
    return sh(['./run.sh', './target/release/xtx', *args])


def fn(name, props, required=(), **extra):
    params = {'type': 'object', 'properties': props}
    if required is not None:
        params['required'] = list(required)
    params.update(extra)
    return {'type': 'function', 'function': {'name': name, 'description': 'd', 'parameters': params}}


S = {'type': 'string'}
I = {'type': 'integer'}
CASES = {
    'basic': [fn('get_weather', {'city': S, 'days': I, 'units': {'type': 'string', 'enum': ['c', 'f']}, 'verbose': {'type': 'boolean'}}, ['city']),
              fn('run', {'cmd': S, 'opts': {'type': 'object', 'properties': {'cwd': S}}, 'list': {'type': 'array', 'items': S},
                         't': {'type': ['string', 'integer']}, 'n': {'type': 'number'}}, ['cmd', 'list'])],
    'single_noparams': [{'type': 'function', 'function': {'name': 'ping', 'description': 'p'}}],
    'empty_params': [{'type': 'function', 'function': {'name': 'now', 'parameters': {}}}],
    'only_optional': [fn('opt', {'a': S, 'b': I})],
    'one_optional': [fn('one', {'a': S})],
    'one_required': [fn('req1', {'a': S}, ['a'])],
    'req3_opt2': [fn('r3', {'a': S, 'b': I, 'c': {'type': 'boolean'}, 'd': S, 'e': {'type': 'array'}}, ['c', 'a', 'b'])],
    'req7': [fn('r7', {k: S for k in 'abcdefg'}, list('abcdefg'))],
    'only_int': [fn('oi', {'n': I}, ['n'])],
    'only_mixed': [fn('om', {'v': {'type': ['string', 'integer']}}, ['v'])],
    'mixed_bool_null': [fn('mb', {'v': {'type': ['string', 'boolean', 'null']}})],
    'mixed_obj': [fn('mo', {'v': {'anyOf': [S, {'type': 'object'}]}})],
    'any_value': [fn('av', {'v': {}})],
    'enum_ints': [fn('ei', {'level': {'enum': [1, 2, 3]}}, ['level'])],
    'const': [fn('cn', {'mode': {'const': 42}, 's': {'const': 'x'}})],
    'int_bounds': [fn('ib', {'a': {'type': 'integer', 'minimum': 0}, 'b': {'type': 'integer', 'minimum': 1, 'maximum': 100},
                             'c': {'type': 'integer', 'maximum': 9}, 'd': {'type': 'integer', 'minimum': -5, 'maximum': 1234},
                             'e': {'type': 'integer', 'exclusiveMinimum': 10}, 'f': {'type': 'integer', 'minimum': 37},
                             'g': {'type': 'integer', 'minimum': -20}, 'h': {'type': 'integer', 'maximum': -3}})],
    'arrays': [fn('ar', {'a': {'type': 'array', 'items': I, 'minItems': 1}, 'b': {'type': 'array', 'items': {'type': 'number'}, 'maxItems': 3},
                         'c': {'type': 'array', 'prefixItems': [I, {'type': 'boolean'}]}, 'd': {'type': 'array', 'items': I, 'minItems': 2, 'maxItems': 4},
                         'e': {'type': 'array'}}, ['a'])],
    'objects': [fn('ob', {'o': {'type': 'object', 'properties': {'x': I, 'y': {'type': 'array', 'items': {'type': 'object', 'properties': {'z': {'type': 'boolean'}}, 'required': ['z']}}},
                                'required': ['x'], 'additionalProperties': False},
                          'p': {'type': 'object', 'additionalProperties': I},
                          'q': {'type': 'object', 'properties': {'k': I}, 'additionalProperties': True},
                          'r': {'type': 'object', 'properties': {'and': I, 'also': I}, 'additionalProperties': {'type': 'boolean'}}}, ['o'])],
    'refs': [fn('rf', {'n': {'$ref': '#/$defs/Node'}, 'c': {'$ref': '#/$defs/Color'}}, ['n'],
                **{'$defs': {'Node': {'type': 'object', 'properties': {'v': I, 'next': {'$ref': '#/$defs/Node'}}}, 'Color': {'enum': ['red', 'green']}}})],
    'allof': [fn('ao', {'m': {'allOf': [{'type': 'object', 'properties': {'a': I}}, {'type': 'object', 'properties': {'b': {'type': 'boolean'}}, 'required': ['b']}]},
                        'n': {'allOf': [{'type': 'integer', 'minimum': 2}, {'type': 'integer', 'maximum': 7}]}})],
    'oneof': [fn('oo', {'v': {'oneOf': [I, {'type': 'boolean'}]}, 'w': {'anyOf': [{'type': 'array', 'items': I}, {'type': 'null'}]}})],
    'strings': [fn('st', {'a': {'type': 'string', 'minLength': 2}, 'b': {'type': 'string', 'format': 'date'}, 'c': {'type': 'string', 'pattern': '^[a-z]+$'}})],
    'json_strings': [fn('js', {'arr': {'type': 'array', 'items': {'type': 'string', 'minLength': 1, 'maxLength': 5}},
                               'obj': {'type': 'object', 'properties': {'d': {'type': 'string', 'format': 'date-time'}, 'u': {'type': 'string', 'format': 'uuid'},
                                                                         'p': {'type': 'string', 'pattern': '^(ab|c[0-9]{2,3})-x?$'}, 'q': {'type': 'string', 'pattern': 'no-anchor'}}}})],
    'names': [fn('weird.name-x', {'a b': S, 'café': I, 'quote"q': S, 'new\nline': {'type': 'boolean'}}, ['a b'])],
    'many_tools': [fn(f'tool_{i}', {'path': S, 'n': I, 'flag': {'type': 'boolean'}}, ['path'] if i % 2 else []) for i in range(12)],
    'agent_like': [fn('terminal', {'command': S, 'timeout': I, 'background': {'type': 'boolean'}}, ['command']),
                    fn('read_file', {'path': S, 'offset': I, 'limit': I}, ['path']),
                    fn('write_file', {'path': S, 'content': S}, ['path', 'content']),
                    fn('patch', {'path': S, 'old_string': S, 'new_string': S, 'replace_all': {'type': 'boolean'}}, ['path', 'old_string', 'new_string']),
                    fn('search_files', {'pattern': S, 'target': {'type': 'string', 'enum': ['content', 'files']}, 'path': S, 'file_glob': S, 'limit': I}, ['pattern']),
                    fn('todo', {'todos': {'type': 'array', 'items': {'type': 'object', 'properties': {'id': S, 'content': S, 'status': {'type': 'string', 'enum': ['pending', 'done']}}, 'required': ['id', 'content', 'status']}}, 'merge': {'type': 'boolean'}}),
                    fn('memory', {'action': {'type': 'string', 'enum': ['add', 'replace', 'remove']}, 'target': S, 'content': S, 'old_text': S}, ['action', 'target'])],
}

# tool-call texts per case for the mask comparison (valid and invalid continuations)
SEQS = {
    'basic': ['Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>',
              '<tool_call>\n<function=run>\n<parameter=list>\n["a", "b"]\n</parameter>\n<parameter=cmd>\nls -la\n</parameter>\n<parameter=t>\n12\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>',
              '<tool_call>\n<function=unknown_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>',
              '<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>',
              '<tool_call>\n<function=get_weather>\n<parameter=city>\nNew\nYork </parameter> x\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n</function>\n</tool_call>  \n<|im_end|>',
              '<tool_call>\n<function=run>\n<parameter=cmd>\necho "é ü 😀"\n</parameter>\n<parameter=list>\n[]\n</parameter>\n<parameter=opts>\n{"cwd": "/tmp"}\n</parameter>\n<parameter=n>\n-1.5e3\n</parameter>\n</function>\n</tool_call><|endoftext|>'],
    'agent_like': ['I will run it.\n<tool_call>\n<function=terminal>\n<parameter=command>\ncd /tmp && ls\n</parameter>\n<parameter=timeout>\n60\n</parameter>\n</function>\n</tool_call><|im_end|>',
                    '<tool_call>\n<function=todo>\n<parameter=todos>\n[{"id": "1", "content": "x", "status": "pending"}]\n</parameter>\n</function>\n</tool_call><|im_end|>',
                    '<tool_call>\n<function=patch>\n<parameter=new_string>\nb\n</parameter>\n<parameter=path>\nf.py\n</parameter>\n<parameter=old_string>\na\n</parameter>\n</function>\n</tool_call><|im_end|>',
                    '<tool_call>\n<function=memory>\n<parameter=action>\nadd\n</parameter>\n</function>\n</tool_call>'],
    'int_bounds': ['<tool_call>\n<function=ib>\n<parameter=b>\n100\n</parameter>\n<parameter=d>\n-5\n</parameter>\n<parameter=f>\n36\n</parameter>\n</function>\n</tool_call>'],
}


def body_of(tools, parallel=None, choice='auto'):
    b = {'messages': [{'role': 'user', 'content': 'hi'}], 'tools': tools, 'tool_choice': choice, 'chat_template_kwargs': {'enable_thinking': False}}
    if parallel is not None:
        b['parallel_tool_calls'] = parallel
    return b


def grammar_pair(body, tag):
    bf = os.path.join(W, f'{tag}.json')
    json.dump(body, open(bf, 'w'))
    o = oracle('grammar', f'out/gram/{tag}.json')
    try:
        ref = json.loads(o.strip().splitlines()[-1])
    except Exception:
        ref = {'error': o[-300:]}
    mine = xtx('grammar-dump', '--body', f'out/gram/{tag}.json')
    return ref, mine


def replay_mode(path):
    tools = json.load(open(path))['tools']
    ok = 0; tot = 0
    for par in (True, False):
        tot += 1
        ref, mine = grammar_pair(body_of(tools, par), 'replay_tools')
        g = ref.get('grammar')
        if g is None:
            print(f'parallel={par}: oracle error (not printed)'); continue
        if g == mine:
            ok += 1
            print(f'parallel={par}: GBNF IDENTICAL ({len(g.splitlines())} rules, {len(g)} bytes)')
        else:
            a, b = g.splitlines(), mine.splitlines()
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            print(f'parallel={par}: GBNF DIFFERS (llama {len(a)} rules, xtx {len(b)} rules, first difference at rule #{i})')
    for f in ('replay_tools.json',):
        try: os.remove(os.path.join(W, f))
        except OSError: pass
    print(f'replay tools: {ok}/{tot} grammars identical')


def main():
    if '--replay' in sys.argv:
        return replay_mode(sys.argv[sys.argv.index('--replay') + 1])
    n_ok = n = 0
    refs = {}
    for name, tools in CASES.items():
        for par, choice in ((True, 'auto'), (False, 'auto'), (True, 'required'), (False, 'required')):
            if choice == 'required' and name not in ('basic', 'one_required'):
                continue
            n += 1
            ref, mine = grammar_pair(body_of(tools, par, choice), 'case')
            if 'grammar' not in ref:
                same = mine.startswith('Error') or 'rror' in mine
                print(f'{name:16s} par={par!s:5} {choice:8s}: oracle error, xtx {"error too" if same else "NO error"}')
                n_ok += same; continue
            same = ref['grammar'] == mine
            n_ok += same
            if choice == 'auto' and par:
                refs[name] = ref
            if not same:
                a, b = ref['grammar'].splitlines(), mine.splitlines()
                d = [(x, y) for x, y in zip(a, b) if x != y][:3]
                print(f'{name:16s} par={par!s:5} {choice:8s}: DIFFERS ({len(a)} vs {len(b)} rules)')
                for x, y in d: print(f'   llama: {x}\n   xtx  : {y}')
                if len(a) != len(b): print('   rules only in llama:', sorted(set(a) - set(b))[:4], '\n   only in xtx:', sorted(set(b) - set(a))[:4])
            else:
                print(f'{name:16s} par={par!s:5} {choice:8s}: identical ({len(mine.splitlines())} rules)')
    print(f'GBNF identity: {n_ok}/{n} cases')
    # allowed-token sets
    tot_steps = tot_same = 0
    for name, texts in SEQS.items():
        ref = refs.get(name)
        if not ref:
            continue
        seqs = []
        for t in texts:
            tf = os.path.join(W, 'seq.txt'); open(tf, 'w').write(json.dumps([t]))
            ids = json.loads(xtx('tokenize', MODEL, '--cases', 'out/gram/seq.txt').strip().splitlines()[-1])
            seqs.append(ids)
        trig = [t['token'] for t in ref['triggers'] if t['type'] == 1 or t['token'] >= 0]
        spec = {'grammar': ref['grammar'], 'lazy': ref['lazy'], 'trigger_tokens': trig, 'seqs': seqs}
        json.dump(spec, open(os.path.join(W, 'spec.json'), 'w'))
        a = [l for l in oracle('mask', 'out/gram/spec.json').splitlines() if l.startswith('seq ')]
        b = [l for l in xtx('grammar-test', MODEL, '--spec', 'out/gram/spec.json').splitlines() if l.startswith('seq ')]
        same = sum(x == y for x, y in zip(a, b))
        tot_steps += max(len(a), len(b)); tot_same += same if len(a) == len(b) else 0
        print(f'mask {name:12s}: {len(seqs)} sequences, {len(a)} oracle lines, {len(b)} xtx lines, {same} identical')
        for x, y in [(x, y) for x, y in zip(a, b) if x != y][:4]:
            print(f'   llama: {x[:200]}\n   xtx  : {y[:200]}')
    print(f'allowed-token sets: {tot_same}/{tot_steps} steps identical')


if __name__ == '__main__':
    main()
