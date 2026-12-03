#!/usr/bin/env python3
"""Opt 5: synthetic agent conversations (typical coding/ops agent tools) for the draft-vocabulary priority set and coverage tests.
Every case is an OpenAI chat body whose LAST message is the assistant turn to score (tool calls and/or text, with
reasoning). All values come from the pools below (invented, no private data). --split A|B takes alternating halves of
every value pool, so a priority set built from split A is scored on split B with values it has not seen (the template
and tool-call structure are shared, which is the point). Usage: opt5_toolcalls.py --split A --n 40 --seed 1 > cases.json
"""
import argparse, json, random

TOOLS = {
    'terminal': {'command': 'string', 'timeout': 'integer', 'workdir': 'string'},
    'read_file': {'path': 'string', 'offset': 'integer', 'limit': 'integer'},
    'write_file': {'path': 'string', 'content': 'string'},
    'patch': {'path': 'string', 'old_string': 'string', 'new_string': 'string'},
    'search_files': {'pattern': 'string', 'path': 'string', 'file_glob': 'string'},
    'web_search': {'query': 'string', 'limit': 'integer'},
    'web_extract': {'urls': 'array'},
    'browser_navigate': {'url': 'string'},
    'todo': {'todos': 'array', 'merge': 'boolean'},
    'memory': {'action': 'string', 'target': 'string', 'content': 'string'},
    'execute_code': {'code': 'string'},
    'send_message': {'target': 'string', 'message': 'string'},
}
P = {
    'path': ['/srv/project/src/main.rs', 'src/server/handlers.py', './README.md', 'config/settings.yaml', '/etc/nginx/nginx.conf',
             'tests/test_parser.py', 'web/app/components/Header.tsx', 'docker-compose.override.yml', 'scripts/deploy.sh', 'Cargo.toml',
             'notes/2026-11-30.md', 'lib/utils/strings.go', '/var/log/syslog', 'data/report_q3.csv', 'docs/api/v2/index.html', 'Makefile'],
    'command': ['ls -la', 'git status --short', 'cargo build --release 2>&1 | tail -20', 'python3 -m pytest -q tests/', 'df -h /',
                'docker ps --format "{{.Names}} {{.Status}}"', 'grep -rn "TODO" src/ | head', 'npm run lint', 'du -sh * | sort -h',
                'curl -s http://localhost:8080/health', 'git log --oneline -5', 'systemctl status nginx --no-pager', 'free -m',
                'find . -name "*.py" -newer setup.py', 'journalctl -u app --since "1 hour ago" | tail -50', 'uname -a'],
    'query': ['latest stable rust release notes', 'electricity price per kwh december 2026', 'how to configure nginx reverse proxy websocket',
              'python asyncio timeout example', 'weather forecast lisbon tomorrow', 'difference between tcp keepalive and http keep-alive',
              'lasagna bolognese recipe', 'postgres vacuum full vs analyze', 'best practices docker healthcheck',
              'how to renew a passport online', 'llama.cpp speculative decoding draft model', 'kubernetes liveness probe grpc'],
    'url': ['https://docs.python.org/3/library/asyncio.html', 'https://example.com/blog/post-42', 'https://github.com/org/repo/issues/118',
            'https://weather.example.org/forecast/lisbon', 'https://news.ycombinator.com/', 'https://doc.rust-lang.org/std/vec/struct.Vec.html'],
    'word': ['backup', 'deploy', 'refactor', 'invoice', 'meeting', 'parser', 'cache', 'timeout', 'deadline', 'standup', 'receipt', 'migration'],
    'code': ['print(sum(range(10)))', 'import json\ndata = json.load(open("data.json"))\nprint(len(data))',
             'fn main() {\n    println!("hello");\n}', 'const x = await fetch(url);\nconsole.log(await x.json());',
             'for i in range(3):\n    print(i * i)', 'SELECT id, name FROM users WHERE active = 1 ORDER BY name;'],
    'text': ['The build finished without errors.', 'I found three files that match the search.', 'The service is healthy and responding.',
             'The test fails because an environment variable is missing.', 'There are 2 open issues labelled bug.', 'Done: I updated the file.',
             'The disk is 83% full; the largest directory is node_modules.', 'I found no recent results for this search.'],
    'think': ['The request is to check the status first, so I will run the command.', 'I need to read the file before editing it.',
              'Let me search for the relevant files.', 'The configuration has to be updated; I will read the file first.',
              'I should look up the documentation to answer accurately.', 'The previous command failed, let me inspect the logs.'],
    'user': ['Can you check why the build is failing?', 'Please check the free disk space.', 'Find all TODO comments in the code.',
             'Update the README with the installation instructions.', 'What is the weather tomorrow?', 'Search the web for the latest release.',
             'Remind me to pay the invoice on Friday.', 'Run the tests and tell me what fails.'],
}

def half(pool, split):
    return pool[0::2] if split == 'A' else pool[1::2]

def val(t, name, r, S):
    if t == 'integer': return r.choice([1, 5, 10, 30, 50, 100, 200, 500, 2000])
    if t == 'boolean': return r.choice([True, False])
    if t == 'array':
        if name == 'urls': return r.sample(S['url'], min(2, len(S['url'])))
        return [{'id': str(i + 1), 'content': f'{r.choice(S["word"])} {r.choice(S["path"])}', 'status': r.choice(['pending', 'in_progress', 'completed'])} for i in range(r.randint(1, 3))]
    pool = {'path': 'path', 'workdir': 'path', 'command': 'command', 'query': 'query', 'url': 'url', 'code': 'code', 'content': 'text',
            'message': 'text', 'old_string': 'code', 'new_string': 'code', 'pattern': 'word', 'file_glob': 'word', 'target': 'word', 'action': 'word'}.get(name, 'word')
    v = r.choice(S[pool])
    return f'*.{v[:2]}' if name == 'file_glob' else v

def tool_schema(name):
    props = {k: ({'type': t, 'items': {'type': 'string'}} if t == 'array' else {'type': t}) | {'description': f'The {k.replace("_", " ")}'} for k, t in TOOLS[name].items()}
    return {'type': 'function', 'function': {'name': name, 'description': f'{name.replace("_", " ").capitalize()} tool',
                                             'parameters': {'type': 'object', 'properties': props, 'required': list(props)[:1]}}}

def call(r, S, names):
    n = r.choice(names)
    args = {k: val(t, k, r, S) for i, (k, t) in enumerate(TOOLS[n].items()) if i == 0 or r.random() < 0.5}
    return {'id': f'call_{r.randint(1000, 9999)}', 'type': 'function', 'function': {'name': n, 'arguments': json.dumps(args, ensure_ascii=False)}}

def case(r, S):
    names = r.sample(sorted(TOOLS), r.randint(3, 8))
    msgs = [{'role': 'system', 'content': 'You are a helpful assistant with access to tools.'}, {'role': 'user', 'content': r.choice(S['user'])}]
    for _ in range(r.randint(0, 2)):   # earlier tool rounds
        c = call(r, S, names)
        msgs.append({'role': 'assistant', 'content': '', 'reasoning_content': r.choice(S['think']), 'tool_calls': [c]})
        out = json.dumps({'exit_code': r.choice([0, 0, 1]), 'output': r.choice(S['text'])}, ensure_ascii=False) if r.random() < 0.6 else r.choice(S['text'])
        msgs.append({'role': 'tool', 'tool_call_id': c['id'], 'content': out})
    if r.random() < 0.7:
        tgt = {'role': 'assistant', 'content': r.choice(['', '', r.choice(S['text'])]), 'reasoning_content': r.choice(S['think']),
               'tool_calls': [call(r, S, names) for _ in range(r.choice([1, 1, 1, 2]))]}
    else:
        tgt = {'role': 'assistant', 'content': ' '.join(r.sample(S['text'], min(3, len(S['text'])))), 'reasoning_content': r.choice(S['think'])}
    msgs.append(tgt)
    return {'messages': msgs, 'tools': [tool_schema(n) for n in names]}

ap = argparse.ArgumentParser()
ap.add_argument('--split', choices=['A', 'B'], default='A'); ap.add_argument('--n', type=int, default=40); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args()
S = {k: half(v, a.split) for k, v in P.items()}
r = random.Random(a.seed)
print(json.dumps([case(r, S) for _ in range(a.n)], ensure_ascii=False))
