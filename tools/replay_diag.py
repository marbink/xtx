#!/usr/bin/env python3
"""Failure categories of an agent tool-calling replay against an OpenAI-compatible server (xtx serve or llama-server).

Same requests as the external replay_eval.py harness (tools, tool_choice auto, temperature 0, max_tokens 1024, thinking off).
PRIVACY: the replay set is read at run time only; this script prints / writes AGGREGATE COUNTS ONLY (never message
contents, tool names, schemas or arguments) and stores no responses.

  python3 tools/replay_diag.py --url http://localhost:8080 --set REPLAY.json [--label L] [--json OUT]
                               [--limit N] [--max-tokens 1024] [--thinking]
"""
import argparse, collections, json, os, re, sys, time, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:8080')
ap.add_argument('--set', default=os.environ.get('REPLAY_SET'), required=not os.environ.get('REPLAY_SET'), help='replay set JSON (default: env REPLAY_SET)')
ap.add_argument('--label', default='diag')
ap.add_argument('--json', default='')
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--max-tokens', type=int, default=1024)
ap.add_argument('--thinking', action='store_true')
a = ap.parse_args()
try:
    import jsonschema
except ImportError:
    jsonschema = None

data = json.load(open(a.set))
tools, items = data['tools'], data['items']
if a.limit: items = items[:a.limit]
schemas = {t['function']['name']: t['function']['parameters'] for t in tools}
C = collections.Counter()


def post(body):
    req = urllib.request.Request(a.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def history_names(msgs):
    s = set()
    for m in msgs:
        for c in m.get('tool_calls') or []:
            s.add(c.get('function', {}).get('name'))
    return s


def parse_args(s):
    try:
        v = json.loads(s) if isinstance(s, str) else s
        return v if isinstance(v, dict) else None
    except Exception:
        return None


t0 = time.time()
for it in items:
    body = {'model': 'x', 'messages': it['messages'], 'tools': tools, 'tool_choice': 'auto', 'temperature': 0, 'max_tokens': a.max_tokens, 'stream': False}
    if not a.thinking:
        body['chat_template_kwargs'] = {'enable_thinking': False}
    exp = bool(it['recorded'].get('tool_calls'))
    C['items'] += 1
    C['expected_call' if exp else 'expected_text'] += 1
    try:
        r = post(body)
    except urllib.error.HTTPError as e:
        C[f'error_http_{e.code}'] += 1
        try: ty = re.sub(r'[^a-z_]', '', str(json.loads(e.read()).get('error', {}).get('type', '')))[:40]   # the error TYPE only
        except Exception: ty = ''
        if ty: C[f'error_http_{e.code}_{ty}'] += 1
        continue
    except Exception as e:
        C[f'error_{type(e).__name__}'] += 1; continue
    ch = r['choices'][0]; msg = ch.get('message') or {}
    calls = msg.get('tool_calls') or []
    content = msg.get('content')
    C[f'finish_{ch.get("finish_reason")}'] += 1
    if content is None: C['content_null'] += 1
    elif content.strip() == '': C['content_empty'] += 1
    if msg.get('reasoning_content'): C['reasoning_nonempty'] += 1
    if re.search(r'<tool_call>|<function=|<parameter=|</tool_call>', content or ''): C['markup_in_content'] += 1
    C[f'n_calls_{min(len(calls), 3)}{"+" if len(calls) >= 3 else ""}'] += 1
    C['out_tokens'] += (r.get('usage') or {}).get('completion_tokens') or 0
    if exp:
        if not calls:
            C['exp_call_no_tool_calls'] += 1
            C['exp_call_no_tool_calls_' + ('with_markup' if re.search(r'<tool_call>|<function=', content or '') else 'text_only' if (content or '').strip() else 'empty')] += 1
    else:
        C['exp_text_got_call' if calls else 'exp_text_got_text'] += 1
    hist = history_names(it['messages'])
    for i, c in enumerate(calls):
        f = c.get('function') or {}
        nm = f.get('name'); args = parse_args(f.get('arguments'))
        pre = 'first_call_' if i == 0 else 'later_call_'
        C[pre + 'total'] += 1
        if not c.get('id'): C[pre + 'missing_id'] += 1
        if nm not in schemas:
            C[pre + 'unknown_name'] += 1
            if nm in hist: C[pre + 'unknown_name_seen_in_history'] += 1
            continue
        if args is None:
            C[pre + 'invalid_json'] += 1; continue
        if jsonschema is not None:
            errs = list(jsonschema.Draft202012Validator(schemas[nm]).iter_errors(args)) if hasattr(jsonschema, 'Draft202012Validator') else []
            if errs:
                C[pre + 'schema_violation'] += 1
                for v in sorted({e.validator for e in errs}): C[pre + 'schema_violation_' + str(v)] += 1
            else:
                C[pre + 'schema_ok'] += 1
    if exp and calls:
        rec = it['recorded']['tool_calls'][0]['function']
        if calls[0]['function'].get('name') == rec['name']:
            C['exp_call_name_match'] += 1
            if parse_args(calls[0]['function'].get('arguments')) == parse_args(rec['arguments']): C['exp_call_args_exact'] += 1
        elif calls[0]['function'].get('name') in schemas: C['exp_call_other_known_tool'] += 1
C['wall_s'] = round(time.time() - t0)
print(f'[{a.label}] replay_diag aggregates (counts only):')
for k in sorted(C):
    print(f'  {k:45s} {C[k]}')
if a.json:
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump({'label': a.label, 'counts': dict(C)}, open(a.json, 'w'), indent=1)
