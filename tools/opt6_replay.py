#!/usr/bin/env python3
"""Opt 6 / final window: replay_speed.py (+ optionally replay_eval.py's scoring) on a subset of the replay set, for a
learn/measure split of the adaptive draft vocabulary and identical held-out measurements across engines.
Sends the same requests the same way as the external replay_speed.py and replay_eval.py (the two send the same body:
model "x", tools, tool_choice auto, non-stream, temperature 0, max_tokens 1024, thinking off) but only for the items of
one index parity, and optionally marks them "xtx_draft_learn": false so the server does not count them (measurement
without learning; never sent unless --no-learn, so llama-server and non-adaptive xtx get byte-identical bodies).
--eval: also score every response exactly like replay_eval.py (made_call, valid_name, valid_json, schema_ok,
name_match, all_names_match, args_exact, args_sim, leaked_markup, text_ok); summary keys as replay_eval.py ([rate, n]).
The replay set is read by path; nothing of its contents or of the responses is printed or stored: only per-request
timings / counts / booleans and the aggregate summary.
--hash (Opt 10): a sha256 digest of every response message (tool-call ids removed) per row, for identity checks.
  opt6_replay.py --set REPLAY.json --label L --out DIR [--parity odd|even|all] [--no-learn] [--eval] [--hash] [--url URL]"""
import argparse, hashlib, json, os, re, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:8080'); ap.add_argument('--label', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--set', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--parity', choices=['odd', 'even', 'all'], default='all'); ap.add_argument('--no-learn', action='store_true')
ap.add_argument('--eval', action='store_true'); ap.add_argument('--max-tokens', type=int, default=1024, help='per request (dev identity runs on partial models)')
ap.add_argument('--hash', action='store_true', help='store a sha256 of each response message (tool-call ids removed) for identity checks')
a = ap.parse_args()
d = json.load(open(a.set))
tools, items = d['tools'], d['items'][:a.limit or None]
sel = [n for n in range(len(items)) if a.parity == 'all' or (n % 2 == 1) == (a.parity == 'odd')]
if a.eval:
    import jsonschema
    schemas = {t['function']['name']: t['function']['parameters'] for t in tools}
def parse_args(s):
    try:
        v = json.loads(s) if isinstance(s, str) else s
        return v if isinstance(v, dict) else None
    except Exception:
        return None
def flat(x): return {(k, json.dumps(v, sort_keys=True)) for k, v in (x or {}).items()} if isinstance(x, dict) else set()
def score(row, r, rec):   # identical to replay_eval.py
    msg = r['choices'][0]['message']
    calls = msg.get('tool_calls') or []
    content = msg.get('content') or ''
    exp_calls = rec.get('tool_calls') or []
    row.update(expected_call=bool(exp_calls), finish=r['choices'][0].get('finish_reason'), made_call=bool(calls), n_calls=len(calls),
               out_tokens=(r.get('usage') or {}).get('completion_tokens') or max(1, len(content) // 3),
               leaked_markup=bool(re.search(r'<tool_call>|<\|tool_call|\[TOOL_CALLS\]|<function=|tool_code', content)) and not calls)
    names = [c['function']['name'] for c in calls]
    parsed = [parse_args(c['function'].get('arguments')) for c in calls]
    row['valid_name'] = all(nm in schemas for nm in names) if calls else None
    row['valid_json'] = all(p is not None for p in parsed) if calls else None
    ok = None
    if calls and row['valid_name'] and row['valid_json']:
        ok = True
        for nm, p in zip(names, parsed):
            try: jsonschema.validate(p, schemas[nm])
            except jsonschema.ValidationError: ok = False
    row['schema_ok'] = ok
    if exp_calls:
        en = [c['function']['name'] for c in exp_calls]
        ep = [parse_args(c['function']['arguments']) for c in exp_calls]
        row['name_match'] = bool(names) and names[0] == en[0]
        row['all_names_match'] = names == en
        if names and names[0] == en[0] and parsed[0] is not None and ep[0] is not None:
            A, B = flat(parsed[0]), flat(ep[0])
            row['args_exact'] = parsed[0] == ep[0]
            row['args_sim'] = len(A & B) / len(A | B) if A | B else 1.0
    else:
        row['text_ok'] = bool(content.strip()) and not calls
rows = []
for n in sel:
    body = {'model': 'x', 'messages': items[n]['messages'], 'tools': tools, 'tool_choice': 'auto', 'temperature': 0,
            'max_tokens': a.max_tokens, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}
    if a.no_learn: body['xtx_draft_learn'] = False
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(a.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except Exception as e:
        rows.append({'i': n, 'error': type(e).__name__ + str(getattr(e, 'code', ''))}); continue
    t = r.get('timings') or {}
    row = {'i': n, 'wall': time.perf_counter() - t0, 'pn': t.get('prompt_n'), 'pms': t.get('prompt_ms'), 'cache': t.get('cache_n'),
           'gn': t.get('predicted_n'), 'gms': t.get('predicted_ms'), 'dn': t.get('draft_n'), 'da': t.get('draft_n_accepted')}
    if a.hash:   # identity across engines/builds: a digest only (no content stored)
        msg = dict(r['choices'][0]['message']); msg['tool_calls'] = [c['function'] for c in msg.get('tool_calls') or []]
        row['h'] = hashlib.sha256(json.dumps([msg, r['choices'][0].get('finish_reason')], sort_keys=True).encode()).hexdigest()[:16]
    if a.eval:
        try: score(row, r, items[n]['recorded'])
        except (KeyError, IndexError, TypeError) as e: row['eval_error'] = type(e).__name__
    rows.append(row)
ok = [r for r in rows if 'gn' in r and r['gn']]
gn, gms = sum(r['gn'] for r in ok), sum(r['gms'] for r in ok)
pn, pms = sum(r['pn'] or 0 for r in ok), sum(r['pms'] or 0 for r in ok)
dn, da = sum(r['dn'] or 0 for r in ok), sum(r['da'] or 0 for r in ok)
s = {'label': a.label, 'parity': a.parity, 'learn': not a.no_learn, 'turns': len(ok), 'errors': len(rows) - len(ok),
     'tg_tps': gn / gms * 1000 if gms else None, 'pp_tps': pn / pms * 1000 if pms else None, 'draft_acc': da / dn if dn else None,
     'wall_s': sum(r['wall'] for r in ok), 'gen_tokens': gn, 'prompt_tokens': pn,
     'cache_tokens': sum(r['cache'] or 0 for r in ok), 'prompt_ms': pms, 'gen_ms': gms}
if a.eval:
    def rate(key, pool):
        v = [r[key] for r in pool if r.get(key) is not None]
        return [sum(bool(x) for x in v) / len(v), len(v)] if v else [None, 0]
    ev = [r for r in rows if 'expected_call' in r]
    ce, te = [r for r in ev if r['expected_call']], [r for r in ev if not r['expected_call']]
    q = {'items': len(rows), 'scored': len(ev), 'call_turns': len(ce), 'text_turns': len(te)}
    for k in ('made_call', 'valid_name', 'valid_json', 'schema_ok', 'name_match', 'all_names_match', 'args_exact', 'leaked_markup'):
        q[k] = rate(k, ce)
    sims = [r['args_sim'] for r in ce if 'args_sim' in r]
    q['args_sim_mean'] = sum(sims) / len(sims) if sims else None
    q['text_ok'] = rate('text_ok', te)
    s['quality'] = q
os.makedirs(a.out, exist_ok=True); json.dump({'summary': s, 'rows': rows}, open(os.path.join(a.out, f'rs-{a.label}.json'), 'w'))
print(json.dumps(s))
