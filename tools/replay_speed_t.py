"""Replay a set of recorded chat requests against a running server at a chosen sampling temperature; aggregates only.
Like an external replay_speed.py, but temperature, top_p and seed are options and the set is read by path.
  replay_speed_t.py --set REPLAY.json --label L --out DIR [--url URL] [--temperature T] [--top-p P] [--seed S] [--limit N]
Nothing from the set (messages, replies) is printed or stored: the output has only token counts and timings."""
import argparse, json, os, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:8080'); ap.add_argument('--set', required=True)
ap.add_argument('--label', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--temperature', type=float, default=1.0); ap.add_argument('--top-p', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
d = json.load(open(a.set))
tools, items = d['tools'], d['items'][:a.limit or None]
rows = []
for n, it in enumerate(items):
    body = {'model': 'x', 'messages': it['messages'], 'tools': tools, 'tool_choice': 'auto', 'temperature': a.temperature,
            'top_p': a.top_p, 'seed': a.seed + n, 'max_tokens': 1024, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(a.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        r = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except Exception as e:
        rows.append({'i': n, 'error': type(e).__name__}); continue
    t = r.get('timings') or {}
    rows.append({'i': n, 'wall': time.perf_counter() - t0, 'pn': t.get('prompt_n'), 'pms': t.get('prompt_ms'), 'cache': t.get('cache_n'),
                 'gn': t.get('predicted_n'), 'gms': t.get('predicted_ms'), 'dn': t.get('draft_n'), 'da': t.get('draft_n_accepted')})
ok = [r for r in rows if r.get('gn')]
gn, gms = sum(r['gn'] for r in ok), sum(r['gms'] for r in ok)
pn, pms = sum(r['pn'] or 0 for r in ok), sum(r['pms'] or 0 for r in ok)
dn, da = sum(r['dn'] or 0 for r in ok), sum(r['da'] or 0 for r in ok)
s = {'label': a.label, 'temperature': a.temperature, 'top_p': a.top_p, 'turns': len(ok), 'errors': len(rows) - len(ok),
     'tg_tps': gn / gms * 1000 if gms else None, 'pp_tps': pn / pms * 1000 if pms else None,
     'draft_acc': da / dn if dn else None, 'wall_s': sum(r['wall'] for r in ok), 'gen_tokens': gn}
os.makedirs(a.out, exist_ok=True)
json.dump({'summary': s, 'rows': rows}, open(os.path.join(a.out, f'rst-{a.label}.json'), 'w'))
print(json.dumps(s))
