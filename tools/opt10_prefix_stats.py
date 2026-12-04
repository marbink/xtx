#!/usr/bin/env python3
"""Opt 10: prefix structure of a request sequence (replay set or the synthetic shared-prefix workload), token level.
Renders every request with the server's chat template (/apply-template) and tokenizes it (/tokenize), then prints
numbers only (no text): per request the prompt length, the LCP with the previous request, the longest LCP with any
earlier request (and how many requests back), the position of the 2nd <|im_start|> (end of the system/tools message).
Totals: tokens a cache could skip with (a) only the previous sequence (LCP with prev), (b) any earlier sequence (an
ideal prefix tree). Usage: opt10_prefix_stats.py --url URL --set REPLAY.json [--parity even|odd|all] [--limit N]"""
import argparse, json, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://localhost:8080'); ap.add_argument('--set', required=True)
ap.add_argument('--parity', choices=['odd', 'even', 'all'], default='all'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--quiet', action='store_true')
a = ap.parse_args()
def post(p, b): return json.loads(urllib.request.urlopen(urllib.request.Request(a.url + p, json.dumps(b).encode(), {'Content-Type': 'application/json'}), timeout=600).read())
d = json.load(open(a.set))
tools, items = d['tools'], d['items'][:a.limit or None]
sel = [n for n in range(len(items)) if a.parity == 'all' or (n % 2 == 1) == (a.parity == 'odd')]
IM = post('/tokenize', {'content': '<|im_start|>'})['tokens'][0]
seqs = []
def lcp(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q: break
        n += 1
    return n
tot = {'tok': 0, 'prev': 0, 'any': 0}
for k, n in enumerate(sel):
    body = {'messages': items[n]['messages'], 'tools': tools, 'chat_template_kwargs': {'enable_thinking': False}}
    ids = post('/tokenize', {'content': post('/apply-template', body)['prompt']})['tokens']
    ims = [i for i, t in enumerate(ids) if t == IM]
    lp = lcp(ids, seqs[-1]) if seqs else 0
    best, back = 0, 0
    for j in range(len(seqs)):
        v = lcp(ids, seqs[j])
        if v >= best: best, back = v, len(seqs) - j
    seqs.append(ids)
    tot['tok'] += len(ids); tot['prev'] += min(lp, len(ids) - 1); tot['any'] += min(best, len(ids) - 1)
    if not a.quiet:
        print(f'req {k:3d} item {n:3d}: tokens {len(ids):6d} msgs {len(ims):3d} sys_end {ims[1] if len(ims) > 1 else -1:6d} '
              f'lcp_prev {lp:6d} lcp_any {best:6d} (back {back})')
print(json.dumps({'requests': len(seqs), 'prompt_tokens': tot['tok'], 'reusable_prev': tot['prev'], 'reusable_any': tot['any'],
                  'prefill_prev': tot['tok'] - tot['prev'], 'prefill_any': tot['tok'] - tot['any']}))
