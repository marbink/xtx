#!/usr/bin/env python3
"""Server-side quality probe for KV-cache formats, engine-neutral (llama-server and xtx serve, same API).
For every prompt file (same rules as xtx build_prompt: *.json = OpenAI body through /apply-template, *.chat.* / *.nothink.*
= one user message with thinking on/off, else raw text): /completion greedy (top_k 1), N tokens, n_probs 20 (top-20
log-probabilities of the raw distribution at every generated position) -> OUT.json. No text is stored (ids only).
  probe : python3 tools/kv_probe.py probe --url URL --prompts F1,F2,.. --n 32 --label L --out OUT.json
  cmp   : python3 tools/kv_probe.py cmp REF.json TEST.json [..more TEST.json]
cmp metrics per pair (TEST vs REF, same prompts): first-position top-1 agreement; first-position KL(ref||test) over REF's
top-20 support (test log-probs missing from its top-20 are bounded by its 20th value: an approximation, stated); greedy
identical-prefix length over N tokens; fraction of prompts identical over N."""
import json, math, sys, urllib.request


def post(url, path, body, timeout=7200):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prompt_of(url, f):
    text = open(f, encoding='utf-8', errors='replace').read()
    if f.endswith('.json'):
        return post(url, '/apply-template', json.loads(text))['prompt']
    nothink = '.nothink.' in f
    if '.chat.' in f or nothink:
        return post(url, '/apply-template', {'messages': [{'role': 'user', 'content': text}],
                                             'chat_template_kwargs': {'enable_thinking': not nothink}})['prompt']
    return text


def probe(a):
    url, n, out = a['--url'], int(a.get('--n', 32)), {'label': a.get('--label', ''), 'prompts': {}}
    for f in a['--prompts'].split(','):
        p = prompt_of(url, f)
        r = post(url, '/completion', {'prompt': p, 'n_predict': n, 'temperature': 0, 'top_k': 1, 'samplers': ['top_k'],
                                      'n_probs': 20, 'cache_prompt': False, 'ignore_eos': True, 'return_tokens': True})
        cp = r.get('completion_probabilities') or []
        out['prompts'][f.split('/')[-1]] = {
            'n_prompt': r.get('tokens_evaluated') or r.get('timings', {}).get('prompt_n'),
            'tokens': r.get('tokens') or [c['id'] for c in cp],
            'top': [[[t['id'], t['logprob']] for t in c.get('top_logprobs', [])] for c in cp]}
        print(f'{f.split("/")[-1]}: {len(cp)} positions', flush=True)
    json.dump(out, open(a['--out'], 'w'))


def kl_top(ref, test):
    """KL(ref||test) over ref's top-20 support; test values missing from its top-20 bounded by its smallest one"""
    tm = {i: lp for i, lp in test}
    floor = min(lp for _, lp in test) if test else -30.0
    return sum(math.exp(lp) * (lp - tm.get(i, floor)) for i, lp in ref)


def cmp(files):
    ref = json.load(open(files[0]))
    for tf in files[1:]:
        t = json.load(open(tf))
        rows, top1, kls, pref, same = 0, 0, [], [], 0
        for k, r in ref['prompts'].items():
            x = t['prompts'].get(k)
            if not x or not r['top'] or not x['top']: continue
            rows += 1
            top1 += r['top'][0][0][0] == x['top'][0][0][0]
            kls.append(kl_top(r['top'][0], x['top'][0]))
            p = 0
            for u, v in zip(r['tokens'], x['tokens']):
                if u != v: break
                p += 1
            pref.append(p); same += p == min(len(r['tokens']), len(x['tokens']))
        kls.sort()
        print(f'{t["label"]} vs {ref["label"]}: {rows} prompts | first position: top-1 agreement {top1}/{rows}, KL(top-20 approx) '
              f'median {kls[len(kls) // 2]:.2e} max {kls[-1]:.2e} | greedy: identical over all tokens {same}/{rows}, '
              f'mean identical prefix {sum(pref) / max(rows, 1):.1f}' if rows else f'{tf}: no common prompts')


if __name__ == '__main__':
    if sys.argv[1] == 'probe':
        args = sys.argv[2:]
        probe({args[i]: args[i + 1] for i in range(0, len(args) - 1, 2)})
    else:
        cmp(sys.argv[2:])
